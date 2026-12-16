from microgan import networks, preprocessing, util
import torch
import torch.optim as optim
import time
import os
import datetime
import json
import csv
import subprocess
import numpy as np
import matplotlib
import h5py
from torch.utils.data import DataLoader


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_info():
    """Git commit and dirty flag (tracked files only) of the repo; None if git is unavailable."""
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=REPO, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    try:
        return {'git_commit': git('rev-parse', 'HEAD'),
                'git_dirty': bool(git('status', '--porcelain', '--untracked-files=no'))}
    except Exception:
        return {'git_commit': None, 'git_dirty': None}


# Module level so spawned DataLoader workers can pickle it
class PatchDataset(torch.utils.data.Dataset):
    def __init__(self, h5_path):
        with h5py.File(h5_path, 'r') as hf:
            self.len = hf['patches']. shape[0]
        self.h5_path = h5_path

    def __getitem__(self, idx):
        with h5py.File(self.h5_path, 'r') as hf:
            patch = torch.from_numpy(hf['patches'][idx])
        return patch

    def __len__(self):
        return self.len


def train(records_dir, checkpoints_dir, h5_path, config, data_paths, critic_class, generator_class,
          img_channels, img_size, z_channels, patch_stride, seed, deterministic,
          lz, num_workers, num_epochs, batch_size, lrg, lrd, beta1, beta2, Lambda, critic_iters,
          checkpoint_every=500, graphs_every=500, keep_checkpoint_every=0):
    """
    Train the WGAN-GP and save logs, graphs and checkpoints into the run folders.
    :param config: settings from run_gan.py; extended and saved as config.json
    :param critic_class, generator_class: classes from networks.build_networks
    :param seed: already applied by util.set_seed; also seeds the DataLoader shuffle
    :param lz: noise grid size: each fake patch is made from lz^3 noise vectors
    :param keep_checkpoint_every: keep a numbered generator copy this often; 0 = off
    """
    device = util.get_device()

    print('Loading Dataset...')
    h5_path, cache_info = preprocessing.load_or_build_patches(data_paths, patch_stride=patch_stride, cache_file=h5_path, patch_size=img_size)
    # A channel/phase mismatch would fail later or learn the wrong phases
    found = cache_info['phase_values']
    if img_channels != len(found):
        raise ValueError(f'img_channels is {img_channels} but the data has {len(found)} phases {found} '
                         f'({data_paths[0]}). Set img_channels to {len(found)} for this dataset '
                         f'in run_gan.py')
    # Generator must output exactly img_size^3 (no crop); arithmetic only, no random numbers
    arch = config['architecture']
    out = networks.generator_output_size(arch['gk'], arch['gs'], arch['gp'], lz)
    if out != img_size:
        raise ValueError(f'The generator makes {out}^3 volumes from {lz}^3 noise, but patches are '
                         f'{img_size}^3. Use networks.layer_settings() in run_gan.py, or fix the layer lists')

    dataset = PatchDataset(h5_path)
    # Own generator so the shuffle depends only on the seed; drop_last so every step has the same batch size
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = True, num_workers = num_workers,
                            generator=torch.Generator().manual_seed(seed), drop_last=True)

    matplotlib.use('Agg')

    settings = {
        **config,
        'run': {
            **config['run'],
            'seed': seed,
            'deterministic': deterministic,
            'started': datetime.datetime.now().isoformat(timespec='seconds'),
            'device': str(device),
            'cpu_threads': torch.get_num_threads(),
            'torch_version': torch.__version__,
            'numpy_version': np.__version__,
            **git_info(),
        },
        'data': {
            'real_data': data_paths,
            'img_channels': img_channels,
            'patch_size': img_size,
            'patch_stride': patch_stride,
            'num_patches': len(dataset),
            'patch_file': h5_path,
            'source_sha256': cache_info['source_sha256'],
            'phase_values': cache_info['phase_values'],
        },
        'training': {
            'num_epochs': num_epochs,
            'batch_size': batch_size,
            'lrg': lrg,
            'lrd': lrd,
            'beta1': beta1,
            'beta2': beta2,
            'Lambda': Lambda,
            'critic_iters': critic_iters,
            'num_workers': num_workers,
            'z_channels': z_channels,
        },
        'saving': {
            'checkpoint_every': checkpoint_every,
            'graphs_every': graphs_every,
            'keep_checkpoint_every': keep_checkpoint_every,
            'preview_seed': seed,
        },
    }
    config_file = os.path.join(records_dir, 'config.json')
    with open(config_file, 'w') as f:
        json.dump(settings, f, indent=2)
    print(f"Saved run settings to {config_file}")
    graphs_dir = os.path.join(records_dir, 'graphs')
    os.makedirs(graphs_dir, exist_ok=True)

    netG = generator_class().to(device)

    netG.apply(util.weights_init)
    optG = optim.Adam(netG.parameters(), lr=lrg, betas=(beta1, beta2))

    netD = critic_class().to(device)

    netD.apply(util.weights_init)
    optD = optim.Adam(netD.parameters(), lr=lrd, betas = (beta1, beta2))

    disc_real_log = []
    disc_fake_log = []
    gp_log = []
    Wass_log = []

    # One row per iteration; line-buffered so rows survive a crash
    log_file = open(os.path.join(records_dir, 'log.csv'), 'w', newline='', buffering=1)
    log = csv.writer(log_file)
    log.writerow(['iteration', 'epoch', 'batch', 'critic_real', 'critic_fake',
                  'wasserstein', 'gradient_penalty', 'grad_norm', 'elapsed_s', 'gen_loss'])

    def save_checkpoints(iteration):
        torch.save(netG.state_dict(), os.path.join(checkpoints_dir, 'Gen.pt'))
        torch.save(netD.state_dict(), os.path.join(checkpoints_dir, 'Disc.pt'))
        print(f'Saved checkpoint at iteration {iteration}')

    # Fixed preview z from its own CPU generator, so previews don't consume training random numbers
    preview_noise = torch.randn(1, z_channels, lz, lz, lz,
                                generator=torch.Generator().manual_seed(seed)).to(device)

    def save_graphs():
        netG.eval()
        with torch.no_grad():
            img = netG(preview_noise)
            util.plot_slices(img, 5, '3D', os.path.join(records_dir, 'slices.png'))
        netG.train()
        util.plot_training_curves([disc_real_log, disc_fake_log], ['real', 'fake'], graphs_dir, 'LossGraph')
        util.plot_training_curves([Wass_log], ['Wass Distance'], graphs_dir, 'WassGraph')
        util.plot_training_curves([gp_log], ['Gradient Penalty'], graphs_dir, 'GpGraph')

    print("Starting Training Loop...")
    start = time.time()
    total_iterations = num_epochs * len(dataloader)  # exact, because of drop_last

    iteration = 0  # critic steps over the whole run
    for epoch in range(num_epochs):
        for i, real_data in enumerate(dataloader, 1):
            iteration += 1
            real_data = real_data.to(device)

            # Critic step
            netD.zero_grad()
            noise = torch.randn(real_data.size(0), z_channels, lz, lz, lz, device=device)
            fake_data = netG(noise).detach()

            out_real = netD(real_data).view(-1).mean()
            out_fake = netD(fake_data).mean()
            gradient_penalty, grad_norm = util.calc_gradient_penalty(netD, real_data, fake_data, device, Lambda)
            disc_loss = out_fake - out_real + gradient_penalty
            disc_loss.backward()
            optD.step()

            disc_real_log.append(out_real.item())
            disc_fake_log.append(out_fake.item())
            Wass_log.append(out_real.item() - out_fake.item())
            gp_log.append(gradient_penalty.item())
            # Timed after the critic step (.item() above syncs the GPU)
            elapsed = round(time.time() - start, 2)
            gen_loss = ''  # empty in rows without a generator step

            # Generator step, counted over the whole run so epoch boundaries don't skew the schedule
            if iteration % critic_iters == 0:
                netG.zero_grad()
                noise = torch.randn(real_data.size(0), z_channels, lz, lz, lz, device=device)
                fake_data = netG(noise)
                errG = -netD(fake_data).mean()
                errG.backward()
                optG.step()
                # New noise and updated critic, so not -critic_fake of the same row
                gen_loss = errG.item()

            log.writerow([iteration, epoch + 1, i, disc_real_log[-1], disc_fake_log[-1],
                          Wass_log[-1], gp_log[-1], grad_norm.item(), elapsed, gen_loss])

            if iteration % checkpoint_every == 0:
                save_checkpoints(iteration)
            if keep_checkpoint_every and iteration % keep_checkpoint_every == 0:
                torch.save(netG.state_dict(), os.path.join(checkpoints_dir, f'Gen_iter{iteration:06d}.pt'))
            if iteration % graphs_every == 0:
                save_graphs()
                util.calc_eta(iteration, total_iterations, time.time() - start)

    # Final save, unless the last iteration was just saved
    if iteration % checkpoint_every != 0:
        save_checkpoints(iteration)
    if iteration % graphs_every != 0:
        save_graphs()
    log_file.close()
    print(f'Training finished: {iteration} iterations in {util.format_duration(time.time() - start)}')
