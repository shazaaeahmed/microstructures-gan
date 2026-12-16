import os
import random
import json
import datetime
from torch import nn
import torch
import numpy as np
import matplotlib.pyplot as plt
import tifffile

def get_device():
    """CUDA, then MPS, then CPU; MICROGAN_DEVICE (e.g. cpu) forces one."""
    forced = os.environ.get('MICROGAN_DEVICE')
    if forced:
        device = torch.device(forced)
    elif torch.cuda.is_available():
        device = torch.device('cuda:0')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    return device

def set_seed(seed, deterministic=True):
    """
    Seed Python, NumPy and PyTorch.
    :param deterministic: cudnn.benchmark off and deterministic cuDNN (CUDA only)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS
    # benchmark picks the fastest algorithm per run, which can change the numbers
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        torch.backends.cudnn.deterministic = True
    print(f"Seed: {seed} (deterministic={deterministic})")

def weights_init(m):
    """Initialise conv weights N(0, 0.02) and batch-norm weights N(1, 0.02)."""
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

def calc_gradient_penalty(netD, real_data, fake_data, device, gp_lambda):
    """
    WGAN-GP gradient penalty on random real/fake mixtures.
    :param gp_lambda: penalty weight
    :return: penalty, and the detached mean gradient norm (for logging)
    """
    # One mixing weight per sample, sized from the batch itself
    alpha = torch.rand(real_data.size(0), 1, 1, 1, 1, device=device)
    alpha = alpha.expand_as(real_data)

    interpolates = alpha * real_data.detach() + ((1 - alpha) * fake_data.detach())
    interpolates.requires_grad_(True)

    disc_interpolates = netD(interpolates)
    gradients = torch.autograd.grad(
        outputs=disc_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(disc_interpolates),
        create_graph=True,
        only_inputs=True
    )[0]

    # reshape, not view: the gradient may be non-contiguous
    gradients = gradients.reshape(gradients.size(0), -1)
    norms = gradients.norm(2, dim=1)  # per sample
    gradient_penalty = ((norms - 1) ** 2).mean() * gp_lambda
    return gradient_penalty, norms.detach().mean()



def format_duration(seconds):
    """e.g. 16620 -> '4 h 37 min'"""
    minutes = int(seconds // 60)
    return f'{minutes // 60} h {minutes % 60:02d} min'


def calc_eta(iteration, total_iterations, elapsed):
    """Print progress and time left, assuming the average speed so far."""
    eta = (total_iterations - iteration) * elapsed / iteration
    print(f'[iteration {iteration}/{total_iterations}] elapsed {format_duration(elapsed)}, '
          f'ETA {format_duration(eta)}')

def decode_phases(img,imtype):
    """
    One-hot n-phase image to greyscale, phases spread evenly over 0-255.
    :param imtype: unused (data is always one-hot n-phase)
    """
    try:
        img = img.detach().cpu()
    except:
        pass
    nphase = img.shape[1]
    return 255*torch.argmax(img, 1)/(nphase-1)
        
def plot_slices(img,slcs,imtype,out_file):
    """
    Save a grid of slices along the three axes.
    :param slcs: slices per axis
    """
    img = decode_phases(img,imtype)[0]
    fig, axs = plt.subplots(slcs, 3)
    for j in range(slcs):
        axs[j, 0].imshow(img[j, :, :])
        axs[j, 1].imshow(img[:, j, :])
        axs[j, 2].imshow(img[:, :, j])
    plt.savefig(out_file)
    plt.close()

def plot_training_curves(data,labels,out_dir,name):
    """Plot several curves into <out_dir>/<name>.png."""

    for datum,lbl in zip(data,labels):
        plt.plot(datum, label = lbl)
    plt.legend()
    plt.savefig(os.path.join(out_dir, name + '.png'))
    plt.close()


def generate_volume(checkpoints_dir, records_dir, imtype, netG, nz = 64, lf = 4, periodic=False, seed=None,
             checkpoint='Gen.pt'):
    """
    Generate a volume into records_dir/generated/<timestamp>_seed<seed>[_iterN]/.
    :param netG: generator instance (weights loaded from checkpoint)
    :param nz: noise channels
    :param lf: noise grid size per side
    :param periodic: per axis, whether to make the volume periodic
    :param seed: already applied with set_seed; recorded only
    :param checkpoint: file in checkpoints_dir, Gen.pt or e.g. Gen_iter001000.pt
    """
    device = get_device()
    # map_location so a CUDA checkpoint loads on MPS/CPU
    checkpoint_path = os.path.join(checkpoints_dir, checkpoint)
    netG.load_state_dict(torch.load(checkpoint_path, map_location=device))
    netG.eval()
    netG.to(device)
    noise = torch.randn(1, nz, lf, lf, lf, device=device)
    if periodic:
        if periodic[0]:
            noise[:, :, :2] = noise[:, :, -2:]
        if periodic[1]:
            noise[:, :, :, :2] = noise[:, :, :, -2:]
        if periodic[2]:
            noise[:, :, :, :, :2] = noise[:, :, :, :, -2:]
    with torch.no_grad():
        raw = netG(noise)
    print('Postprocessing')
    # Phase index per voxel
    gb = torch.argmax(raw.detach().cpu(), 1)[0]
    if periodic:
        if periodic[0]:
            gb = gb[:-1]
        if periodic[1]:
            gb = gb[:,:-1]
        if periodic[2]:
            gb = gb[:,:,:-1]
    # Map phase indices to the data's own grey values (e.g. 0/128/255 for NMC)
    nphase = raw.shape[1]
    phase_values = None
    config_file = os.path.join(records_dir, 'config.json')
    if os.path.exists(config_file):
        with open(config_file) as f:
            phase_values = json.load(f).get('data', {}).get('phase_values')
    if phase_values is None:
        phase_values = [round(255 * k / (nphase - 1)) for k in range(nphase)]
        print(f'No phase values in {config_file}; using evenly spaced values {phase_values}')
    if len(phase_values) != nphase:
        raise ValueError(f'Generator has {nphase} phases but config.json lists {phase_values}')
    tif = np.array(phase_values, dtype=np.uint8)[gb.numpy()]

    # Timestamp first, so sorting the folder names puts the newest last
    gen_id = datetime.datetime.now().strftime('%Y%m%d-%H%M%S') + f'_seed{seed}'
    if checkpoint != 'Gen.pt':
        gen_id += '_' + os.path.splitext(checkpoint)[0].replace('Gen_', '')
    out_dir = os.path.join(records_dir, 'generated', gen_id)
    os.makedirs(out_dir)  # never overwrite
    out_file = os.path.join(out_dir, 'volume.tif')
    tifffile.imwrite(out_file, tif)

    # Middle slice along each axis (z, y, x)
    mid = [n // 2 for n in tif.shape]
    for axis, slc in (('z', tif[mid[0], :, :]), ('y', tif[:, mid[1], :]), ('x', tif[:, :, mid[2]])):
        plt.imsave(os.path.join(out_dir, f'slice_{axis}.png'), slc, cmap='gray', vmin=0, vmax=255)

    info = {
        'run_id': os.path.basename(os.path.normpath(records_dir)),
        'generation_id': gen_id,
        'seed': seed,
        'device': str(device),
        'checkpoint': checkpoint_path,
        'checkpoint_name': checkpoint,
        'nz': nz,
        'lf': lf,
        'periodic': periodic,
        'shape': list(tif.shape),
        'phase_values': phase_values,
        'phase_fractions': {str(v): float((tif == v).mean()) for v in phase_values},
    }
    with open(os.path.join(out_dir, 'generation.json'), 'w') as f:
        json.dump(info, f, indent=2)
    print(f'Saved volume, slices and generation.json to {out_dir}')
    print('Phase fractions:', {v: round(fr, 4) for v, fr in info['phase_fractions'].items()})

    return tif, raw, netG
