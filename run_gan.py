'''
Train or generate with the 3D WGAN-GP. Set the dataset and network settings below, then:
    python run_gan.py 1                  # train (makes a new run ID)
    python run_gan.py 0 --run <run-id> [--seed N] [--checkpoint Gen_iter001000.pt]   # generate
'''

from microgan import model, networks, util, runs
import argparse
import os

# Everything that acts is in main(), so spawned DataLoader workers can re-import this file safely.

# Runs folder for records/, checkpoints/ and cache/; MICROGAN_RUNS_DIR overrides it
runs_folder = runs.DEFAULT_RUNS_DIR

## Reproducibility
seed = 42
# True: cudnn.benchmark off (repeatable on CUDA, a bit slower)
deterministic = True

## Data Processing
# Segmented 3D TIFF and its number of phases (one one-hot channel per phase)
Datasets = {
    'NMC':         {'data_path': 'data/NMC/NMC.tif', 'img_channels': 3},
    'IdealFibres': {'data_path': 'data/IdealFibres/uniform_hexpacked_8bit_pitch0.5.tif', 'img_channels': 2},
}
dataset = 'NMC'
# Optional suffix for the run ID, e.g. 'lambda5' gives 20261211-101500_NMC_lambda5
run_label = ''

# Derived from the choice above
image_type = 'nphase'
img_channels = Datasets[dataset]['img_channels']
data_path = [Datasets[dataset]['data_path']]  # only the first entry is used
run_name = dataset + ('_' + run_label if run_label else '')
# DataLoader worker processes (0 = load in the main process); affects speed only
num_workers = 0

## Network Architectures
# Patch size l (l^3 voxels) and stride (voxels between patch starts)
img_size, patch_stride = 32,  16
# Noise channels
z_channels = 32
# Noise grid in training: each fake patch is made from lz^3 noise vectors
lz = 4
# Kernel/stride/filters/padding lists for critic (d) and generator (g), see networks.layer_settings
dk, ds, df, dp, gk, gs, gf, gp = networks.layer_settings(img_size, lz, z_channels, img_channels)

## Training
num_epochs = 20
# Incomplete last batch of each epoch is dropped
batch_size = 8
# Adam learning rates for generator (lrg) and critic (lrd), and Adam betas
lrg = 0.0002
lrd = 0.0002
beta1 = 0.5
beta2 = 0.999
# Gradient penalty weight (lambda in WGAN-GP)
Lambda = 10
# Critic steps per generator step
critic_iters = 5

## Saving (in iterations = critic steps; also done once at the end)
checkpoint_every = 500
graphs_every = 500
# Keep a numbered generator copy (Gen_iter001000.pt) this often; 0 = off
keep_checkpoint_every = 1000


def main():
    # 1 = train a new generator, 0 = generate a volume with a trained one
    parser = argparse.ArgumentParser()
    parser.add_argument('training', type=int)
    parser.add_argument('--run', help='run ID to generate from (needed with 0)')
    parser.add_argument('--seed', type=int, help='seed for generating (default: seed above)')
    parser.add_argument('--checkpoint', help="generator file in the run's checkpoints folder to "
                        'generate from, e.g. Gen_iter001000.pt (default: Gen.pt)')
    args = parser.parse_args()
    training = args.training
    if not training and not args.run:
        parser.error('generating needs --run <run-id>')
    if training and args.checkpoint:
        parser.error('--checkpoint is only for generating (0)')
    checkpoint = args.checkpoint or 'Gen.pt'

    run_seed = args.seed if (not training and args.seed is not None) else seed
    util.set_seed(run_seed, deterministic)

    root = runs.runs_dir(runs_folder)
    if training:
        run_id, records_dir, checkpoints_dir = runs.new_run(run_name, root)
    else:
        run_id = args.run
        records_dir, checkpoints_dir = runs.find_run(run_id, root)
        # Fail before building networks, listing the generator files that exist
        if not os.path.isfile(os.path.join(checkpoints_dir, checkpoint)):
            found = sorted(f for f in os.listdir(checkpoints_dir) if f.startswith('Gen') and f.endswith('.pt'))
            raise FileNotFoundError(f'No {checkpoint} in {checkpoints_dir}. '
                                    f'Generator files of run {run_id}: {found or "none"}')

    netD, netG = networks.build_networks(checkpoints_dir, training, dk, ds, df,dp, gk ,gs, gf, gp)

    if training:
        # Saved to config.json; train() adds its own settings
        config = {
            'run': {'run_id': run_id, 'project_name': run_name, 'dataset': dataset,
                    'run_label': run_label, 'runs_dir': root, 'image_type': image_type},
            'architecture': {'dk': dk, 'ds': ds, 'df': df, 'dp': dp,
                             'gk': gk, 'gs': gs, 'gf': gf, 'gp': gp, 'lz': lz},
        }
        h5_path = runs.cache_path(root, data_path[0], img_size, patch_stride)
        model.train(records_dir, checkpoints_dir, h5_path, config, data_path, netD, netG,
                    img_channels, img_size, z_channels, patch_stride, run_seed, deterministic,
                    lz=lz, num_workers=num_workers,
                    num_epochs=num_epochs, batch_size=batch_size, lrg=lrg, lrd=lrd,
                    beta1=beta1, beta2=beta2, Lambda=Lambda, critic_iters=critic_iters,
                    checkpoint_every=checkpoint_every, graphs_every=graphs_every,
                    keep_checkpoint_every=keep_checkpoint_every)
    else:
        img, raw, netG = util.generate_volume(checkpoints_dir, records_dir, image_type, netG(), z_channels, lf=8, periodic=[0, 1, 1], seed=run_seed,
                                      checkpoint=checkpoint)


if __name__ == '__main__':
    main()
