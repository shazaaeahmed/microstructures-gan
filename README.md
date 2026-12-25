# microgan: 3D GAN for composite microstructures

[![checks](https://github.com/shazaaeahmed/microstructures-gan/actions/workflows/checks.yml/badge.svg)](https://github.com/shazaaeahmed/microstructures-gan/actions/workflows/checks.yml)
![status: work in progress](https://img.shields.io/badge/status-work%20in%20progress-orange)
![python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

> **Work in progress.** Development is ongoing and the code isn't released for general use yet.

Generating realistic 3D microstructures with a generative adversarial network (GAN). The target application is long unidirectional fibre-reinforced composites. The model is also tested on an isotropic, three-phase Li-ion battery cathode (NMC 532).

This repository develops the code from my MEng individual project at Imperial College London (2025), *Machine-learning assisted generation of realistic composite microstructures in 3D*.

## Approach

[SliceGAN](https://github.com/stke9/SliceGAN) trains a 3D generator against 2D slices, which works well for isotropic materials. On long fibres, however, its output came out patchy and broken along the fibre length: 2D slices can't carry information across the length scales that long fibres need. This project trains on 3D patches instead:

- **WGAN-GP** with a 3D convolutional generator and a 3D critic
- **3D patch sampling:** l³ voxel cubes cut from a segmented 3D TIFF with a set stride, one-hot encoded (one channel per phase) and cached in HDF5
- **Layer lists built from the patch size:** the generator turns a 4³ grid of noise vectors into exactly one patch, with nothing cropped. Every output voxel is built from the same number of inputs, so a larger volume generated from a larger noise grid is built in the same way as a training patch.

## Status

- **Done:** the pipeline has been restructured and debugged into a baseline model. Bugs found and fixed:
  - batch normalisation in the critic, which made each sample's score depend on the rest of its batch and broke the per-sample gradient penalty
  - a crash on partial batches
  - a generator output that was cropped, discarding 7/8 of it
  - a generator update schedule that drifted at epoch boundaries
  - a DataLoader crash on macOS
- **Current:** in short GPU runs at 32³, the critic behaves as WGAN-GP theory predicts, and the estimated distance between real and generated data falls overall. The figure below shows the Wasserstein estimate before and after the batch-norm fix, from two 15-minute runs on an NVIDIA T4 (NMC, same seed and settings).
- **Next:** a full baseline run (20 epochs at 32³), evaluated against the criteria below. After that comes training to convergence, then tuning (learning rates, spectral normalisation, two-time-scale updates) and the fibre dataset.

![Wasserstein estimate during training: with batch norm in the critic it swings between 0 and 2,300; without it, it drops sharply from about 800 to 200, then falls slowly to about 90](docs/figures/wasserstein_batchnorm.png)

## Validation

All of the checks below are saved scripts, each giving PASS or FAIL. `python tests/run_all.py` runs the whole set in about 5 minutes.

- **Reproducibility:** runs are seeded, and each one records its settings, git commit and data hash. A seeded 40-patch training run must reproduce fingerprinted reference weights exactly, so any change to training shows up and has to be re-pinned on purpose.
- **Known answers:** the gradient penalty is compared with the exact value for a linear critic. The microstructure metrics are tested on made-up volumes with known statistics, and against slow loop versions.
- **Model properties:** each sample's critic score is independent of its batch. The generator output matches the patch size for every supported size. A patch generated from part of a noise grid equals the matching region of the full volume.
- **Data pipeline:** phase order is checked from the TIFF through the one-hot patches to the generated volume. The patch cache is reused only when its fingerprint matches.
- **Pass criteria fixed before training:** runs are judged on critic health from the training log and on output statistics compared with a noise floor taken from crops of the real data ([docs/evaluation.md](docs/evaluation.md)).

## Repository layout

```
run_gan.py            settings (dataset, patch size, training) and entry point
microgan/             networks, training loop, patch extraction, metrics, evaluation rules
scripts/              describe and compare volumes, plot training logs, evaluate a run, time training
tests/                check scripts (see tests/README.md)
docs/evaluation.md    pass criteria for a training run
```

## Setup

Python 3.12 with the pinned packages:

```bash
pip install -r requirements.txt
```

**Data is not included.** For the NMC cathode, download `NMC.tif` from the `Examples` folder of the [SliceGAN repository](https://github.com/stke9/SliceGAN) and save it as `data/NMC/NMC.tif`. The fibre dataset is not published yet.

## Usage

Edit the settings at the top of `run_gan.py`, then:

```bash
python run_gan.py 1                                   # train; prints a run ID
python run_gan.py 0 --run <run-id> [--seed N]         # generate a volume from that run
python scripts/plot_log.py <run-id>                   # plot the training log
python scripts/evaluate_run.py --noise-floor data/NMC/NMC.tif --shape 96 95 95   # once per dataset
python scripts/evaluate_run.py <run-id>               # judge the run against docs/evaluation.md
```

Outputs go to `runs/` (or set `MICROGAN_RUNS_DIR`). The device is chosen automatically (CUDA, Apple MPS, then CPU); set `MICROGAN_DEVICE=cpu` to force one.

**Checks:** `python tests/run_all.py` runs everything, and `--quick` skips the training check.
- Five checks need no data (`check_shapes`, `check_gradient_penalty`, `check_metrics`, `check_plot_log`, `check_critic_per_sample`). They run on every push.
- The rest need `data/NMC/NMC.tif`. Items that read the unpublished fibre dataset print SKIP, which never counts as a pass.
- The training check's reference weights were made on the reference machine (Apple Silicon, torch 2.15.0). On other hardware a mismatch can come from the environment rather than the code. Details in [tests/README.md](tests/README.md).

## References

- S. Ahmed, *Machine-learning assisted generation of realistic composite microstructures in 3D*, MEng individual project report, Imperial College London, 2025.
- S. Kench and S. J. Cooper, "Generating three-dimensional structures from a two-dimensional slice with generative adversarial network-based dimensionality expansion", *Nature Machine Intelligence* 3, 299–305 (2021). Code: https://github.com/stke9/SliceGAN
- A. Gayon-Lombardo, L. Mosser, N. P. Brandon and S. J. Cooper, "Pores for thought: generative adversarial networks for stochastic reconstruction of 3D multi-phase electrode microstructures with periodic boundaries", *npj Computational Materials* 6, 82 (2020). The 3D patch-sampling approach follows this work.
- I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin and A. Courville, "Improved training of Wasserstein GANs", *NeurIPS* 2017.

## Credits and licence

The network structure, training loop and utilities are based on SliceGAN by Steve Kench (MIT licence). MIT licence; see [LICENSE](LICENSE), which also contains SliceGAN's licence notice.

## Development

The restructuring, test suite and tooling were developed with the help of [Claude Code](https://claude.com/claude-code) (Anthropic).
