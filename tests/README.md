# Checks

Saved check scripts. Each runs with one command, works in a scratch runs folder that it deletes afterwards, prints a header (date, commit, device, CPU threads), one `PASS` or `FAIL` line per check and a summary.

Run them from the repo folder, with the packages in `requirements.txt` installed:

```bash
python tests/run_all.py           # all checks (~5 min)
python tests/run_all.py --quick   # skip the training check (~2.5 min)
```

**Data.** Data is not included in the repository. `check_gradient_penalty.py`, `check_shapes.py`, `check_critic_per_sample.py`, `check_metrics.py` and `check_plot_log.py` need no data. The others need the NMC file at `data/NMC/NMC.tif` and fail without it. The fibre dataset isn't published yet: the items that read it (in `check_data.py`, `check_patches.py`, `check_phases.py`, `check_smoke.py` and `check_errors.py`) print SKIP when it is missing.

| Command | What it checks | Device | Time |
| --- | --- | --- | --- |
| `python tests/check_batch_sizes.py` | A patch count that isn't a multiple of `batch_size` trains (partial last batch skipped); the gradient penalty works on a smaller batch | CPU | ~12 s |
| `python tests/check_critic_per_sample.py` | One sample's critic score (and its gradient) doesn't depend on the rest of its batch; controls: a copy with batch norm added must show the dependence, eval mode must pass | CPU | ~2 s |
| `python tests/check_data.py` | The training TIFFs are unchanged (sha256, shape, phase values) | CPU | ~2 s |
| `python tests/check_patches.py` | Patch extraction gives identical patches twice, with the expected counts | CPU | ~15 s |
| `python tests/check_cache.py` | The patch cache is reused when it matches and rebuilt when it doesn't | CPU | ~2 s |
| `python tests/check_errors.py` | Common mistakes stop with a clear error (including an unknown `--checkpoint`, or `--checkpoint` when training) | CPU | ~5 s |
| `python tests/check_generator_schedule.py` | The generator steps every `critic_iters` critic steps over the whole run, also when batches per epoch aren't a multiple of `critic_iters`; log.csv's `gen_loss` is filled in exactly those rows | CPU | ~30 s |
| `python tests/check_generation.py` | Generate mode gives the same volume twice; `--checkpoint` loads the named numbered copy and records it | CPU | ~20 s |
| `python tests/check_run_records.py` | log.csv's `grad_norm`, `elapsed_s`, `gen_loss`; config.json's `git_commit` and `git_dirty`; the ETA line; numbered generator copies (same weights with them on or off) | CPU | ~30 s |
| `python tests/check_gradient_penalty.py` | `util.calc_gradient_penalty` gives the exact answer on a linear critic, for any patches, mixing weights and batch size, and the exact gradient with respect to the critic's weights | CPU | ~2 s |
| `python tests/check_shapes.py` | Layer lists from `img_size` (8–128) give exactly `img_size³` from the `lz³` noise grid and one critic score per patch; unsupported sizes are refused; a piece of a noise grid gives the same voxels as the full grid | CPU | ~3 s |
| `python tests/check_phases.py` | Each dataset's `img_channels` equals its number of grey values; channel k is grey value `phase_values[k]` from the TIFF to the patches to a generated volume (a deliberate swap must be caught) | CPU | ~6 s |
| `python tests/check_smoke.py` | The **current** `run_gan.py` settings train and generate on the default device | default | ~35 s |
| `python tests/check_training.py` | Seeded training reproduces the reference weights; a different seed gives different weights; log.csv is consistent; recorded commits are in the git history | CPU, 5 threads | ~2.7 min |
| `python tests/check_metrics.py` | The microstructure metrics on made-up volumes with known answers | CPU | ~1 s |
| `python tests/check_plot_log.py` | `scripts/plot_log.py` on made-up log.csv files: table values, rolling median, cut to the shortest run, outputs, labels, footnotes, errors | CPU | ~5 s |
| `python tests/check_evaluation.py` | The pass-criteria evaluation on made-up logs and volumes with known answers, and `scripts/evaluate_run.py` end to end on a 10-iteration run | CPU | ~40 s |
| `python tests/run_all.py [--quick]` | All of the above (`--quick` skips the training check) | | ~5 min / ~2.5 min |

Add `--keep` to a check to keep its scratch folder (the path is printed) for debugging.

## Which check after which change

| Changed | Run |
| --- | --- |
| Anything | `python tests/run_all.py --quick` |
| Data processing (`preprocessing.py`, patch settings, batching) | `check_patches.py`, `check_cache.py`, `check_batch_sizes.py`, `check_phases.py`, then `check_training.py` |
| Model, loss, training loop, seeding (`networks.py`, `model.py`, `util.py`) | `check_critic_per_sample.py`, `check_gradient_penalty.py`, `check_shapes.py`, `check_generator_schedule.py`, `check_run_records.py`, `check_training.py` and `check_smoke.py` |
| Generation (`util.generate_volume`, `run_gan.py 0`) | `check_generation.py`, `check_phases.py` |
| The `Datasets` table in `run_gan.py` | `check_phases.py`, `check_smoke.py` |
| Settings in `run_gan.py` only | `check_smoke.py` (the training check uses pinned settings) |
| A data file | `check_data.py` and `check_phases.py`; if it fails, update the reference (below) |
| `metrics.py` | `check_metrics.py` |
| `scripts/plot_log.py` | `check_plot_log.py` |
| `evaluation.py`, `scripts/evaluate_run.py` | `check_evaluation.py` |

## Reading the results

- **PASS / FAIL**: one line per check, then a summary. A check script exits with code 0 if everything passed and 1 if anything failed (a crash counts as a FAIL).
- **XFAIL**: a known problem, marked in the check with `expected_failure=<reason>`, that still fails as expected. The script exits with code 2 and `run_all.py` lists it as XFAIL without failing the run. If a line marked as expected to fail **passes**, it counts as a FAIL. No check uses XFAIL at present.
- **SKIP**: an item that couldn't run, because an optional dataset is missing or (training check) the reference's commits belong to another repository. Never counted as a pass. The script exits with code 3 and `run_all.py` lists it as SKIP without failing the run.
- **FAIL in `check_training.py`** when the change wasn't meant to alter training: something changed the weights. Never fix it by updating the reference.
- **FAIL in `check_training.py`** when the change was meant to alter training: expected. Update the reference (below).
- **A WARNING line** (torch version, device, threads or machine differ from the reference's): a fingerprint mismatch may come from the environment, not the code. The repeatability parts still hold.
- **FAIL in `check_smoke.py`**: the line names the step and the line of code where it failed (for example an operation MPS doesn't support).

`run_all.py` exits with code 0 unless a check script failed.

## The reference (`tests/reference.json`)

It holds the values the checks compare against:

- `data`: sha256, shape and phase values of each training TIFF
- `patches`: patch size, stride and patch count per dataset
- `training_check`: the seed, the number of patches, and one named reference per architecture (`baseline`), each with its pinned `run_gan.py` settings, generator and critic fingerprints, the commit and environment it was made with, and a history of earlier fingerprints

A fingerprint is the first 16 hex characters of a sha256 over the weight names and values, so any change in any weight changes it. Seeded runs reproduce only on the same device and CPU thread count, so the training check runs on CPU with 5 threads.

The reference fingerprints were made on the reference machine (`environment` in `reference.json`: Apple Silicon, torch 2.15.0, 5 CPU threads). On another machine or version the weights can differ in the last bits, so a fingerprint mismatch there (with a WARNING line) doesn't by itself mean the code is wrong; the repeatability items still apply.

`check_training.py` also verifies that every commit recorded in `tests/reference.json` is in the git history. They were made in the development repository; when none of them is present, that item is a SKIP. When some are present and others missing, it fails.

### Updating the training reference

Only when a change is meant to alter training:

1. Make the change and commit it.
2. Run `python tests/check_training.py --arch baseline`. It should FAIL on the fingerprints.
3. Run `python tests/check_training.py --update-reference --arch baseline --reason "what changed and why"`. It refuses if there are uncommitted changes besides `tests/reference.json`, trains twice with the reference seed and saves the new fingerprints only if both runs agree. The old fingerprints go into `history`.
4. Run `python tests/check_training.py --arch baseline` again: it should PASS.
5. Commit `tests/reference.json` on its own, right after the change. Don't amend or rebase the change's commit: the reference records its hash, which must stay in history.

If a change makes an architecture's pinned settings unrunnable (for example new layer lists), set it up in `run_gan.py`, commit, then use `--update-reference --repin --arch <name> --reason "..."` in step 3. The settings are taken from `run_gan.py`, the differences are printed, and the old settings go into `history`.

A new architecture: set it up in `run_gan.py`, commit, then `--update-reference --arch <new name> --reason "..."`. `--arch all` checks every named reference.

### Updating the data or patch values

If a data file is replaced on purpose: edit its `sha256`, `shape` and `phase_values` under `data` (get the full sha256 with `python -c "from microgan.preprocessing import file_sha256; print(file_sha256('<path>'))"`), and the patch count under `patches` if it changed.

## Adding a check

A new check `tests/check_<what>.py`:

- starts `harness.Checker(...)` before importing torch or `microgan` (see `tests/harness.py`), so it gets a scratch runs folder, a fixed device and thread count, and the header
- reports each result with `c.result(name, ok, detail)`; a known, not-yet-fixed problem gets `expected_failure='<reason>'`
- takes a few minutes at most
- goes in the tables above
