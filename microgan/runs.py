'''
Run folders. Everything lives under one runs folder:

    <runs folder>/
      records/<run-id>/      things to keep: config.json, notes.md, graphs, generated volumes
      checkpoints/<run-id>/  model files: Gen.pt, Disc.pt, params.data, numbered generator
                             copies Gen_iter001000.pt, ... (keep_checkpoint_every)
      cache/                 patch files, which can be rebuilt from the data

Deleting checkpoints/ or cache/ never touches records/.
'''
import os
import datetime

# runs/ in the repo folder; MICROGAN_RUNS_DIR overrides it
DEFAULT_RUNS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs')


def runs_dir(setting):
    """Absolute path of the runs folder; MICROGAN_RUNS_DIR overrides the setting."""
    folder = os.environ.get('MICROGAN_RUNS_DIR') or setting
    return os.path.abspath(os.path.expanduser(folder))


def new_run(name, root):
    """
    Create the folders for a new training run.
    :param name: suffix of the run ID, e.g. 'NMC'
    :return: run_id, records folder, checkpoints folder
    """
    started = datetime.datetime.now()
    # e.g. 20261210-143205_NMC: sorts by start time
    run_id = started.strftime('%Y%m%d-%H%M%S') + '_' + name
    records = os.path.join(root, 'records', run_id)
    checkpoints = os.path.join(root, 'checkpoints', run_id)
    for folder in (records, checkpoints):
        if os.path.exists(folder):
            raise FileExistsError(f'Run folder already exists: {folder}')
    os.makedirs(records)
    os.makedirs(checkpoints)

    with open(os.path.join(records, 'notes.md'), 'w') as f:
        f.write(f'# Run {run_id}\n\n'
                f'Started: {started.isoformat(timespec="seconds")}\n'
                f'Settings: config.json. Model files: checkpoints/{run_id}/\n\n'
                '## Purpose\n\n\n'
                '## Observations\n\n')
    print(f'Run ID: {run_id}')
    print(f'Records: {records}')
    print(f'Checkpoints: {checkpoints}')
    return run_id, records, checkpoints


def find_run(run_id, root):
    """Records and checkpoints folders of an existing run."""
    records = os.path.join(root, 'records', run_id)
    checkpoints = os.path.join(root, 'checkpoints', run_id)
    if not os.path.isdir(checkpoints):
        available = sorted(os.listdir(os.path.join(root, 'checkpoints'))) \
            if os.path.isdir(os.path.join(root, 'checkpoints')) else []
        raise FileNotFoundError(f'No checkpoints for run {run_id!r} in {root}. '
                                f'Runs with checkpoints: {available}')
    os.makedirs(records, exist_ok=True)
    return records, checkpoints


def cache_path(root, data_file, patch_size, patch_stride):
    """Patch cache path, e.g. cache/NMC_l32_s16.h5 (named after the TIFF)."""
    dataset = os.path.splitext(os.path.basename(data_file))[0]
    folder = os.path.join(root, 'cache')
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f'{dataset}_l{patch_size}_s{patch_stride}.h5')
