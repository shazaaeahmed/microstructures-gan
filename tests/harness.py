'''
Shared code for the check scripts in tests/ (check_*.py).

Every check script:
- works in a scratch runs folder (MICROGAN_RUNS_DIR), deleted at the end unless --keep
- prints a header (date, commit, device, threads, versions), one PASS/FAIL line per check, a summary
- exits 0 if everything passed, 2 if the only failures were expected ones, 1 otherwise

Start Checker BEFORE importing torch or microgan (device and threads must be set first):

    import harness
    with harness.Checker('Patch extraction', device='cpu') as c:
        from microgan import preprocessing
        ...
        c.result('NMC patches identical twice', ok, 'detail')
'''
import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE_FILE = os.path.join(REPO, 'tests', 'reference.json')

# Fixed thread count: it changes the summation order, and so the last bits of the weights
CHECK_THREADS = 5

# Exit code of a check whose only failures were expected (a known problem, not yet fixed)
EXIT_EXPECTED_FAILURES = 2
EXIT_SKIPPED = 3  # passed, but some items were skipped (missing optional data)
# Data every check may assume; any other dataset (e.g. the unpublished fibres) is optional
REQUIRED_DATA = 'data/NMC/NMC.tif'


def missing_optional_data(path):
    """True if path is an optional dataset that isn't on disk (its items are then skipped)."""
    return os.path.normpath(path) != os.path.normpath(REQUIRED_DATA) and not os.path.exists(os.path.join(REPO, path))


def git(*args):
    """Run a git command in the repo and return its output ('' if git fails)."""
    try:
        return subprocess.check_output(['git', *args], cwd=REPO, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ''


def in_history(commit):
    """True if `commit` is HEAD or one of its ancestors."""
    return subprocess.call(['git', 'merge-base', '--is-ancestor', commit, 'HEAD'], cwd=REPO,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0


def load_reference():
    with open(REFERENCE_FILE) as f:
        return json.load(f)


def save_reference(ref):
    with open(REFERENCE_FILE, 'w') as f:
        json.dump(ref, f, indent=2)
        f.write('\n')


def fingerprint(state_dict):
    """
    First 16 hex characters of a sha256 over the sorted parameter names and tensor bytes.
    (Compare weights, not .pt files: torch.save puts the file name inside the file.)
    """
    h = hashlib.sha256()
    for key in sorted(state_dict):
        h.update(key.encode())
        h.update(state_dict[key].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def use_first_patches(n):
    """
    Make training use only the first n patches of the normal patch cache.
    Call after Checker has started (it imports microgan).
    """
    import h5py
    from microgan import preprocessing
    real_load = preprocessing.load_or_build_patches

    def first_patches(data_paths, patch_stride, cache_file, patch_size=64):
        path, info = real_load(data_paths, patch_stride, cache_file, patch_size)
        subset = path.replace('.h5', f'_first{n}.h5')
        if not os.path.exists(subset):
            with h5py.File(path, 'r') as src, h5py.File(subset, 'w') as dst:
                dst.create_dataset('patches', data=src['patches'][:n])
        return subset, info

    preprocessing.load_or_build_patches = first_patches  # model.train() looks it up here


def run_gan_main(argv, settings=None, **overrides):
    """
    Run run_gan.main() with argv (without 'run_gan.py'), after setting run_gan's module
    settings from `settings`, then `overrides`.
    """
    import run_gan
    for name, value in {**(settings or {}), **overrides}.items():
        if not hasattr(run_gan, name):
            raise AttributeError(f'run_gan.py has no setting {name!r}')
        setattr(run_gan, name, value)
    sys.argv = ['run_gan.py', *[str(a) for a in argv]]
    run_gan.main()


def train(settings, seed, num_epochs, label):
    """
    Train with run_gan.main() in the scratch runs folder.
    :param label: added to the run ID (check_<label>), so runs never clash
    :return: (generator weights, critic weights), records folder, run ID
    """
    import torch
    run_gan_main([1], settings, seed=seed, num_epochs=num_epochs, run_name=f'check_{label}')
    root = os.environ['MICROGAN_RUNS_DIR']
    run_id = [r for r in os.listdir(os.path.join(root, 'records')) if r.endswith(f'_check_{label}')][0]
    weights = [torch.load(os.path.join(root, 'checkpoints', run_id, f), map_location='cpu')
               for f in ('Gen.pt', 'Disc.pt')]
    return weights, os.path.join(root, 'records', run_id), run_id


def parser(description):
    """Command-line options shared by all checks (scripts can add their own)."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--keep', action='store_true',
                   help='keep the scratch runs folder (its path is printed) instead of deleting it')
    return p


class Checker:
    """
    Sets up a check run (device, threads, scratch runs folder), records PASS/FAIL results
    and cleans up. Use with 'with'; a crash counts as a FAIL.
    """

    def __init__(self, title, device='cpu', keep=False):
        self.title = title
        self.device = device
        self.keep = keep
        self.results = []   # (name, ok) for every result, expected failures counted as ok
        self.expected = []  # names of the expected failures that did fail
        self.skipped = []   # names of items skipped (missing optional data), never counted as passed

    def __enter__(self):
        if 'torch' in sys.modules:
            raise RuntimeError('harness.Checker must start before torch is imported')
        # Device and threads: read by util.get_device() and by torch when it starts
        if self.device:
            os.environ['MICROGAN_DEVICE'] = self.device
        os.environ['OMP_NUM_THREADS'] = str(CHECK_THREADS)
        # Scratch runs folder: runs.runs_dir() uses MICROGAN_RUNS_DIR when it is set
        self.scratch = tempfile.mkdtemp(prefix='microgan-check-')
        os.environ['MICROGAN_RUNS_DIR'] = self.scratch
        # Run from the repo, so relative data paths in run_gan.py work
        os.chdir(REPO)
        if REPO not in sys.path:
            sys.path.insert(0, REPO)
        import torch
        torch.set_num_threads(CHECK_THREADS)
        self.torch = torch

        dirty = ' (uncommitted changes)' if git('status', '--porcelain', '--untracked-files=no') else ''
        print('=' * 70)
        print(f'CHECK: {self.title}')
        print(f'Date:     {datetime.datetime.now().isoformat(timespec="seconds")}')
        print(f'Commit:   {git("rev-parse", "--short", "HEAD") or "unknown"}{dirty}')
        print(f'Device:   {self.device or "default (CUDA -> MPS -> CPU)"}')
        print(f'Threads:  {torch.get_num_threads()} CPU threads')
        print(f'Versions: torch {torch.__version__}, Python {platform.python_version()}, '
              f'{platform.system()} {platform.machine()}')
        print(f'Scratch:  {self.scratch}')
        print('=' * 70)
        return self

    def environment(self):
        """The conditions a fingerprint depends on (saved with a reference)."""
        import numpy as np
        return {
            'device': self.device,
            'cpu_threads': self.torch.get_num_threads(),
            'torch_version': self.torch.__version__,
            'numpy_version': np.__version__,
            'machine': f'{platform.system()} {platform.machine()}',
        }

    def result(self, name, ok, detail='', expected_failure=None):
        """
        Record and print one check.
        :param expected_failure: None, or the reason this check is known to fail. Then a
            failure prints XFAIL (exit code 2 if nothing else failed) and a pass is a FAIL.
        """
        ok = bool(ok)
        detail = f'  ({detail})' if detail else ''
        if expected_failure is None:
            self.results.append((name, ok))
            print(f'{"PASS" if ok else "FAIL"}  {name}{detail}', flush=True)
        elif not ok:
            self.results.append((name, True))
            self.expected.append(name)
            print(f'XFAIL {name}{detail}  [expected: {expected_failure}]', flush=True)
        else:
            self.results.append((name, False))
            print(f'FAIL  {name}{detail}  [expected to fail ({expected_failure}) but passed: '
                  f'find out why before removing the expectation]', flush=True)
        return ok

    def skip(self, name, reason):
        """Record an item that couldn't run (e.g. optional data missing). Not a pass."""
        self.skipped.append(name)
        print(f'SKIP  {name}  ({reason})', flush=True)

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None and not issubclass(exc_type, SystemExit):
            traceback.print_exception(exc_type, exc, tb)
            self.result(f'check ran to the end (stopped with {exc_type.__name__})', False)
        if self.keep:
            print(f'Kept scratch folder: {self.scratch}')
        else:
            shutil.rmtree(self.scratch, ignore_errors=True)
        failed = [name for name, ok in self.results if not ok]
        print('-' * 70)
        if not self.results and not self.skipped:
            print(f'FAIL: {self.title}: no checks ran')
            failed = ['none ran']
        elif failed:
            print(f'FAIL: {self.title}: {len(failed)} of {len(self.results)} checks failed')
        elif self.expected:
            print(f'PASS with {len(self.expected)} expected failure(s): {self.title}: '
                  f'{len(self.results) - len(self.expected)} of {len(self.results)} checks passed, '
                  f'the rest failed as expected')
            sys.exit(EXIT_EXPECTED_FAILURES)
        elif self.skipped:
            print(f'PASS with {len(self.skipped)} skipped: {self.title}: all {len(self.results)} checks '
                  f'that ran passed; skipped: {", ".join(self.skipped)}')
            sys.exit(EXIT_SKIPPED)
        else:
            print(f'PASS: {self.title}: all {len(self.results)} checks passed')
        sys.exit(1 if failed else 0)
