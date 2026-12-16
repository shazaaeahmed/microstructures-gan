'''
Time the real training on one device, to estimate how long full runs take.

    python scripts/benchmark_training.py --device cpu --size 32 --minutes 15 --rebuild-cache
    python scripts/benchmark_training.py --device mps --size 64 --minutes 15
    python scripts/benchmark_training.py --summary        # table of every benchmark so far

Trains with run_gan.py's settings (patch size and layer lists overridden in memory) for
--minutes, then reports s/it, a 20-epoch estimate and peak memory in
records/<run-id>/benchmark.json. Don't generate from a benchmark run: checkpoints may be partial.
'''
import argparse
import csv
import datetime
import glob
import json
import os
import platform
import resource
import subprocess
import sys
import threading
import time
import _thread

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = 20          # warm-up iterations left out of the timing
EST_EPOCHS = 20    # the estimate is for a run of this many epochs
STRIDE = 16

p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
p.add_argument('--device', choices=['cpu', 'mps', 'cuda'], help='device to train on')
p.add_argument('--size', type=int, help='patch size, e.g. 32 or 64 (stride is 16)')
p.add_argument('--minutes', type=float, default=15, help='training time before stopping (default 15)')
p.add_argument('--rebuild-cache', action='store_true',
               help="delete this size's patch cache first, so the build is timed")
p.add_argument('--summary', action='store_true', help='print a Markdown table of all benchmarks and stop')
args = p.parse_args()
if not args.summary and (args.device is None or args.size is None):
    p.error('give --device and --size (or --summary)')

# Must be set before torch is imported
if args.device:
    os.environ['MICROGAN_DEVICE'] = args.device
os.chdir(REPO)  # run_gan.py's data paths are relative to the repo
sys.path.insert(0, REPO)
import torch
import run_gan
from microgan import networks, preprocessing, runs, util

root = runs.runs_dir(run_gan.runs_folder)


def summary():
    files = sorted(glob.glob(os.path.join(root, 'records', '*', 'benchmark.json')))
    if not files:
        sys.exit(f'No benchmarks yet in {root}/records. Run one first, e.g.\n'
                 f'  python scripts/benchmark_training.py --device cpu --size 32')
    def num(x, fmt):
        return '' if x is None else format(x, fmt)
    print('| run | machine | device | size | patches | iterations timed | s/it first ⅓ | s/it last ⅓ '
          '| last/first | peak RAM GB | peak GPU GB | patch build s | est. 20 epochs | start delay |')
    print('|' + ' --- |' * 14)
    for f in files:
        b = json.load(open(f))
        t = b.get('timing', {})
        build = b['patch_build']
        build_s = f"{build['seconds']:.0f}" + ('' if build['built'] else ' (reused)')
        est = util.format_duration(t['est_20_epochs_s']) if t.get('est_20_epochs_s') else ''
        delay = util.format_duration(b['start_delay_s']) if b.get('start_delay_s') is not None else ''
        note = f" ({b['stopped']})" if b.get('stopped') not in (None, 'time limit') else ''
        print(f"| {b['run_id']}{note} | {b['machine']} | {b['device']} | {b['size']} | {b['patches']} "
              f"| {t.get('iterations_timed', 0)} | {num(t.get('s_per_it_first_third'), '.3f')} "
              f"| {num(t.get('s_per_it_last_third'), '.3f')} | {num(t.get('last_over_first'), '.2f')} "
              f"| {num(b['peak_ram_gb'], '.1f')} | {num(b.get('peak_gpu_gb'), '.1f')} | {build_s} | {est} | {delay} |")


if args.summary:
    summary()
    sys.exit(0)

if args.device == 'mps' and not torch.backends.mps.is_available():
    sys.exit('MPS (the Mac GPU) is not available here. Use --device cpu.')
if args.device == 'cuda' and not torch.cuda.is_available():
    sys.exit('CUDA is not available here. Use --device cpu (or mps on a Mac).')
try:
    layers = networks.layer_settings(args.size, run_gan.lz, run_gan.z_channels, run_gan.img_channels)
except ValueError as e:
    sys.exit(f'--size {args.size} is not supported: {e}')


def command(*cmd):
    """Output of a shell command, or '' if it fails."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ''


def peak_ram_gb():
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if platform.system() == 'Darwin' else rss / 1e6


def machine_name():
    if args.device == 'cuda':
        return torch.cuda.get_device_name(0)
    if platform.system() == 'Darwin':
        return command('sysctl', '-n', 'machdep.cpu.brand_string') or platform.machine()
    for line in open('/proc/cpuinfo') if os.path.exists('/proc/cpuinfo') else []:
        if line.startswith('model name'):
            return line.split(':', 1)[1].strip()
    return platform.processor() or platform.machine()


def mac_conditions():
    """Power source and thermal state (macOS only), to spot throttled runs."""
    if platform.system() != 'Darwin':
        return None
    return {'power': command('pmset', '-g', 'ps').splitlines()[0:1],
            'thermal': command('pmset', '-g', 'therm')}


# ---- Settings for this size, set in memory
run_gan.img_size, run_gan.patch_stride = args.size, STRIDE
(run_gan.dk, run_gan.ds, run_gan.df, run_gan.dp,
 run_gan.gk, run_gan.gs, run_gan.gf, run_gan.gp) = layers
run_gan.run_label = f'bench_{args.device}_{args.size}'
run_gan.run_name = f'{run_gan.dataset}_{run_gan.run_label}'

result = {'device': args.device, 'size': args.size, 'stride': STRIDE, 'minutes': args.minutes,
          'machine': machine_name(), 'system': f'{platform.system()} {platform.machine()}',
          'torch_version': torch.__version__, 'cpu_threads': torch.get_num_threads(),
          'batch_size': run_gan.batch_size, 'num_workers': run_gan.num_workers,
          'started': datetime.datetime.now().isoformat(timespec='seconds'),
          'conditions_start': mac_conditions()}
print(f"Benchmark: {args.device} ({result['machine']}), {args.size}^3 patches, stride {STRIDE}, "
      f"{args.minutes:g} min of training")

# ---- 1. Patch building, timed on its own
cache = runs.cache_path(root, run_gan.data_path[0], args.size, STRIDE)
if args.rebuild_cache and os.path.exists(cache):
    os.remove(cache)
cache_existed = os.path.exists(cache)
t0 = time.time()
_, info = preprocessing.load_or_build_patches(run_gan.data_path, patch_stride=STRIDE, cache_file=cache, patch_size=args.size)
result['patch_build'] = {'seconds': round(time.time() - t0, 1), 'built': not cache_existed,
                         'cache_gb': round(os.path.getsize(cache) / 1e9, 2)}
result['patches'] = info['num_patches']
result['peak_ram_after_build_gb'] = round(peak_ram_gb(), 2)

# ---- 2. Training, stopped after --minutes by a watcher thread
run_ids = []
real_new_run = runs.new_run
def new_run_recorded(*a, **k):          # capture the run ID made inside run_gan.main()
    out = real_new_run(*a, **k)
    run_ids.append(out[0])
    return out
runs.new_run = new_run_recorded

done = threading.Event()
state = {'time_up': False, 'peak_mps': 0}
def watcher(deadline):
    while not done.wait(1):
        if args.device == 'mps':
            state['peak_mps'] = max(state['peak_mps'], torch.mps.driver_allocated_memory())
        if time.time() >= deadline:
            state['time_up'] = True
            _thread.interrupt_main()     # raises KeyboardInterrupt in the training loop
            return

if args.device == 'cuda':
    torch.cuda.reset_peak_memory_stats()
sys.argv = ['run_gan.py', '1']
threading.Thread(target=watcher, args=(time.time() + args.minutes * 60,), daemon=True).start()
try:
    run_gan.main()
    result['stopped'] = 'finished all epochs'
except KeyboardInterrupt:
    result['stopped'] = 'time limit' if state['time_up'] else 'interrupted (Ctrl-C)'
except Exception as e:
    result['stopped'] = 'error'
    result['error'] = f'{type(e).__name__}: {e}'
finally:
    done.set()

if not run_ids:
    sys.exit(f"Training stopped before the run folder was made: {result.get('error', result['stopped'])}")
run_id = run_ids[0]
records = os.path.join(root, 'records', run_id)
result['run_id'] = run_id
result['peak_ram_gb'] = round(peak_ram_gb(), 2)
if args.device == 'mps':
    result['peak_gpu_gb'] = round(state['peak_mps'] / 1e9, 2)
    result['peak_gpu_note'] = 'largest of once-a-second samples of torch.mps.driver_allocated_memory()'
elif args.device == 'cuda':
    result['peak_gpu_gb'] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    result['peak_gpu_allocated_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
result['conditions_end'] = mac_conditions()

# ---- 3. Seconds per iteration from log.csv
with open(os.path.join(records, 'log.csv')) as f:
    elapsed = [float(row['elapsed_s']) for row in csv.DictReader(f)]
timing = {'iterations': len(elapsed)}
k = (len(elapsed) - SKIP) // 3   # iterations in a third
if k >= 1:
    # elapsed[i] is taken after iteration i+1, so a third's time runs from the row before it
    first = (elapsed[SKIP + k - 1] - elapsed[SKIP - 1]) / k
    last = (elapsed[-1] - elapsed[-1 - k]) / k
    per_epoch = result['patches'] // run_gan.batch_size   # drop_last
    timing.update({'iterations_timed': len(elapsed) - SKIP, 'iterations_per_third': k,
                   's_per_it_first_third': round(first, 4), 's_per_it_last_third': round(last, 4),
                   'last_over_first': round(last / first, 3),
                   'iterations_per_epoch': per_epoch,
                   'est_20_epochs_s': round(EST_EPOCHS * per_epoch * last + result['patch_build']['seconds'])})
result['timing'] = timing

with open(os.path.join(records, 'benchmark.json'), 'w') as f:
    json.dump(result, f, indent=2)

print('\n' + '=' * 70)
print(f"Stopped: {result['stopped']}" + (f" ({result['error']})" if 'error' in result else ''))
print(f"Patch building: {result['patch_build']['seconds']} s"
      + ('' if result['patch_build']['built'] else ' (cache reused; add --rebuild-cache to time a build)'))
if 's_per_it_first_third' in timing:
    print(f"Seconds per iteration: first third {timing['s_per_it_first_third']:.3f}, "
          f"last third {timing['s_per_it_last_third']:.3f} (x{timing['last_over_first']:.2f}), "
          f"{timing['iterations_timed']} iterations timed")
    print(f"Estimated time for {EST_EPOCHS} epochs: {util.format_duration(timing['est_20_epochs_s'])}")
else:
    print(f"Only {len(elapsed)} iterations: too few to time (the first {SKIP} are skipped). "
          f"Run again with a larger --minutes.")
print(f"Peak RAM {result['peak_ram_gb']} GB" + (f", peak GPU {result['peak_gpu_gb']} GB" if 'peak_gpu_gb' in result else ''))
print(f"Saved: {os.path.join(records, 'benchmark.json')}")
print('Table of all benchmarks: python scripts/benchmark_training.py --summary')
sys.exit(1 if result['stopped'] == 'error' else 0)
