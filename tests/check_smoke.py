'''
Smoke test: the current run_gan.py settings train and generate on the default device.

    python tests/check_smoke.py [--device cpu|mps|cuda] [--keep]

For each dataset, with the current run_gan.py settings on the default device (CUDA -> MPS -> CPU):
  1. 1 epoch on the first 40 patches: every logged score is finite
  2. generation: the volume has only the data's phase values
A failure names the line of code where it happened. ~35 s on MPS.
'''
import harness

p = harness.parser(__doc__.strip().splitlines()[0])
p.add_argument('--device', default=None, help='force a device (default: CUDA -> MPS -> CPU)')
args = p.parse_args()

with harness.Checker('Smoke test (current settings, default device)', device=args.device,
                     keep=args.keep) as c:
    import csv
    import json
    import math
    import os
    import traceback
    import numpy as np
    import tifffile
    import run_gan
    from microgan import util

    print(f'Device chosen: {util.get_device()}')
    harness.use_first_patches(40)
    current = {name: getattr(run_gan, name) for name in dir(run_gan) if not name.startswith('_')}

    def failed_at(stage, e):
        """Report where a stage failed: the last line of our code in the traceback."""
        frames = [f for f in traceback.extract_tb(e.__traceback__) if harness.REPO in f.filename]
        where = (f'{os.path.relpath(frames[-1].filename, harness.REPO)}:{frames[-1].lineno} '
                 f'`{frames[-1].line}`') if frames else 'outside the project code'
        traceback.print_exception(e)
        return f'{type(e).__name__}: {str(e)[:150]} at {where}'

    for name, info in run_gan.Datasets.items():
        if harness.missing_optional_data(info['data_path']):
            c.skip(f'{name}: smoke test', f"{info['data_path']} not found (optional dataset)")
            continue
        n = info['img_channels']
        # Same settings as run_gan.py, with the dataset's channels at both ends of the networks
        settings = dict(dataset=name, data_path=[info['data_path']], img_channels=n,
                        df=[n] + current['df'][1:], gf=current['gf'][:-1] + [n],
                        num_workers=0, run_name=f'check_smoke_{name}')
        try:
            harness.run_gan_main([1], settings, num_epochs=1)
        except Exception as e:
            c.result(f'{name}: training steps run', False, failed_at('training', e))
            continue
        root = os.environ['MICROGAN_RUNS_DIR']
        run_id = [r for r in os.listdir(os.path.join(root, 'records')) if r.endswith(f'_check_smoke_{name}')][0]
        records = os.path.join(root, 'records', run_id)
        with open(os.path.join(records, 'log.csv')) as f:
            rows = list(csv.DictReader(f))
        finite = rows and all(math.isfinite(float(r[k])) for r in rows
                              for k in ('critic_real', 'critic_fake', 'gradient_penalty', 'grad_norm'))
        c.result(f'{name}: training steps run, all scores finite', finite, f'{len(rows)} critic steps')

        try:
            harness.run_gan_main([0, '--run', run_id], settings)
        except Exception as e:
            c.result(f'{name}: generate_volume generates a volume', False, failed_at('generation', e))
            continue
        gen = sorted(os.listdir(os.path.join(records, 'generated')))[-1]
        vol = tifffile.imread(os.path.join(records, 'generated', gen, 'volume.tif'))
        with open(os.path.join(records, 'config.json')) as f:
            phase_values = json.load(f)['data']['phase_values']
        found = sorted(int(v) for v in np.unique(vol))
        c.result(f'{name}: generate_volume generates a volume', set(found) <= set(phase_values),
                 f'{vol.shape}, values {found}')
