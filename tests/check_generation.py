'''
Check: generate mode gives the same volume twice, and can generate from a numbered copy.

    python tests/check_generation.py [--keep]

Trains 10 iterations on the first 40 NMC patches (copies at iterations 5 and 10), then:
  1. `run_gan.py 0 --run <run-id>` twice with the same seed: identical volume.tif
     files, with only the data's phase values
  2. `--checkpoint Gen_iter000010.pt` (the same weights as the final Gen.pt), same
     seed: the same volume as from Gen.pt
  3. `--checkpoint Gen_iter000005.pt`: that file is loaded, its folder ends in
     _iter000005 and generation.json names it
~25 s on CPU.
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Generation is repeatable', device='cpu', keep=args.keep) as c:
    import json
    import os
    import time
    import numpy as np
    import tifffile
    import torch

    reference = harness.load_reference()
    check = reference['training_check']
    settings = check['architectures']['baseline']['settings']
    harness.use_first_patches(check['num_patches'])
    _, records, run_id = harness.train({**settings, 'keep_checkpoint_every': 5}, check['seed'], 2, 'generation')

    # Record which files torch.load opens (generate_volume looks it up as torch.load)
    loaded = []
    real_load = torch.load

    def recording_load(f, *a, **kw):
        loaded.append(os.path.basename(str(f)))
        return real_load(f, *a, **kw)

    def generate(*extra):
        """Generate once; return its folder name, generation.json and volume."""
        # Generation folders are named by the second; wait for the next so two can't clash
        time.sleep(1.05 - time.time() % 1)
        before = set(os.listdir(os.path.join(records, 'generated'))) \
            if os.path.isdir(os.path.join(records, 'generated')) else set()
        loaded.clear()
        torch.load = recording_load
        try:
            harness.run_gan_main([0, '--run', run_id, *extra], settings, seed=check['seed'])
        finally:
            torch.load = real_load
        new = sorted(set(os.listdir(os.path.join(records, 'generated'))) - before)
        folder = os.path.join(records, 'generated', new[0])
        with open(os.path.join(folder, 'generation.json')) as f:
            info = json.load(f)
        return new, info, tifffile.imread(os.path.join(folder, 'volume.tif')), list(loaded)

    # 1. Gen.pt twice
    runs_default = [generate() for _ in range(2)]
    c.result('two generation folders written', all(len(r[0]) == 1 for r in runs_default),
             ', '.join(r[0][0] for r in runs_default if r[0]))
    a, b = runs_default[0][2], runs_default[1][2]
    c.result('volumes identical', a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b),
             f'{a.shape}, {a.dtype}')
    with open(os.path.join(records, 'config.json')) as f:
        phase_values = json.load(f)['data']['phase_values']  # recorded from the data at training
    found = sorted(int(v) for v in np.unique(a))
    c.result('only the data\'s phase values', set(found) <= set(phase_values),
             f'found {found}, data has {phase_values}')
    info = runs_default[0][1]
    c.result('default: Gen.pt loaded and named in generation.json',
             runs_default[0][3] == ['Gen.pt'] and info.get('checkpoint_name') == 'Gen.pt'
             and info.get('checkpoint', '').endswith('Gen.pt'),
             f'loaded {runs_default[0][3]}, checkpoint_name {info.get("checkpoint_name")}')

    # 2. The copy at the last iteration has Gen.pt's weights, so it gives the same volume
    new10, info10, vol10, loaded10 = generate('--checkpoint', 'Gen_iter000010.pt')
    c.result('Gen_iter000010.pt (= Gen.pt): same volume as Gen.pt',
             loaded10 == ['Gen_iter000010.pt'] and np.array_equal(vol10, a),
             f'loaded {loaded10}')

    # 3. An earlier copy is really the file loaded, and is recorded
    new5, info5, vol5, loaded5 = generate('--checkpoint', 'Gen_iter000005.pt')
    c.result('Gen_iter000005.pt: that file is loaded', loaded5 == ['Gen_iter000005.pt'], f'loaded {loaded5}')
    c.result('Gen_iter000005.pt: folder ends in _iter000005, generation.json names it',
             len(new5) == 1 and new5[0].endswith('_iter000005')
             and info5.get('checkpoint_name') == 'Gen_iter000005.pt'
             and info5.get('checkpoint', '').endswith('Gen_iter000005.pt'),
             f'{new5}, checkpoint_name {info5.get("checkpoint_name")}')
    differ = float((vol5 != a).mean()) if vol5.shape == a.shape else 1.0
    print(f'INFO  Gen_iter000005.pt vs Gen.pt volume: {differ:.1%} of voxels differ (not a check)')
