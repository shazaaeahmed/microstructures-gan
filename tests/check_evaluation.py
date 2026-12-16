'''
Check: the pass-criteria evaluation (microgan/evaluation.py, scripts/evaluate_run.py).

    python tests/check_evaluation.py [--keep]

Pure functions on made-up data with known answers:
  1. log_health: a log built to satisfy the theory exactly (ratio 1, slope spread 8%, distance
     falling) passes B2-B5; then one fault at a time fails the right item and only that one:
     a penalty spike, a slow rise of 5% per window, ratio 1.3, slope spread 25% (17%:
     investigate), ratio 0.85 (investigate); a spike before iteration 500 and a noisy ratio
     where g <= 1.3 are not scored
  2. feature_size: random voxels -> 1; alternating slabs of width 20 -> 7 (the normalised
     curve is 1 - r/10, first below 1/e = 0.368 at r = 7); along the slabs -> None (never drops)
  3. voxel_agreement: identical -> 1; independent random at fractions f -> sum f^2
  4. crops: 8 crops of the right shape, no overlap; too small a volume is refused
  5. floor_summary, within_floor, trend, c_outcome, d_verdict on hand-made numbers
  6. section A: a NaN in log.csv and a missing numbered copy each fail
End to end, in the scratch runs folder: a 10-iteration run on 40 NMC patches with copies at
iterations 5 and 10, a noise floor from the real NMC data, then evaluate_run.py on the run:
every section written, a second evaluation reuses the generations (no new folders), and a
noise floor of the wrong crop shape stops with a clear error (structure only, not verdicts).
~1.5 min on CPU.
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Pass-criteria evaluation', device='cpu', keep=args.keep) as c:
    import json
    import math
    import os
    import subprocess
    import sys
    import numpy as np
    from microgan import evaluation as ev
    sys.path.insert(0, os.path.join(harness.REPO, 'scripts'))
    import evaluate_run

    LAM = 10

    # ------------------------------------------------ 1. log_health
    def make_log(n=3000, ratio=1.0, spread=0.08, rise=None, spike_at=None, g_of=None):
        """Rows with g falling from 4 to 2.5, W = ratio * 2 lam g (g-1) and
        GP = lam ((g-1)^2 + (spread g)^2), so ratio and spread are known exactly.
        rise: distance grows by this factor per 250 iterations instead of falling."""
        rows = []
        for i in range(1, n + 1):
            if g_of:
                g = g_of(i)
            elif rise:
                # distance 2 lam (g-1) growing by `rise` per 250 iterations
                g = 1 + 1.5 * (1 + rise) ** (i / 250)
            else:
                g = 4 - 1.5 * i / n
            W = ratio * 2 * LAM * g * (g - 1)
            gp = LAM * ((g - 1) ** 2 + (spread * g) ** 2)
            if spike_at == i:
                gp *= 20
            rows.append({'iteration': i, 'wasserstein': W, 'grad_norm': g, 'gradient_penalty': gp})
        return rows

    def verdicts(rows):
        h = ev.log_health(rows, LAM)
        return {k: h[k]['verdict'] for k in ('B2', 'B3', 'B4', 'B5')}, h

    P, I, F, N = ev.PASS, ev.INVESTIGATE, ev.FAIL, ev.NOT_SCORED
    v, h = verdicts(make_log())
    w = h['windows'][4]
    c.result('1a. theory-exact log: B2-B5 all PASS', v == {'B2': P, 'B3': P, 'B4': P, 'B5': P}, str(v))
    c.result('1b. window medians are the known values (ratio 1, spread 8%)',
             abs(w['ratio'] - 1) < 1e-9 and abs(w['spread'] - 0.08) < 1e-9,
             f'ratio {w["ratio"]:.6f}, spread {w["spread"]:.6f}')
    cases = [
        ('1c. penalty spike after 500 → only B5 FAIL', make_log(spike_at=1500), {'B2': P, 'B3': P, 'B4': P, 'B5': F}),
        ('1d. spike before 500 → not counted', make_log(spike_at=300), {'B2': P, 'B3': P, 'B4': P, 'B5': P}),
        ('1e. slow rise of 5% per window → only B4 FAIL', make_log(rise=0.05), {'B2': P, 'B3': P, 'B4': F, 'B5': P}),
        ('1f. ratio 1.3 → only B2 FAIL', make_log(ratio=1.3), {'B2': F, 'B3': P, 'B4': P, 'B5': P}),
        ('1g. ratio 0.85 → only B2 INVESTIGATE', make_log(ratio=0.85), {'B2': I, 'B3': P, 'B4': P, 'B5': P}),
        ('1h. slope spread 25% → only B3 FAIL', make_log(spread=0.25), {'B2': P, 'B3': F, 'B4': P, 'B5': P}),
        ('1i. slope spread 17% → only B3 INVESTIGATE', make_log(spread=0.17), {'B2': P, 'B3': I, 'B4': P, 'B5': P}),
        ('1j. g ≤ 1.3 with ratio 2 → B2 not scored', make_log(ratio=2.0, g_of=lambda i: 1.2 - 0.1 * i / 3000),
         {'B2': N, 'B3': P, 'B4': P, 'B5': P}),
    ]
    for name, rows, want in cases:
        got, _ = verdicts(rows)
        c.result(name, got == want, f'got {got}')

    # ------------------------------------------------ 2. feature_size
    from microgan import metrics
    rng = np.random.default_rng(0)
    noise = rng.random((40, 40, 200)) < 0.5
    fs_noise = ev.feature_size(metrics.two_point(noise, 2, 48), float(noise.mean()))
    slabs = np.zeros((40, 40, 200), bool)
    for start in range(0, 200, 40):
        slabs[:, :, start:start + 20] = True  # slabs of width 20 along x, period 40
    f = float(slabs.mean())
    fs_slab = ev.feature_size(metrics.two_point(slabs, 2, 48), f)
    fs_along = ev.feature_size(metrics.two_point(slabs, 0, 30), f)
    c.result('2a. random voxels: feature size 1', fs_noise == 1, f'got {fs_noise}')
    c.result('2b. slabs of width 20: feature size 7 (1 - r/10 first below 1/e)', fs_slab == 7, f'got {fs_slab}')
    c.result('2c. along the slabs: never drops (None)', fs_along is None, f'got {fs_along}')

    # ------------------------------------------------ 3. voxel_agreement
    fr = [0.5, 0.38, 0.12]
    a = rng.choice(3, size=(64, 64, 64), p=fr)
    b = rng.choice(3, size=(64, 64, 64), p=fr)
    chance = sum(x * x for x in fr)
    c.result('3a. identical volumes: agreement 1', ev.voxel_agreement(a, a) == 1.0)
    got = ev.voxel_agreement(a, b)
    c.result('3b. independent volumes: agreement = sum f^2', abs(got - chance) < 0.005, f'{got:.4f} vs {chance:.4f}')

    # ------------------------------------------------ 4. crops
    vol = np.arange(200 * 190 * 190, dtype=np.int64).reshape(200, 190, 190)
    pieces = ev.crops(vol, (96, 95, 95))
    seen = np.concatenate([p.ravel() for _, p in pieces])
    c.result('4a. 8 crops of 96×95×95, no voxel in two crops',
             len(pieces) == 8 and all(p.shape == (96, 95, 95) for _, p in pieces) and len(np.unique(seen)) == seen.size,
             f'{len(pieces)} crops')
    try:
        ev.crops(vol, (101, 95, 95))
        refused = False
    except ValueError:
        refused = True
    c.result('4b. a volume too small for 8 crops is refused', refused)

    # ------------------------------------------------ 5. floor, trend, outcomes
    whole = {'fraction 0': 0.5, 'axis difference 0': 0.0}
    crop_m = [{'fraction 0': 0.48, 'axis difference 0': 1.0}, {'fraction 0': 0.53, 'axis difference 0': 2.0}]
    fl = ev.floor_summary(whole, crop_m)
    ok = (abs(fl['fraction 0']['min'] + 0.02) < 1e-12 and abs(fl['fraction 0']['max'] - 0.03) < 1e-12
          and fl['axis difference 0']['max'] == 2.0)
    c.result('5a. floor_summary: differences from whole, axis difference as values', ok, str(fl))
    c.result('5b. within_floor: inside [min, max] yes, outside no; axis difference up to max',
             ev.within_floor('fraction 0', 0.01, fl) and not ev.within_floor('fraction 0', -0.05, fl)
             and ev.within_floor('axis difference 0', 2.0, fl) and not ev.within_floor('axis difference 0', 2.5, fl))
    c.result('5c. trend: shrinking, flat, growing (by size, against the range)',
             ev.trend([0.1, 0.05, 0.02], 0.03) == 'shrinking' and ev.trend([0.05, 0.06], 0.03) == 'flat'
             and ev.trend([0.01, 0.1], 0.03) == 'growing' and ev.trend([-0.1, 0.02], 0.03) == 'shrinking')
    c.result('5d. c_outcome: baseline candidate / run longer / next question',
             ev.c_outcome({'a': True, 'b': True}, {'a': 'flat', 'b': 'flat'}, True) == 'baseline candidate'
             and ev.c_outcome({'a': False, 'b': True}, {'a': 'shrinking', 'b': 'flat'}, True) == 'run longer'
             and ev.c_outcome({'a': False, 'b': True}, {'a': 'shrinking', 'b': 'growing'}, True) == 'next question'
             and ev.c_outcome({'a': False, 'b': True}, {'a': 'shrinking', 'b': 'flat'}, False) == 'next question'
             and ev.c_outcome({'a': False, 'b': True}, {'a': 'flat', 'b': 'flat'}, True) == 'next question')
    c.result('5e. d_verdict: collapse at 0.9, investigate above the real pairs, else pass',
             ev.d_verdict([0.95, 0.92, 0.9], 0.45)[0] == F and ev.d_verdict([0.6, 0.6, 0.6], 0.45)[0] == I
             and ev.d_verdict([0.42, 0.41, 0.43], 0.45)[0] == P)

    # ------------------------------------------------ end to end
    reference = harness.load_reference()
    check = reference['training_check']
    settings = check['architectures']['baseline']['settings']
    harness.use_first_patches(check['num_patches'])
    _, records, run_id = harness.train({**settings, 'keep_checkpoint_every': 5}, check['seed'], 2, 'evaluation')
    root = os.environ['MICROGAN_RUNS_DIR']
    script = os.path.join(harness.REPO, 'scripts', 'evaluate_run.py')
    nmc = os.path.join(harness.REPO, settings['data_path'][0])

    def run(*argv):
        return subprocess.run([sys.executable, script, *argv], cwd=harness.REPO, capture_output=True, text=True)

    floor_dir = os.path.join(root, 'floor')
    done = run('--noise-floor', nmc, '--shape', '96', '95', '95', '--out', floor_dir)
    with open(os.path.join(floor_dir, 'noise_floor.json')) as fh:
        fl = json.load(fh)
    c.result('6a. noise floor: 8 crops, 28 pairs, fractions of the data',
             done.returncode == 0 and len(fl['crops']) == 8 and len(fl['pair_agreement']['values']) == 28
             and fl['phase_values'] == [0, 128, 255], f'exit {done.returncode}, phases {fl["phase_values"]}')

    floor_file = os.path.join(floor_dir, 'noise_floor.json')
    done = run(run_id, '--floor', floor_file)
    out = os.path.join(records, 'evaluation')
    md = open(os.path.join(out, 'evaluation.md')).read() if os.path.isfile(os.path.join(out, 'evaluation.md')) else ''
    c.result('6b. evaluation written: sections A-D, json and trend.png',
             done.returncode == 0 and all(s in md for s in ('## A.', '## B.', '## C.', '## D.'))
             and os.path.isfile(os.path.join(out, 'evaluation.json')) and os.path.isfile(os.path.join(out, 'trend.png')),
             f'exit {done.returncode}' + (f': {done.stderr[-300:]}' if done.returncode else ''))
    with open(os.path.join(out, 'evaluation.json')) as fh:
        result = json.load(fh)
    pts = [p['checkpoint'] for p in result['C']['points']]
    c.result('6c. C uses every numbered copy and Gen.pt; A counts 10 iterations and both copies',
             pts == ['Gen_iter000005.pt', 'Gen_iter000010.pt', 'Gen.pt']
             and result['A']['iterations']['verdict'] == P and result['A']['checkpoint files']['verdict'] == P,
             f'{pts}; {result["A"]["iterations"]["detail"]}; {result["A"]["checkpoint files"]["detail"]}')
    gens = sorted(os.listdir(os.path.join(records, 'generated')))
    run(run_id, '--floor', floor_file)
    gens2 = sorted(os.listdir(os.path.join(records, 'generated')))
    c.result('6d. 6 generations (3 copies + 3 seeds), reused by a second evaluation',
             len(gens) == 6 and gens2 == gens, f'{len(gens)} then {len(gens2)}')

    bad_dir = os.path.join(root, 'floor64')
    run('--noise-floor', nmc, '--shape', '64', '64', '64', '--out', bad_dir)
    done = run(run_id, '--floor', os.path.join(bad_dir, 'noise_floor.json'))
    c.result('6e. a noise floor of the wrong crop shape stops with a clear error',
             done.returncode != 0 and 'Remake the floor' in (done.stderr + done.stdout), f'exit {done.returncode}')

    # section A on known-bad inputs (in-process)
    config = json.load(open(os.path.join(records, 'config.json')))
    rows = evaluate_run.read_log(os.path.join(records, 'log.csv'))
    from microgan import runs
    _, checkpoints = runs.find_run(run_id, root)
    nan_rows = [dict(r) for r in rows]
    nan_rows[3]['grad_norm'] = 'nan'
    a_nan = evaluate_run.section_a(nan_rows, config, checkpoints)
    c.result('6f. a NaN in log.csv fails A', a_nan['no NaN or inf']['verdict'] == F, a_nan['no NaN or inf']['detail'])
    os.rename(os.path.join(checkpoints, 'Gen_iter000005.pt'), os.path.join(checkpoints, 'moved.pt'))
    a_missing = evaluate_run.section_a(rows, config, checkpoints)
    os.rename(os.path.join(checkpoints, 'moved.pt'), os.path.join(checkpoints, 'Gen_iter000005.pt'))
    c.result('6g. a missing numbered copy fails A', a_missing['checkpoint files']['verdict'] == F,
             a_missing['checkpoint files']['detail'])
