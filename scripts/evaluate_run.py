'''
Judge a training run by its pass criteria (docs/evaluation.md).

    # Once per dataset, before judging any run: the noise floor from real crops
    python scripts/evaluate_run.py --noise-floor data/NMC/NMC.tif --shape 96 95 95

    # A run
    python scripts/evaluate_run.py <run-id> [--end-level <distance>] [--repeat-of <run-id>]

Noise floor: noise_floor.json + .md in docs/data/<name>/. A run:
records/<run-id>/evaluation/evaluation.md, evaluation.json and trend.png. Volumes are
generated on the CPU with run_gan.py and reused if already present.
'''
import argparse
import csv
import datetime
import glob
import itertools
import json
import math
import os
import subprocess
import sys

import numpy as np
import tifffile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for describe_data
import describe_data  # noqa: E402
from describe_data import REPO, show_path  # noqa: E402
from microgan import evaluation as ev, runs  # noqa: E402
from microgan.preprocessing import file_sha256  # noqa: E402

DEFAULT_RUNS_DIR = runs.DEFAULT_RUNS_DIR
D_SEEDS = (1, 2, 3)
REPEAT_COLUMNS = ['critic_real', 'critic_fake', 'wasserstein', 'gradient_penalty', 'grad_norm']
REPEAT_RTOL = 1e-6


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def fmt(x, digits=4):
    if x is None:
        return '—'
    if isinstance(x, float):
        return f'{x:.{digits}g}'
    return str(x)


# ---------------------------------------------------------------- noise floor

def noise_floor(tif, shape, out_dir=None):
    """Measure the whole volume and its 8 non-overlapping crops of `shape`; save and return the floor."""
    img = tifffile.imread(tif)
    values = [int(v) for v in np.unique(img)]
    whole_fractions = {v: float((img == v).mean()) for v in values}
    feature_values = ev.feature_phases(whole_fractions)
    print(f'{show_path(tif)}: {img.shape}, phases {values}, feature sizes for {feature_values}')
    whole = ev.measure(img, values, feature_values)
    pieces = ev.crops(img, shape)
    crop_measures = []
    for k, (o, c) in enumerate(pieces, 1):
        print(f'  crop {k}/8 at {o}')
        crop_measures.append(ev.measure(c, values, feature_values))
    pairs = [ev.voxel_agreement(a[1], b[1]) for a, b in itertools.combinations(pieces, 2)]
    floor = {
        'source': show_path(tif),
        'sha256': file_sha256(tif),
        'made': datetime.datetime.now().isoformat(timespec='seconds'),
        'data_shape': list(img.shape),
        'crop_shape': list(shape),
        'offsets': [list(o) for o, _ in pieces],
        'phase_values': values,
        'fractions': whole_fractions,
        'feature_values': feature_values,
        'whole': whole,
        'crops': crop_measures,
        'floor': ev.floor_summary(whole, crop_measures),
        'pair_agreement': {'values': pairs, 'min': min(pairs), 'max': max(pairs), 'mean': float(np.mean(pairs))},
        'chance_agreement': float(sum(f * f for f in whole_fractions.values())),
    }
    out_dir = out_dir or describe_data.default_out_dir(tif)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'noise_floor.json'), 'w') as f:
        json.dump(jsonable(floor), f, indent=2)
    with open(os.path.join(out_dir, 'noise_floor.md'), 'w') as f:
        f.write(floor_markdown(floor))
    print(f'Saved noise_floor.json and noise_floor.md to {show_path(out_dir)}')
    return floor


def floor_markdown(fl):
    lines = [f'# Noise floor: {fl["source"]}', '',
             f'8 non-overlapping crops of {"×".join(map(str, fl["crop_shape"]))} (the generated volume\'s size) '
             f'from the {"×".join(map(str, fl["data_shape"]))} volume, made {fl["made"]} '
             f'(sha256 {fl["sha256"][:12]}…). For each measure: the whole volume\'s value, and how far '
             f'single crops differ from it. A generated volume is "within the noise floor" when its '
             f'difference lies inside [min, max] (axis difference: at most max).', '',
             '| measure | whole | crops: kind | min | max | range |', '| --- | --- | --- | --- | --- | --- |']
    for name, f in fl['floor'].items():
        lines.append(f'| {name} | {fmt(fl["whole"].get(name))} | {f["kind"]} | {fmt(f["min"])} | '
                     f'{fmt(f["max"])} | {fmt(f["range"])} |')
    pa = fl['pair_agreement']
    lines += ['', f'Voxel agreement between crop pairs (28 pairs): {pa["min"]:.3f}–{pa["max"]:.3f}, '
                  f'mean {pa["mean"]:.3f}. By chance for these fractions: {fl["chance_agreement"]:.3f}.', '']
    return '\n'.join(lines)


# ---------------------------------------------------------------- a run

def read_log(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def find_generation(records, checkpoint, seed):
    """An existing generation folder with this checkpoint and seed made on the CPU, or None."""
    for info_file in sorted(glob.glob(os.path.join(records, 'generated', '*', 'generation.json'))):
        with open(info_file) as f:
            info = json.load(f)
        if info.get('checkpoint_name') == checkpoint and info.get('seed') == seed and info.get('device') == 'cpu':
            return os.path.dirname(info_file)
    return None


def generate(run_id, root, records, checkpoint, seed):
    """Generate (on CPU) or reuse a volume. Returns (volume, folder name, reused)."""
    folder = find_generation(records, checkpoint, seed)
    reused = folder is not None
    if not reused:
        env = {**os.environ, 'MICROGAN_DEVICE': 'cpu', 'MICROGAN_RUNS_DIR': root}
        cmd = [sys.executable, os.path.join(REPO, 'run_gan.py'), '0', '--run', run_id,
               '--checkpoint', checkpoint, '--seed', str(seed)]
        done = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
        if done.returncode != 0:
            sys.exit(f'Generating from {checkpoint} (seed {seed}) failed:\n{done.stdout}\n{done.stderr}')
        folder = find_generation(records, checkpoint, seed)
        if folder is None:
            sys.exit(f'Generated from {checkpoint} (seed {seed}) but found no generation.json for it')
    return tifffile.imread(os.path.join(folder, 'volume.tif')), os.path.basename(folder), reused


def copy_iteration(name):
    return int(name[len('Gen_iter'):-len('.pt')])


def section_a(rows, config, checkpoints):
    """The run itself."""
    tr, data, saving = config['training'], config['data'], config['saving']
    expected = tr['num_epochs'] * (data['num_patches'] // tr['batch_size'])
    numeric = [c for c in ('critic_real', 'critic_fake', 'wasserstein', 'gradient_penalty', 'grad_norm')]
    bad = [int(r['iteration']) for r in rows if not all(math.isfinite(float(r[c])) for c in numeric)]
    bad += [int(r['iteration']) for r in rows if r.get('gen_loss') not in (None, '')
            and not math.isfinite(float(r['gen_loss']))]
    k = saving.get('keep_checkpoint_every') or 0
    want = ['Gen.pt', 'Disc.pt'] + [f'Gen_iter{i:06d}.pt' for i in range(k, expected + 1, k)] if k else ['Gen.pt', 'Disc.pt']
    missing = [f for f in want if not os.path.isfile(os.path.join(checkpoints, f))]
    dirty = config['run'].get('git_dirty')
    items = {
        'iterations': (len(rows) == expected, f'{len(rows)} rows, expected {expected} '
                                              f'({tr["num_epochs"]} epochs × {data["num_patches"] // tr["batch_size"]} batches)'),
        'no NaN or inf': (not bad, f'first bad iteration {min(bad)}' if bad else 'none'),
        'checkpoint files': (not missing, f'missing {missing}' if missing else f'all {len(want)} present'),
        'git_dirty false': (dirty is False, f'git_dirty {dirty}, commit {str(config["run"].get("git_commit"))[:7]}'),
    }
    return {name: {'verdict': ev.PASS if ok else ev.FAIL, 'detail': d} for name, (ok, d) in items.items()}


def repeat_check(rows, other_rows, other_id):
    n = min(len(rows), len(other_rows))
    for i in range(n):
        for c in REPEAT_COLUMNS:
            a, b = float(rows[i][c]), float(other_rows[i][c])
            if abs(a - b) > REPEAT_RTOL * max(abs(a), abs(b), 1e-12):
                return {'other': other_id, 'compared': n, 'first_difference': int(rows[i]['iteration']),
                        'column': c, 'values': [a, b]}
    return {'other': other_id, 'compared': n, 'first_difference': None}


def evaluate(run_id, runs_setting=DEFAULT_RUNS_DIR, floor_file=None, end_level=None, repeat_of=None):
    root = runs.runs_dir(runs_setting)
    records, checkpoints = runs.find_run(run_id, root)
    with open(os.path.join(records, 'config.json')) as f:
        config = json.load(f)
    rows = read_log(os.path.join(records, 'log.csv'))
    lam = config['training']['Lambda']
    seed = config['run']['seed']

    real = config['data']['real_data'][0]
    real = real if os.path.isabs(real) else os.path.join(REPO, real)
    floor_file = floor_file or os.path.join(describe_data.default_out_dir(real), 'noise_floor.json')
    if not os.path.isfile(floor_file):
        sys.exit(f'No noise floor yet ({show_path(floor_file)}). Make it first with:\n'
                 f'  python scripts/evaluate_run.py --noise-floor {show_path(real)} --shape 96 95 95')
    with open(floor_file) as f:
        fl = json.load(f)
    if config['data'].get('source_sha256') and config['data']['source_sha256'] != fl['sha256']:
        sys.exit(f'The noise floor {show_path(floor_file)} was made from different data than this run '
                 f'trained on (sha256 differs). Remake it from the run\'s data.')
    values = fl['phase_values']
    if config['data'].get('phase_values') and config['data']['phase_values'] != values:
        sys.exit(f'Phase values differ: run {config["data"]["phase_values"]}, noise floor {values}')
    whole, floor = fl['whole'], fl['floor']
    feature_values = fl['feature_values']
    names = ev.scored_names(values, feature_values, len(values) == 3)

    print(f'Run {run_id}: sections A and B')
    result = {'run_id': run_id, 'evaluated': datetime.datetime.now().isoformat(timespec='seconds'),
              'commit': config['run'].get('git_commit'), 'noise_floor': show_path(floor_file),
              'A': section_a(rows, config, checkpoints),
              'B': ev.log_health(rows, lam, end_level=end_level)}

    # C: one volume per numbered copy, then Gen.pt
    copies = sorted((f for f in os.listdir(checkpoints) if f.startswith('Gen_iter') and f.endswith('.pt')),
                    key=copy_iteration)
    points = [(copy_iteration(c), c) for c in copies] + [(len(rows), 'Gen.pt')]
    c_points = []
    for it, ckpt in points:
        vol, folder, reused = generate(run_id, root, records, ckpt, seed)
        print(f'  C: {ckpt} → {folder}{" (reused)" if reused else ""}')
        if list(vol.shape) != fl['crop_shape']:
            sys.exit(f'Generated volume is {list(vol.shape)}, but the noise floor uses crops of '
                     f'{fl["crop_shape"]}. Remake the floor with --shape {" ".join(map(str, vol.shape))}.')
        m = ev.measure(vol, values, feature_values)
        errs = {n: ev.error(n, m.get(n), whole) for n in names}
        within = {n: ev.within_floor(n, errs[n], floor) for n in names}
        c_points.append({'iteration': it, 'checkpoint': ckpt, 'generation': folder, 'measures': m,
                         'errors': errs, 'within': within})
    final = c_points[-1]
    fractions_ok = all(final['within'][f'fraction {v}'] for v in values)
    scored = [n for n in names if not ev.is_fraction_dependent(n) or fractions_ok]
    final_within = {n: final['within'][n] for n in scored}
    trends = {n: ev.trend([p['errors'][n] for p in c_points], floor[n]['range'] if n in floor else 0.0)
              for n in scored}
    phases_present = all((final['measures'].get(f'fraction {v}') or 0) > 0 for v in values)
    result['C'] = {'points': c_points, 'scored': scored, 'fraction_dependent_scored': fractions_ok,
                   'final_within': final_within, 'trends': trends, 'phases_present': phases_present,
                   'outcome': ev.c_outcome(final_within, trends, phases_present)}

    # D: three seeds from Gen.pt
    vols = []
    for s in D_SEEDS:
        vol, folder, reused = generate(run_id, root, records, 'Gen.pt', s)
        print(f'  D: seed {s} → {folder}{" (reused)" if reused else ""}')
        vols.append(vol)
    agree = [ev.voxel_agreement(a, b) for a, b in itertools.combinations(vols, 2)]
    verdict, mean = ev.d_verdict(agree, fl['pair_agreement']['max'])
    result['D'] = {'seeds': list(D_SEEDS), 'agreements': agree, 'mean': mean, 'verdict': verdict,
                   'real_pairs': fl['pair_agreement'], 'chance': fl['chance_agreement']}

    if repeat_of:
        other_records, _ = runs.find_run(repeat_of, root)
        result['repeat'] = repeat_check(rows, read_log(os.path.join(other_records, 'log.csv')), repeat_of)

    a_fail = any(x['verdict'] == ev.FAIL for x in result['A'].values())
    b_fail = any(result['B'][k]['verdict'] == ev.FAIL for k in ('B2', 'B3', 'B4', 'B5'))
    if a_fail or b_fail:
        result['reading'] = 'Fails ' + ' and '.join(s for s, f in (('A', a_fail), ('B', b_fail)) if f) + \
                            ': stop and investigate.'
    else:
        result['reading'] = (f'A and B pass: the critic is sound. C: {result["C"]["outcome"]}. '
                             f'D: {result["D"]["verdict"]}.')

    out_dir = os.path.join(records, 'evaluation')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'evaluation.json'), 'w') as f:
        json.dump(jsonable(result), f, indent=2)
    with open(os.path.join(out_dir, 'evaluation.md'), 'w') as f:
        f.write(markdown(result, floor, names))
    plot_trend(result, floor, os.path.join(out_dir, 'trend.png'))
    print(f'Saved evaluation.md, evaluation.json and trend.png to {out_dir}')
    return result, out_dir


def markdown(r, floor, names):
    L = [f'# Evaluation of {r["run_id"]}', '',
         f'Evaluated {r["evaluated"]} against the pass criteria in docs/evaluation.md; noise floor '
         f'{r["noise_floor"]}; run commit {str(r["commit"])[:7]}.', '', f'**Reading:** {r["reading"]}', '',
         '## A. The run itself', '', '| item | verdict | detail |', '| --- | --- | --- |']
    L += [f'| {k} | {v["verdict"]} | {v["detail"]} |' for k, v in r['A'].items()]
    B = r['B']
    L += ['', '## B. Is the critic behaving as theory says?', '', '| item | verdict | detail |', '| --- | --- | --- |']
    titles = {'B2': 'ratio Ŵ / 2λg(g−1)', 'B3': 'spread of slopes', 'B4': 'no rise of the distance',
              'B5': 'no penalty spikes'}
    L += [f'| {k} {titles[k]} | {B[k]["verdict"]} | {B[k]["detail"]} |' for k in ('B2', 'B3', 'B4', 'B5')]
    L += ['', f'Progress (not scored): {B["progress"]}.', '',
          '| iterations | g | ratio | spread / g | distance Ŵ/g | largest GP / median |',
          '| --- | --- | --- | --- | --- | --- |']
    for w in B['windows']:
        L.append(f'| {w["start"]}–{w["end"]} | {fmt(w["g"], 3)} | {fmt(w["ratio"], 3)} | '
                 f'{"—" if w["spread"] is None else f"{w["spread"]:.1%}"} | {fmt(w["distance"], 3)} | {fmt(w["spike"], 2)} |')
    C = r['C']
    L += ['', '## C. Output across the numbered copies', '',
          f'**Outcome: {C["outcome"]}.** All phases present at the end: {C["phases_present"]}. '
          f'TPB and interface scored (every fraction within the floor at the end): {C["fraction_dependent_scored"]}.', '',
          '| measure | ' + ' | '.join(p['checkpoint'].replace('.pt', '') for p in C['points']) +
          ' | floor [min, max] | within at end | trend |',
          '| --- ' * (len(C['points']) + 4) + '|']
    for n in names:
        cells = [f'{fmt(p["errors"][n], 3)}{"" if p["within"][n] else " ✗"}' for p in C['points']]
        f = floor.get(n)
        rng = f'[{fmt(f["min"], 3)}, {fmt(f["max"], 3)}]' if f else '—'
        scored = n in C['scored']
        L.append(f'| {n} | ' + ' | '.join(cells) + f' | {rng} | '
                 f'{C["final_within"][n] if scored else "not scored"} | {C["trends"].get(n) if scored else "—"} |')
    L += ['', 'Errors: generated minus whole data (axis difference: the value itself); ✗ outside the floor.', '',
          'Generations: ' + ', '.join(f'{p["checkpoint"]} → {p["generation"]}' for p in C['points']), '']
    D = r['D']
    L += ['## D. Variety', '',
          f'**{D["verdict"]}.** Voxel agreement between seeds {D["seeds"]}: '
          + ', '.join(f'{a:.3f}' for a in D['agreements']) + f' (mean {D["mean"]:.3f}). Real crop pairs: '
          f'{D["real_pairs"]["min"]:.3f}–{D["real_pairs"]["max"]:.3f}; chance {D["chance"]:.3f}; '
          f'collapse at {ev.COLLAPSE}.', '']
    if 'repeat' in r:
        rp = r['repeat']
        if rp['first_difference'] is None:
            L += ['## Reproducibility (not a criterion)', '',
                  f'The first {rp["compared"]} log.csv rows equal those of {rp["other"]} (relative {REPEAT_RTOL}).', '']
        else:
            L += ['## Reproducibility (not a criterion)', '',
                  f'Rows differ from {rp["other"]} first at iteration {rp["first_difference"]} '
                  f'({rp["column"]}: {rp["values"][0]:.6g} vs {rp["values"][1]:.6g}); {rp["compared"]} rows compared.', '']
    return '\n'.join(L)


def plot_trend(r, floor, out_file):
    C = r['C']
    names = [n for n in C['scored']]
    cols = 3
    rows_n = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(11, 2.6 * rows_n), dpi=130, squeeze=False)
    its = [p['iteration'] for p in C['points']]
    for ax, n in zip(axes.flat, names):
        errs = [p['errors'][n] for p in C['points']]
        ax.plot([i for i, e in zip(its, errs) if e is not None], [e for e in errs if e is not None], 'o-', color='#257de0')
        f = floor.get(n)
        if f:
            lo = 0 if f['kind'] == 'value' else f['min']
            ax.axhspan(lo, f['max'], color='#bbbbbb', alpha=0.4, lw=0)
        ax.axhline(0, color='#555555', lw=0.6)
        ax.set_title(f'{n} ({C["trends"].get(n)})', fontsize=9, loc='left')
        ax.tick_params(labelsize=7)
        ax.set_xlabel('iteration', fontsize=7)
    for ax in list(axes.flat)[len(names):]:
        ax.axis('off')
    fig.text(0.01, 0.005, f'Run {r["run_id"]}. Error of one generated volume per copy (generated minus data); '
                          f'grey: noise floor from real crops.', fontsize=6.5, color='#555555')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_file)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description='Judge a training run by its pass criteria, or make a noise floor.',
                                epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', nargs='?', help='run ID to evaluate')
    p.add_argument('--noise-floor', metavar='TIF', help='make the noise floor from this real data file')
    p.add_argument('--shape', type=int, nargs=3, metavar=('Z', 'Y', 'X'),
                   help='with --noise-floor: crop shape (the generated volume\'s, e.g. 96 95 95)')
    p.add_argument('--out', help='with --noise-floor: output folder (default docs/data/<name>/)')
    p.add_argument('--floor', help='noise_floor.json to use (default: the run\'s data\'s, in docs/data/<name>/)')
    p.add_argument('--end-level', type=float, help='distance to compare the last 1,000 iterations with (reported only)')
    p.add_argument('--repeat-of', help='run ID whose log.csv this run should repeat (reported only)')
    p.add_argument('--runs-dir', default=DEFAULT_RUNS_DIR,
                   help='runs folder (default as in run_gan.py; MICROGAN_RUNS_DIR overrides)')
    a = p.parse_args()
    if a.noise_floor:
        if a.run:
            p.error('give either --noise-floor or a run ID, not both')
        if not a.shape:
            p.error('--noise-floor needs --shape Z Y X')
        noise_floor(a.noise_floor, tuple(a.shape), a.out)
    elif a.run:
        _, out_dir = evaluate(a.run, a.runs_dir, a.floor, a.end_level, a.repeat_of)
        with open(os.path.join(out_dir, 'evaluation.md')) as f:
            print(f.read())
    else:
        p.error('give a run ID, or --noise-floor <tif> --shape Z Y X')


if __name__ == '__main__':
    main()
