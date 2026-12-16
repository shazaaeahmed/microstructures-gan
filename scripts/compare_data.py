'''
Compare two volume descriptions (summary.json from describe_data.py).

    python scripts/compare_data.py --run <run-id> [--generation <id>]   # newest generation vs training data
    python scripts/compare_data.py docs/data/NMC/summary.json other/summary.json --out somewhere/

Writes comparison.md (table with % differences) and comparison.png (curves overlaid);
with --run, into that generation's folder.
'''
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for describe_data
import describe_data  # noqa: E402
from describe_data import REPO, AXES, show_path  # noqa: E402,F401
from microgan import runs  # noqa: E402

DEFAULT_RUNS_DIR = runs.DEFAULT_RUNS_DIR


def metric_rows(s):
    """Single-number metrics of one summary as (name, value) pairs, in a fixed order."""
    rows = [(f"phase {p['value']} fraction", p['fraction']) for p in s['phases']]
    rows += [(f'interface {k} per voxel', v) for k, v in s['interface_per_voxel'].items()]
    if s['tpb_per_voxel'] is not None:
        rows.append(('TPB per voxel', s['tpb_per_voxel']))
    rows += [(f'neighbour-equal along {k}', v) for k, v in s['neighbour_equal_fraction'].items()]
    f = s.get('fibres')
    if f:
        mean = lambda d: None if d is None else d['mean']  # noqa: E731
        rows += [
            ('fibre Vf per cross-section (mean)', mean(f['vf_per_cross_section'])),
            ('fibre radius (mean, voxels)', mean(f['radius_from_area'])),
            ('fibre height/width (mean)', mean(f['height_to_width'])),
            ('nearest centre spacing (mean, voxels)', mean(f['nearest_centre_spacing'])),
            ('fibres per 1000 px2', f['fibres_per_1000px2']),
            ('fibre regions per cross-section (mean)', mean(f['regions_per_cross_section'])),
            ('continuity C(16)', f['continuity']['C16']),
            ('continuity C(32)', f['continuity']['C32']),
            ('continuity C(64)', f['continuity']['C64']),
        ]
    return rows


def fmt(x):
    return '—' if x is None else f'{x:.4g}'


def compare(ref, other, out_dir, ref_label='reference', other_label='other'):
    """Write comparison.md and comparison.png to out_dir. Returns the table rows
    as (name, reference value, other value, % difference or None)."""
    os.makedirs(out_dir, exist_ok=True)
    ref_rows, other_rows = dict(metric_rows(ref)), dict(metric_rows(other))
    table = []
    for name, rv in ref_rows.items():
        ov = other_rows.get(name)
        diff = None if rv in (None, 0) or ov is None else 100 * (ov - rv) / abs(rv)
        table.append((name, rv, ov, diff))

    with open(os.path.join(out_dir, 'comparison.md'), 'w') as f:
        f.write('# Comparison\n\n')
        f.write(f"- {ref_label}: `{ref['file']}`, shape (z, y, x) {ref['shape_zyx']}, sha256 {ref['sha256'][:12]}…\n")
        f.write(f"- {other_label}: `{other['file']}`, shape (z, y, x) {other['shape_zyx']}, "
                f"sha256 {other['sha256'][:12]}…\n")
        f.write('- Lengths in voxels. Difference = (other − reference) / reference.\n\n')
        f.write(f'| metric | {ref_label} | {other_label} | difference |\n|---|---|---|---|\n')
        for name, rv, ov, diff in table:
            f.write(f"| {name} | {fmt(rv)} | {fmt(ov)} | {'—' if diff is None else f'{diff:+.1f}%'} |\n")
        f.write('\nCurves: comparison.png (solid = reference, dashed = other).\n')

    fibres = 'fibres' in ref and 'fibres' in other
    fig, axs = plt.subplots(3 if fibres else 2, 3, figsize=(13, 10 if fibres else 7))
    colours = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for row, key, label in ((0, 'two_point', 'S2(r)'), (1, 'lineal_path', 'L(r)')):
        for ax in range(3):
            for i, v in enumerate(ref['curves'][key]):
                c = colours[i % len(colours)]
                axs[row, ax].plot(ref['curves'][key][v][AXES[ax]], color=c, label=f'phase {v} ({ref_label})')
                if v in other['curves'][key]:
                    axs[row, ax].plot(other['curves'][key][v][AXES[ax]], color=c, ls='--',
                                      label=f'phase {v} ({other_label})')
            axs[row, ax].set_title(f'{label} along {AXES[ax]}')
            axs[row, ax].set_xlabel('r (voxels)')
    axs[0, 0].legend(fontsize=7)
    if fibres:
        axs[2, 0].plot(ref['fibres']['continuity']['C'], label=ref_label)
        axs[2, 0].plot(other['fibres']['continuity']['C'], ls='--', label=other_label)
        axs[2, 0].set_title(f"Fibre continuity C(r) along {ref['fibres']['fibre_axis']}")
        axs[2, 0].set_xlabel('r (voxels)')
        axs[2, 0].set_ylim(-0.05, 1.05)
        axs[2, 0].legend()
        axs[2, 1].axis('off')
        axs[2, 2].axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'comparison.png'), dpi=110)
    plt.close(fig)
    return table


def from_run(run_id, generation=None, runs_setting=DEFAULT_RUNS_DIR):
    """Describe a run's generated volume (the newest, or the one named) and compare it
    with the run's training data. Returns the folder the comparison was written to."""
    root = runs.runs_dir(runs_setting)
    records, _ = runs.find_run(run_id, root)
    gen_root = os.path.join(records, 'generated')
    gens = sorted(os.listdir(gen_root)) if os.path.isdir(gen_root) else []
    if not gens:
        sys.exit(f'Run {run_id} has no generated volumes yet. Make one with: '
                 f'python run_gan.py 0 --run {run_id}')
    gen = generation or gens[-1]  # names start with a timestamp: last is newest
    volume = os.path.join(gen_root, gen, 'volume.tif')
    if not os.path.isfile(volume):
        sys.exit(f'No volume.tif in {os.path.join(gen_root, gen)}. Generations of this run: {gens}')

    with open(os.path.join(records, 'config.json')) as f:
        data = json.load(f)['data']
    real = data['real_data'][0]
    real = real if os.path.isabs(real) else os.path.join(REPO, real)
    ref_file = os.path.join(describe_data.default_out_dir(real), 'summary.json')
    if not os.path.isfile(ref_file):
        sys.exit(f'No description of the training data yet ({show_path(ref_file)}). Make it first with:\n'
                 f'  python scripts/describe_data.py {show_path(real)}   (add --fibres for fibre data)')
    with open(ref_file) as f:
        ref = json.load(f)
    if data.get('source_sha256') and data['source_sha256'] != ref['sha256']:
        print('WARNING: the training data has changed since this run (sha256 differs from config.json); '
              'the comparison uses the current file.')

    print(f'Run {run_id}, generation {gen}')
    other, _ = describe_data.describe_file(volume, os.path.join(gen_root, gen, 'description'), like=ref)
    out_dir = os.path.join(gen_root, gen)
    compare(ref, other, out_dir, 'training data', 'generated')
    return out_dir


def main():
    parser = argparse.ArgumentParser(
        description='Compare two volume descriptions, or a run\'s generated volume with its training data.',
        epilog='Examples:\n'
               '  python scripts/compare_data.py --run 20261211-101500_IdealFibres\n'
               '  python scripts/compare_data.py docs/data/NMC/summary.json other/summary.json --out somewhere/',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('reference', nargs='?', help='summary.json of the reference (usually real data)')
    parser.add_argument('other', nargs='?', help='summary.json to compare with it')
    parser.add_argument('--out', help='output folder (two-file mode; default: next to the other summary)')
    parser.add_argument('--run', help='run ID: compare its generated volume with its training data')
    parser.add_argument('--generation', help='with --run: which generation (default: the newest)')
    parser.add_argument('--runs-dir', default=DEFAULT_RUNS_DIR,
                        help='runs folder (default as in run_gan.py; MICROGAN_RUNS_DIR overrides)')
    args = parser.parse_args()

    if args.run:
        out_dir = from_run(args.run, args.generation, args.runs_dir)
    elif args.reference and args.other:
        with open(args.reference) as f:
            ref = json.load(f)
        with open(args.other) as f:
            other = json.load(f)
        out_dir = args.out or os.path.dirname(os.path.abspath(args.other))
        compare(ref, other, out_dir)
    else:
        parser.error('give two summary.json files, or --run <run-id>')
    with open(os.path.join(out_dir, 'comparison.md')) as f:
        print(f.read())
    print(f'Saved comparison.md and comparison.png to {out_dir}')


if __name__ == '__main__':
    main()
