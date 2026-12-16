'''
Check scripts/plot_log.py on made-up log.csv files with known values:

    python tests/check_plot_log.py

Table values and ranges, rolling median (spike, step, no lag), gen_loss at its own
iterations, two runs cut to the shortest, output files, log.csv unchanged, clear error,
legend labels (given or from config.json), one PNG per panel, run IDs in every footnote.
'''
import csv
import hashlib
import json
import os
import subprocess
import sys

import harness

FIELDS = ['iteration', 'epoch', 'batch', 'critic_real', 'critic_fake', 'wasserstein',
          'gradient_penalty', 'grad_norm', 'elapsed_s', 'gen_loss']


def make_log(root, run_id, n):
    """critic_real = i, critic_fake = -i, wasserstein = 2i, penalty 10, norm 1, gen_loss = i every 5th."""
    folder = os.path.join(root, 'records', run_id)
    os.makedirs(folder)
    path = os.path.join(folder, 'log.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for i in range(1, n + 1):
            w.writerow([i, 1, i, i, -i, 2 * i, 10, 1, 0.1 * i, i if i % 5 == 0 else ''])
    return path


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()
with harness.Checker('plot_log.py on made-up logs', keep=args.keep) as chk:
    sys.path.insert(0, os.path.join(harness.REPO, 'scripts'))
    import numpy as np
    import plot_log

    root = chk.scratch
    p300 = make_log(root, 'run300', 300)
    p120 = make_log(root, 'run120', 120)
    make_log(root, 'run2745', 2745)

    # a. table values and ranges
    log = plot_log.cut(plot_log.read_log(p300), 300)
    md = plot_log.table([log], ['run300'], 300)
    row = next(line for line in md.splitlines() if line.startswith('| 1–10 '))
    chk.result('a. range 1-10: median [min, max] by hand',
               '| 5.5 [1, 10] | -5.5 [-10, -1] | 11 [2, 20] | 10 [10, 10] | 1 [1, 1] | 7.5 [5, 10] |' in row, row)
    row = next(line for line in md.splitlines() if line.startswith('| 101–300 '))
    chk.result('a. range 101-300: median [min, max] by hand', '| 200 [101, 300] |' in row, row)
    got = plot_log.ranges(2745)
    chk.result('a. 2,745 iterations give the six ranges',
               got == [(1, 10), (11, 100), (101, 500), (501, 1250), (1251, 2000), (2001, 2745)], got)
    chk.result('a. 300 iterations give three ranges', plot_log.ranges(300) == [(1, 10), (11, 100), (101, 300)],
               plot_log.ranges(300))

    # b. rolling median
    it = np.arange(1, 201)
    spike = np.zeros(200)
    spike[100] = 1e6
    chk.result('b. a single spike leaves the rolling median at 0', plot_log.rolling_median(it, spike).max() == 0)
    step = (it >= 100).astype(float)
    rm = plot_log.rolling_median(it, step)
    cross = it[np.argmax(rm >= 0.5)]
    chk.result('b. a step at iteration 100: median crosses 0.5 there (centred, no lag)', 99 <= cross <= 100,
               f'crosses at {cross}')

    # c. gen_loss at its own iterations
    g_it, g_v = log['gen_loss']
    chk.result('c. gen_loss only from its rows, at their iterations',
               list(g_it[:4]) == [5, 10, 15, 20] and len(g_it) == 60 and list(g_v[:2]) == [5, 10],
               f'{[int(i) for i in g_it[:4]]}..., {len(g_it)} values')

    # d, e. two runs: cut to the shortest, outputs, log.csv unchanged
    before = sha(p300), sha(p120)
    env = dict(os.environ, MICROGAN_RUNS_DIR=root)
    script = os.path.join(harness.REPO, 'scripts', 'plot_log.py')
    out = subprocess.run([sys.executable, script, 'run300', 'run120'], env=env, capture_output=True, text=True)
    table_ranges = [line.split('|')[1].strip() for line in out.stdout.splitlines() if line.startswith('| ')][2:]
    chk.result('d. two runs (300, 120): table stops at 120', table_ranges and table_ranges[-1] == '101–120',
               f'last range {table_ranges[-1] if table_ranges else None}')
    logs = [plot_log.cut(plot_log.read_log(p), 120) for p in (p300, p120)]
    fig = plot_log.plot(logs, ['run300', 'run120'], 120, ['run300', 'run120'])
    chk.result('d. two runs: x axis ends at 120', fig.axes[0].get_xlim()[1] == 120, f'x axis ends at {fig.axes[0].get_xlim()[1]:g}')
    folder = os.path.join(root, 'records', 'run120')
    png = os.path.join(folder, 'log_vs_run300.png')
    chk.result('e. outputs in the last run\'s folder',
               out.returncode == 0 and os.path.getsize(png) > 0 and os.path.isfile(png[:-4] + '.md'),
               sorted(os.listdir(folder)))
    chk.result('e. log.csv files unchanged', (sha(p300), sha(p120)) == before)
    out1 = subprocess.run([sys.executable, script, 'run300'], env=env, capture_output=True, text=True)
    chk.result('e. one run: log_plot.png and log_table.md in its folder',
               sorted(os.listdir(os.path.dirname(p300))) == ['log.csv', 'log_plot.png', 'log_table.md'],
               sorted(os.listdir(os.path.dirname(p300))))

    # f. unknown run
    bad = subprocess.run([sys.executable, script, 'no-such-run'], env=env, capture_output=True, text=True)
    chk.result('f. unknown run ID: clear error', bad.returncode != 0 and "No log.csv for run 'no-such-run'" in bad.stderr,
               bad.stderr.strip()[:80])

    # g. labels given with --labels
    out = subprocess.run([sys.executable, script, 'run300', 'run120', '--labels', 'before,after'],
                         env=env, capture_output=True, text=True)
    chk.result('g. --labels: the table uses the names and maps them to run IDs',
               '- before: run300' in out.stdout and '| 1–10 | after |' in out.stdout, out.stderr.strip()[-80:])
    wrong = subprocess.run([sys.executable, script, 'run300', 'run120', '--labels', 'one'],
                           env=env, capture_output=True, text=True)
    chk.result('g. --labels with the wrong count: clear error', '--labels has 1 names for 2 runs' in wrong.stderr,
               wrong.stderr.strip()[-60:])

    # h. labels from config.json: device and size, plus the setting that differs
    def config(lrd, seed=42):
        return {'run': {'device': 'cpu', 'seed': seed, 'git_commit': 'abcdef0123'},
                'data': {'patch_size': 32, 'patch_stride': 16},
                'training': {'batch_size': 8, 'lrg': 0.0002, 'lrd': lrd, 'beta1': 0.5, 'beta2': 0.999,
                             'Lambda': 10, 'critic_iters': 5, 'z_channels': 32}}
    got = plot_log.auto_labels([config(0.0002), config(0.0001)], ['a', 'b'])
    chk.result('h. labels name device, size and the differing setting',
               got == ['CPU 32³, lrd 0.0002', 'CPU 32³, lrd 0.0001'], got)
    got = plot_log.auto_labels([config(0.0002), config(0.0002)], ['a', 'b'])
    chk.result('h. identical settings: labels fall back to run IDs', got == ['a', 'b'], got)

    # i, j. one PNG per panel; run IDs in every footnote
    out = subprocess.run([sys.executable, script, 'run300', 'run120', '--separate'],
                         env=env, capture_output=True, text=True)
    sep = os.path.join(folder, 'log_vs_run300')
    want = ['critic_scores.png', 'gen_loss.png', 'grad_norm.png', 'gradient_penalty.png', 'wasserstein.png']
    chk.result('i. --separate: five PNGs in a folder named like the figure',
               os.path.isdir(sep) and sorted(os.listdir(sep)) == want, sorted(os.listdir(sep)) if os.path.isdir(sep) else out.stderr[-80:])
    texts = ' '.join(t.get_text() for t in fig.texts)
    note = plot_log.footnote(['run300', 'run120'], ['before', 'after'], 120, True)
    chk.result('j. footnote names every full run ID (combined figure, and with labels)',
               'run300' in texts and 'run120' in texts and 'before = run300' in note and 'after = run120' in note, note[:70])
