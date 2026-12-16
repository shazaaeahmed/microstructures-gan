'''
Check: a seeded training run reproduces the reference weights.

    python tests/check_training.py [--arch NAME | --arch all] [--keep]
    python tests/check_training.py --update-reference --arch NAME --reason "why"
    python tests/check_training.py --update-reference --repin --arch NAME --reason "why"

First 40 NMC patches, CPU with 5 threads, settings pinned in tests/reference.json:
  0. every commit recorded in the reference (current and history) is in HEAD's history
  1. seed 42, full run (20 epochs x 5 batches): generator and critic fingerprints
     equal the reference
  2. log.csv of that run: one row per iteration, wasserstein = real - fake
  3. seed 42 vs seed 43 (1 epoch each): the weights differ, so the seed is used
~3 min per architecture on CPU.

A FAIL means training changed. If that was intended, update the reference (tests/README.md).
'''
import harness

p = harness.parser(__doc__.strip().splitlines()[0])
p.add_argument('--arch', default='baseline',
               help='named reference in tests/reference.json, or "all" (default: baseline)')
p.add_argument('--update-reference', action='store_true',
               help='run twice and, if both agree, save the weights as the new reference')
p.add_argument('--reason', help='why the reference changes (needed with --update-reference)')
p.add_argument('--repin', action='store_true',
               help='with --update-reference: replace the pinned settings of an existing architecture '
                    'with run_gan.py\'s current ones (for an architecture change that makes the old '
                    'settings unrunnable); the old settings are kept in its history')
args = p.parse_args()
if args.update_reference and (not args.reason or args.arch == 'all'):
    p.error('--update-reference needs one --arch NAME and a --reason')
if args.repin and not args.update_reference:
    p.error('--repin only works together with --update-reference')

# run_gan.py settings a reference pins (everything that can change the weights, plus a few that shouldn't)
SETTING_NAMES = ['dataset', 'data_path', 'img_channels', 'image_type', 'img_size', 'patch_stride',
                 'z_channels', 'lz', 'dk', 'ds', 'df', 'dp', 'gk', 'gs', 'gf', 'gp',
                 'num_epochs', 'batch_size', 'lrg', 'lrd', 'beta1', 'beta2', 'Lambda',
                 'critic_iters', 'deterministic', 'num_workers', 'checkpoint_every', 'graphs_every']

with harness.Checker('Training reproduces the reference weights', device='cpu', keep=args.keep) as c:
    import csv
    import datetime
    import os
    import sys
    import run_gan

    reference = harness.load_reference()
    check = reference['training_check']
    n_patches = check['num_patches']
    harness.use_first_patches(n_patches)

    def train(settings, seed, num_epochs, label):
        weights, records, _ = harness.train(settings, seed, num_epochs, label)
        return weights, records

    def check_log(records, expected_rows):
        with open(os.path.join(records, 'log.csv')) as f:
            rows = list(csv.DictReader(f))
        iterations_ok = [int(r['iteration']) for r in rows] == list(range(1, expected_rows + 1))
        wass_ok = all(float(r['wasserstein']) == float(r['critic_real']) - float(r['critic_fake'])
                      for r in rows)
        c.result('log.csv: one row per iteration', iterations_ok, f'{len(rows)} rows, expected {expected_rows}')
        c.result('log.csv: wasserstein = real - fake in every row', wass_ok)

    if args.update_reference:
        # Only from committed code, so the reference always belongs to a commit
        changed = [line for line in harness.git('status', '--porcelain').splitlines()
                   if not line.endswith('tests/reference.json')]
        if not c.result('no uncommitted changes (besides tests/reference.json)', not changed,
                        '; '.join(changed[:5])):
            sys.exit(1)
        old = check['architectures'].get(args.arch)
        # An existing architecture keeps its pinned settings unless --repin; a new one takes run_gan.py's
        if old and not args.repin:
            settings = old['settings']
        else:
            settings = {n: getattr(run_gan, n) for n in SETTING_NAMES}
            if old:
                print(f'Re-pinning {args.arch!r}: settings now taken from run_gan.py.')
                for n in sorted(set(old['settings']) | set(settings)):
                    if old['settings'].get(n) != settings.get(n):
                        print(f'  {n}: {old["settings"].get(n)!r} -> {settings.get(n)!r}')
        fps = []
        for attempt in ('a', 'b'):
            (gen, disc), _ = train(settings, check['seed'], settings['num_epochs'], f'update_{attempt}')
            fps.append((harness.fingerprint(gen), harness.fingerprint(disc)))
        if c.result('two runs with the same seed agree', fps[0] == fps[1], f'{fps[0]} vs {fps[1]}'):
            commit = harness.git('rev-parse', '--short', 'HEAD')
            history = (old or {}).get('history', [])
            if old:
                entry = {'gen': old['gen'], 'disc': old['disc'], 'commit': old['commit'],
                         'date': old['date'], 'replaced_because': args.reason}
                if args.repin:
                    entry['settings'] = old['settings']  # so the old architecture isn't lost
                history.append(entry)
            check['architectures'][args.arch] = {
                'gen': fps[0][0], 'disc': fps[0][1], 'commit': commit,
                'date': datetime.date.today().isoformat(), 'reason': args.reason,
                'environment': c.environment(), 'settings': settings, 'history': history}
            harness.save_reference(reference)
            print(f'Saved new reference for {args.arch!r}: Gen {fps[0][0]}, Disc {fps[0][1]}.')
            print(f'Commit tests/reference.json on its own, right after {commit}. '
                  f'Don\'t amend {commit} or rebase it: the recorded commit must stay in history.')
        sys.exit(0)

    names = list(check['architectures']) if args.arch == 'all' else [args.arch]
    for name in names:
        if name not in check['architectures']:
            c.result(f'reference {name!r} exists', False, f'known: {list(check["architectures"])}')
            continue
        ref = check['architectures'][name]
        print(f'\n--- Architecture {name!r} (reference from commit {ref["commit"]}, {ref["date"]})')
        # Recorded commits must stay in HEAD's history, so the code behind each fingerprint can be checked out
        commits = [ref['commit']] + [h['commit'] for h in ref.get('history', [])]
        lost = [x for x in commits if not harness.in_history(x)]
        if len(lost) == len(commits):
            # None present: this is a copy of the code without the history the reference was made in
            c.skip(f'{name}: recorded commits {commits} are in the history of HEAD',
                   'none of them is in this repository; the reference was made in the development repository')
        else:
            c.result(f'{name}: recorded commits {commits} are in the history of HEAD', not lost,
                     f'not in history: {lost}' if lost else '')
        env = c.environment()
        for key, value in ref['environment'].items():
            if env.get(key) != value:
                print(f'WARNING: {key} is {env.get(key)!r}, reference was made with {value!r}. '
                      'A mismatch below may come from this, not from the code.')

        settings = ref['settings']
        (gen, disc), records = train(settings, check['seed'], settings['num_epochs'], f'{name}_full')
        gen_fp, disc_fp = harness.fingerprint(gen), harness.fingerprint(disc)
        c.result(f'{name}: generator weights equal the reference', gen_fp == ref['gen'],
                 f'{gen_fp}, reference {ref["gen"]}')
        c.result(f'{name}: critic weights equal the reference', disc_fp == ref['disc'],
                 f'{disc_fp}, reference {ref["disc"]}')
        batches = -(-n_patches // settings['batch_size'])  # batches per epoch, rounded up
        check_log(records, settings['num_epochs'] * batches)

        (gen_a, disc_a), _ = train(settings, check['seed'], 1, f'{name}_seed_a')
        (gen_b, disc_b), _ = train(settings, check['seed'] + 1, 1, f'{name}_seed_b')
        differ = (harness.fingerprint(gen_a) != harness.fingerprint(gen_b)
                  and harness.fingerprint(disc_a) != harness.fingerprint(disc_b))
        c.result(f'{name}: seed {check["seed"]} and {check["seed"] + 1} give different weights (1 epoch)',
                 differ)
