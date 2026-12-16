'''
Check: mistakes stop with a clear error instead of running on.

    python tests/check_errors.py [--keep]

  1. generating without --run stops with a usage error
  2. generating from an unknown run ID stops, naming the runs that exist
  3. training the fibre data with img_channels 3 stops before training (it has 2 phases)
  4. two runs started with the same name in the same second don't overwrite each other
  5. generating with --checkpoint naming a file the run doesn't have stops, naming it
  6. --checkpoint when training (1) stops with a usage error
~10 s on CPU.
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Clear errors for common mistakes', device='cpu', keep=args.keep) as c:
    import contextlib
    import io
    import os
    import run_gan
    from microgan import runs

    def error_from(argv, settings=None, **overrides):
        """Run run_gan.main() and return the exception it raised (None if it didn't)."""
        stderr = io.StringIO()
        try:
            with contextlib.redirect_stderr(stderr):
                harness.run_gan_main(argv, settings, **overrides)
        except BaseException as e:  # argparse errors are SystemExit
            return e, stderr.getvalue()
        return None, stderr.getvalue()

    err, text = error_from([0])
    c.result('generate without --run: usage error', isinstance(err, SystemExit) and '--run' in text,
             text.strip().splitlines()[-1] if text.strip() else 'no message')

    err, _ = error_from([0, '--run', 'no-such-run'])
    c.result('unknown run ID: FileNotFoundError naming it', isinstance(err, FileNotFoundError)
             and 'no-such-run' in str(err), f'{type(err).__name__}: {str(err)[:100]}')

    baseline = harness.load_reference()['training_check']['architectures']['baseline']['settings']
    root = os.environ['MICROGAN_RUNS_DIR']
    fibres = run_gan.Datasets['IdealFibres']['data_path']
    if harness.missing_optional_data(fibres):
        c.skip('fibres with img_channels 3: ValueError before training', f'{fibres} not found (optional dataset)')
    else:
        err, _ = error_from([1], baseline, dataset='IdealFibres', run_name='check_channels',
                            data_path=[fibres], img_channels=3)
        run_ids = [r for r in os.listdir(os.path.join(root, 'records')) if r.endswith('_check_channels')]
        started = run_ids and os.path.exists(os.path.join(root, 'records', run_ids[0], 'log.csv'))
        c.result('fibres with img_channels 3: ValueError before training',
                 isinstance(err, ValueError) and 'img_channels is 3' in str(err) and not started,
                 f'{type(err).__name__}: {str(err)[:90]}')

    # Same name twice: the second either gets a new second in its ID or stops, never overwrites
    with contextlib.redirect_stdout(io.StringIO()):
        first = runs.new_run('check_clash', root)[0]
        try:
            second = runs.new_run('check_clash', root)[0]
            ok, detail = second != first, f'different IDs {first}, {second}'
        except FileExistsError as e:
            ok, detail = True, f'FileExistsError: {str(e)[:70]}'
    c.result('same run name twice: no overwrite', ok, detail)

    # Unknown generator file: stops before building the networks (an empty run is enough)
    with contextlib.redirect_stdout(io.StringIO()):
        empty = runs.new_run('check_checkpoint', root)[0]
    err, _ = error_from([0, '--run', empty, '--checkpoint', 'Gen_iter999999.pt'])
    c.result('unknown --checkpoint: FileNotFoundError naming it', isinstance(err, FileNotFoundError)
             and 'Gen_iter999999.pt' in str(err), f'{type(err).__name__}: {str(err)[:60]}')

    err, text = error_from([1, '--checkpoint', 'Gen.pt'])
    c.result('--checkpoint when training: usage error',
             isinstance(err, SystemExit) and '--checkpoint' in text,
             text.strip().splitlines()[-1] if text.strip() else 'no message')
