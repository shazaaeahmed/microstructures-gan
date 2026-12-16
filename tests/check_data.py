'''
Check: the training data files are the ones the project has described and checked.

    python tests/check_data.py

For each dataset in tests/reference.json ('data'): the TIFF's sha256, shape and phase values.
~2 s.
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Training data unchanged', device='cpu', keep=args.keep) as c:
    import numpy as np
    import tifffile
    from microgan import preprocessing

    for name, expected in harness.load_reference()['data'].items():
        path = expected['file']
        if harness.missing_optional_data(path):
            c.skip(f'{name}: data file', f'{path} not found (optional dataset)')
            continue
        sha = preprocessing.file_sha256(path)
        c.result(f'{name}: sha256 unchanged', sha == expected['sha256'],
                 f'{sha[:16]}…, reference {expected["sha256"][:16]}…')
        vol = tifffile.imread(path)
        values = [int(v) for v in np.unique(vol)]
        c.result(f'{name}: shape and phase values', list(vol.shape) == expected['shape']
                 and values == expected['phase_values'], f'{list(vol.shape)}, {values}')
