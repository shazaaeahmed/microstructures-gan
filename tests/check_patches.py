'''
Check: patch extraction is repeatable.

    python tests/check_patches.py [--keep]

For each dataset: extract_patches twice gives the same shape, dtype and values, and the
patch count in tests/reference.json. ~20 s on CPU.
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Patch extraction', device='cpu', keep=args.keep) as c:
    import os
    import h5py
    import numpy as np
    import run_gan
    from microgan import preprocessing

    settings = harness.load_reference()['patches']
    for name, expected in settings.items():
        data = [run_gan.Datasets[name]['data_path']]
        if harness.missing_optional_data(data[0]):
            c.skip(f'{name}: patch extraction', f'{data[0]} not found (optional dataset)')
            continue
        l, stride = expected['patch_size'], expected['stride']
        files = []
        for attempt in ('a', 'b'):
            path = os.path.join(c.scratch, f'{name}_{attempt}.h5')
            preprocessing.extract_patches(data, stride, path, l)
            files.append(path)

        with h5py.File(files[0], 'r') as fa, h5py.File(files[1], 'r') as fb:
            a, b = fa['patches'], fb['patches']
            same_layout = a.shape == b.shape and a.dtype == b.dtype
            # Compare in pieces so the whole patch set never has to fit in memory twice
            same_values = same_layout and all(
                np.array_equal(a[i:i + 256], b[i:i + 256]) for i in range(0, a.shape[0], 256))
            c.result(f'{name}: patches identical twice', same_values,
                     f'{a.shape}, {a.dtype}, {l}^3 stride {stride}')
            c.result(f'{name}: number of patches', a.shape[0] == expected['num_patches'],
                     f'{a.shape[0]}, expected {expected["num_patches"]}')
