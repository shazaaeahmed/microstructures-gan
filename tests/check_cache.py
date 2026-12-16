'''
Check: the patch cache is reused only when it matches the data and settings.

    python tests/check_cache.py [--keep]

On a 64^3 crop of the NMC data, preprocessing.load_or_build_patches:
  1. builds the first time and reuses the file the second time
  2. rebuilds after a stride change, a cleared 'complete' flag, a truncated file,
     a non-HDF5 file and a changed voxel
  3. the rebuilt cache equals a fresh extraction, with no leftover temporary file
~2 s on CPU.
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Patch cache reuse and rebuild', device='cpu', keep=args.keep) as c:
    import os
    import h5py
    import numpy as np
    import tifffile
    from microgan import preprocessing

    tif = os.path.join(c.scratch, 'crop.tif')
    tifffile.imwrite(tif, tifffile.imread('data/NMC/NMC.tif')[:64, :64, :64])
    cache = os.path.join(c.scratch, 'cache.h5')
    l, stride = 32, 16

    # Count builds by wrapping extract_patches (load_or_build_patches looks it up by name)
    builds = []
    real_extract = preprocessing.extract_patches

    def counting_extract(*a, **k):
        builds.append(1)
        return real_extract(*a, **k)

    preprocessing.extract_patches = counting_extract

    def load(sf=stride):
        before = len(builds)
        preprocessing.load_or_build_patches([tif], sf, cache, l)
        return len(builds) > before  # True if it (re)built

    c.result('first call builds the cache', load())
    c.result('second call reuses it', not load())
    c.result('stride change rebuilds', load(sf=8))
    load()  # back to the normal stride

    with h5py.File(cache, 'a') as hf:
        hf.attrs['complete'] = False
    c.result("cleared 'complete' flag rebuilds", load())

    with h5py.File(cache, 'a') as hf:
        hf['patches'].resize(3, axis=0)
    c.result('truncated patch file rebuilds', load())

    with open(cache, 'w') as f:
        f.write('not an HDF5 file')
    c.result('non-HDF5 file rebuilds', load())

    vol = tifffile.imread(tif)
    vol[0, 0, 0] = 255 if vol[0, 0, 0] != 255 else 0
    tifffile.imwrite(tif, vol)
    c.result('changed voxel rebuilds', load())

    # The cache after all that must hold exactly what a fresh extraction gives
    fresh = os.path.join(c.scratch, 'fresh.h5')
    real_extract([tif], stride, fresh, l)
    with h5py.File(cache, 'r') as a, h5py.File(fresh, 'r') as b:
        c.result('rebuilt cache equals a fresh extraction',
                 np.array_equal(a['patches'][:], b['patches'][:]), f'{a["patches"].shape}')
    c.result('no leftover temporary file', not os.path.exists(cache + '.tmp'))
