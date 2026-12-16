import numpy as np
import tifffile
import h5py
import hashlib
import os

# Bump when the patch file layout changes, so old caches are rebuilt
CACHE_FORMAT = 1
# Compared before reuse; source_file is stored but not compared, so moving the data doesn't force a rebuild
CHECKED_KEYS = ['format', 'source_sha256', 'patch_size', 'stride', 'phase_values', 'num_patches']


def file_sha256(path):
    """SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def expected_cache_info(data_paths, patch_size, patch_stride):
    """
    Values a matching cache file should hold.
    :param data_paths: list of TIFF paths; only the first is used
    """
    img = tifffile.imread(data_paths[0])
    num_patches = 1
    for dim in img.shape:
        num_patches *= len(range(0, dim - patch_size + 1, patch_stride))  # same loops as in extract_patches
    return {
        'format': CACHE_FORMAT,
        'source_file': os.path.abspath(data_paths[0]),
        'source_sha256': file_sha256(data_paths[0]),
        'patch_size': patch_size,
        'stride': patch_stride,
        'phase_values': [int(v) for v in np.unique(img)],
        'num_patches': num_patches,
    }


def _plain(value):
    """Convert NumPy values read from HDF5 attributes to plain Python."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def cache_problems(cache_file, expected):
    """Reasons the cache file can't be reused; empty if it can."""
    if not os.path.exists(cache_file):
        return ['no cache file yet']
    try:
        with h5py.File(cache_file, 'r') as hf:
            if not hf.attrs.get('complete', False):
                return ['cache file is incomplete or from older code']
            problems = []
            for key in CHECKED_KEYS:
                stored = _plain(hf.attrs.get(key))
                if stored != expected[key]:
                    problems.append(f'{key}: cache has {stored!r}, expected {expected[key]!r}')
            patch_size = expected['patch_size']
            want = (expected['num_patches'], len(expected['phase_values']), patch_size, patch_size, patch_size)
            shape = hf['patches'].shape if 'patches' in hf else None
            if shape != want:
                problems.append(f'patches shape: cache has {shape}, expected {want}')
            return problems
    except OSError as e:
        return [f'cache file could not be read ({e})']


def load_or_build_patches(data_paths, patch_stride, cache_file, patch_size = 64):
    """
    Reuse the patch cache if it matches the data and settings, otherwise rebuild it.
    :param data_paths: list of TIFF paths; only the first is used
    :return: cache file path, dict from expected_cache_info
    """
    expected = expected_cache_info(data_paths, patch_size, patch_stride)
    problems = cache_problems(cache_file, expected)
    if not problems:
        print(f"Reusing patch cache {cache_file} ({expected['num_patches']} patches)")
        return cache_file, expected

    print(f'Building patch cache {cache_file}:')
    for problem in problems:
        print(f'  - {problem}')
    # Build under a temporary name so a crash never leaves a file that looks complete
    tmp_path = cache_file + '.tmp'
    extract_patches(data_paths, patch_stride, tmp_path, patch_size)
    with h5py.File(tmp_path, 'a') as hf:
        for key, value in expected.items():
            hf.attrs[key] = value
        hf.attrs['complete'] = True  # written last
    os.replace(tmp_path, cache_file)
    return cache_file, expected


def extract_patches(data_paths, patch_stride, cache_file, patch_size = 64):
    """Cut l^3 patches at the given stride, one-hot encode them and write them to an HDF5 file."""
    img = tifffile.imread(data_paths[0])

    if img.ndim != 3:
        raise ValueError("Input must be 3D")

    if any(dim < patch_size for dim in img.shape):
        raise ValueError("Patch size cannot exceed image dimensions")


    vals = np.unique(img)  # sorted, so channel k is the k-th lowest grey value
    num_phases = len(vals)

    with h5py.File(cache_file, "w") as hf:

        data_shape = (0, num_phases, patch_size, patch_size, patch_size)
        maxshape = (None, *data_shape[1:])

        hf.create_dataset("patches",
                          shape=data_shape,
                          maxshape=maxshape,
                          chunks=(1, num_phases, patch_size,patch_size,patch_size),
                          dtype = np.float32,
                          compression="gzip")

        patch_count = 0
        for z in range(0, img.shape[0] - patch_size + 1, patch_stride):
            for y in range(0, img.shape[1] - patch_size +1, patch_stride):
                for x in range(0, img.shape[2] - patch_size + 1, patch_stride):
                    patch = img[z:z+patch_size, y:y+patch_size,x:x+patch_size]

                    patch_encoded = np.zeros((num_phases, patch_size,patch_size,patch_size))

                    for i, ph in enumerate(vals):
                        patch_encoded[i] = (patch==ph).astype(np.float32)

                    hf["patches"].resize((patch_count+1), axis=0)
                    hf["patches"][patch_count] = patch_encoded
                    patch_count += 1

        print(f"Successfully extracted {patch_count} patches to {cache_file}")

    return cache_file
