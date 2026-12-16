'''
Describe one segmented 3D volume (real data or a generated volume.tif). Read-only.

    python scripts/describe_data.py data/NMC/NMC.tif
    python scripts/describe_data.py data/IdealFibres/uniform_hexpacked_8bit_pitch0.5.tif --fibres
    python scripts/describe_data.py <generated volume.tif> --like docs/data/IdealFibres/summary.json

Writes summary.json, slice_z/y/x.png, curves.png and (fibres) cross_section.png to
docs/data/<name>/ for files under data/, else description/ next to the TIFF (or --out).
'''
import argparse
import datetime
import json
import os
import sys

import numpy as np
import tifffile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Put the project folder on the import path, so this runs from anywhere
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from microgan import metrics  # noqa: E402
from microgan.preprocessing import file_sha256  # noqa: E402

AXES = metrics.AXES


def show_path(path):
    """Repo-relative path, or ~-abbreviated, so home paths stay out of committed files."""
    path = os.path.abspath(path)
    if path.startswith(REPO + os.sep):
        return os.path.relpath(path, REPO)
    home = os.path.expanduser('~')
    return '~' + path[len(home):] if path.startswith(home + os.sep) else path


def default_out_dir(tif):
    """docs/data/<folder name> for training data under data/, else description/ next to the TIFF."""
    tif = os.path.abspath(tif)
    data_dir = os.path.join(REPO, 'data') + os.sep
    if tif.startswith(data_dir):
        return os.path.join(REPO, 'docs', 'data', os.path.basename(os.path.dirname(tif)))
    return os.path.join(os.path.dirname(tif), 'description')


def save_slices(img, out_dir):
    """Middle slice along each axis, saved like util.generate_volume does."""
    mid = [n // 2 for n in img.shape]
    for ax, slc in enumerate((img[mid[0], :, :], img[:, mid[1], :], img[:, :, mid[2]])):
        plt.imsave(os.path.join(out_dir, f'slice_{AXES[ax]}.png'), slc, cmap='gray', vmin=0, vmax=255)


def save_curves(summary, out_file):
    """Two-point correlation (top) and lineal path (bottom) along each axis, one line per phase."""
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for row, key, label in ((0, 'two_point', 'S2(r)'), (1, 'lineal_path', 'L(r)')):
        for ax in range(3):
            for v, curves in summary['curves'][key].items():
                axs[row, ax].plot(curves[AXES[ax]], label=f'phase {v}')
            axs[row, ax].set_title(f'{label} along {AXES[ax]}')
            axs[row, ax].set_ylabel(label)
            axs[1, ax].set_xlabel('r (voxels)')
    axs[0, 0].legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=110)
    plt.close(fig)


def save_cross_section(img, fibres, out_file):
    """Middle cross-section with fibre centres, and a lengthwise slice through a row of
    centres (the middle row may fall between fibres)."""
    fax = AXES.index(fibres['fibre_axis'])
    idx = img.shape[fax] // 2
    sec = np.take(img, idx, axis=fax)
    _, whole = metrics.whole_fibres(sec == fibres['fibre_value'])
    cents = np.array([c.mean(axis=0) for c in whole]) if whole else np.zeros((0, 2))
    if len(cents):
        rows = np.unique(np.round(cents[:, 0]))
        row_idx = int(rows[len(rows) // 2])
    else:
        row_idx = sec.shape[0] // 2
    long_ax = (fax + 1) % 3
    long = np.take(img, row_idx, axis=long_ax)

    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    axs[0].imshow(sec, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    axs[0].plot(cents[:, 1], cents[:, 0], 'r.', ms=3)
    axs[0].axhline(row_idx, color='c', lw=0.8)
    axs[0].set_title(f'Cross-section ({AXES[fax]} = {idx}); fibre value {fibres["fibre_value"]}\n'
                     'red: centres of whole fibres; cyan: lengthwise slice')
    axs[1].imshow(long, cmap='gray', vmin=0, vmax=255, interpolation='nearest', aspect='auto')
    axs[1].set_title(f'Lengthwise slice ({AXES[long_ax]} = {row_idx})')
    for a in axs:
        a.set_xlabel('voxels')
        a.set_ylabel('voxels')
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.close(fig)


def describe_file(tif, out_dir=None, fibres=False, like=None):
    """Describe one TIFF and write its files. Returns (summary, out_dir).

    :param like: a real dataset's summary dict whose phase values and fibre settings are used
    """
    out_dir = out_dir or default_out_dir(tif)
    os.makedirs(out_dir, exist_ok=True)
    img = tifffile.imread(tif)

    values, fibre_value, fibre_axis = None, None, None
    if like is not None:
        values = like['phase_values']
        if 'fibres' in like:
            fibres = True
            fibre_value, fibre_axis = like['fibres']['fibre_value'], like['fibres']['fibre_axis']

    summary = {
        'file': show_path(tif),
        'sha256': file_sha256(tif),
        'described': datetime.datetime.now().isoformat(timespec='seconds'),
        'dtype': str(img.dtype),
        'values_in_file': [int(v) for v in np.unique(img)],
        'measured_like': like.get('file') if like is not None else None,
        **metrics.describe_volume(img, values=values, fibres=fibres,
                                  fibre_value=fibre_value, fibre_axis=fibre_axis),
    }
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    save_slices(img, out_dir)
    save_curves(summary, os.path.join(out_dir, 'curves.png'))
    if fibres:
        save_cross_section(img, summary['fibres'], os.path.join(out_dir, 'cross_section.png'))
    return summary, out_dir


def print_summary(s):
    print(f"{s['file']}\n  shape (z, y, x) {s['shape_zyx']}, values in file {s['values_in_file']}")
    for p in s['phases']:
        print(f"  phase {p['value']}: fraction {p['fraction']:.4f}")
    print('  neighbour-equal fraction:', {k: round(v, 4) for k, v in s['neighbour_equal_fraction'].items()})
    print('  interface per voxel:', {k: round(v, 4) for k, v in s['interface_per_voxel'].items()})
    if s['tpb_per_voxel'] is not None:
        print(f"  TPB per voxel: {s['tpb_per_voxel']:.4f}")
    f = s.get('fibres')
    if f:
        rnd = lambda d: None if d is None else {k: round(v, 3) for k, v in d.items()}  # noqa: E731
        print(f"  fibres: value {f['fibre_value']} along {f['fibre_axis']} ({f['given_or_guessed']}), "
              f"straight {f['straight']}")
        print(f"    continuity C16 {f['continuity']['C16']}, C32 {f['continuity']['C32']}, "
              f"C64 {f['continuity']['C64']}")
        print(f"    Vf per cross-section {rnd(f['vf_per_cross_section'])}")
        print(f"    radius {rnd(f['radius_from_area'])}, height/width {rnd(f['height_to_width'])}")
        print(f"    nearest spacing {rnd(f['nearest_centre_spacing'])}, "
              f"fibres per 1000 px2 {f['fibres_per_1000px2']:.3f}")
        print(f"    neighbours of middle fibre {f['neighbour_distances_middle_fibre']}")


def main():
    parser = argparse.ArgumentParser(
        description='Describe a segmented 3D TIFF (real or generated). Read-only.',
        epilog='Examples:\n'
               '  python scripts/describe_data.py data/NMC/NMC.tif\n'
               '  python scripts/describe_data.py data/IdealFibres/uniform_hexpacked_8bit_pitch0.5.tif --fibres\n'
               '  python scripts/describe_data.py volume.tif --like docs/data/IdealFibres/summary.json',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('tif', help='path to the 3D TIFF')
    parser.add_argument('--fibres', action='store_true', help='also measure fibres (value and axis guessed)')
    parser.add_argument('--like', help="a real dataset's summary.json: use its phase values and fibre settings")
    parser.add_argument('--out', help='output folder (default: docs/data/<name>/ or description/ next to the TIFF)')
    args = parser.parse_args()

    like = None
    if args.like:
        with open(args.like) as f:
            like = json.load(f)
    summary, out_dir = describe_file(args.tif, args.out, args.fibres, like)
    print_summary(summary)
    print(f'Saved to {out_dir}')


if __name__ == '__main__':
    main()
