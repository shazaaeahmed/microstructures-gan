'''
Checks for microgan/metrics.py on small made-up volumes with known answers.

    python tests/check_metrics.py

Each check prints PASS or stops with an AssertionError. Fast metrics are also compared
with slow loop versions.
'''
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from microgan import metrics  # noqa: E402

rng = np.random.default_rng(0)


def check(name, ok, detail=''):
    assert ok, f'{name} FAILED {detail}'
    print(f'PASS  {name} {detail}')


# ------------------------------------------------ slow reference versions (loops)

def s2_slow(mask, axis, rmax):
    m = np.moveaxis(mask, axis, 0)
    n = m.shape[0]
    out = []
    for r in range(0, min(rmax, n - 1) + 1):
        hits = total = 0
        for i in range(n - r):
            hits += np.count_nonzero(m[i] & m[i + r])
            total += m[i].size
        out.append(hits / total)
    return out


def lineal_slow(mask, axis, rmax):
    m = np.moveaxis(mask, axis, 0)
    n = m.shape[0]
    out = []
    for r in range(0, min(rmax, n - 1) + 1):
        hits = total = 0
        for i in range(n - r):
            seg = np.all(m[i:i + r + 1], axis=0)  # voxels i..i+r all in the phase
            hits += np.count_nonzero(seg)
            total += seg.size
        out.append(hits / total)
    return out


def interface_slow(img, values):
    counts = {}
    Z, Y, X = img.shape
    for z, y, x in itertools.product(range(Z), range(Y), range(X)):
        for dz, dy, dx in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            if z + dz < Z and y + dy < Y and x + dx < X:
                a, b = sorted((int(img[z, y, x]), int(img[z + dz, y + dy, x + dx])))
                if a != b:
                    counts[f'{a}-{b}'] = counts.get(f'{a}-{b}', 0) + 1
    pairs = [f'{a}-{b}' for i, a in enumerate(values) for b in values[i + 1:]]
    return {p: counts.get(p, 0) / img.size for p in pairs}


def tpb_slow(img, values):
    Z, Y, X = img.shape
    n = 0
    for z, y, x in itertools.product(range(Z), range(Y), range(X)):
        # edge along z at (y..y+1, x..x+1), along y at (z..z+1, x..x+1), along x at (z..z+1, y..y+1)
        if y + 1 < Y and x + 1 < X:
            n += set(img[z, y:y + 2, x:x + 2].ravel().tolist()) >= set(values)
        if z + 1 < Z and x + 1 < X:
            n += set(img[z:z + 2, y, x:x + 2].ravel().tolist()) >= set(values)
        if z + 1 < Z and y + 1 < Y:
            n += set(img[z:z + 2, y:y + 2, x].ravel().tolist()) >= set(values)
    return n / img.size


# ------------------------------------------------ checks

# 1. Fast versions equal the slow loop versions on a random 3-phase volume
img = rng.choice([0, 128, 255], size=(6, 7, 8), p=[0.5, 0.3, 0.2]).astype(np.uint8)
vals = [0, 128, 255]
for v in vals:
    for ax in range(3):
        m = img == v
        assert np.allclose(metrics.two_point(m, ax, 10), s2_slow(m, ax, 10)), f'S2 phase {v} axis {ax}'
        assert np.allclose(metrics.lineal_path(m, ax, 10), lineal_slow(m, ax, 10)), f'L phase {v} axis {ax}'
check('S2 and lineal path match loop versions', True, '(3 phases x 3 axes, r up to the axis length)')
fast, slow = metrics.interface_per_voxel(img, vals), interface_slow(img, vals)
check('interface per voxel matches loop version', all(np.isclose(fast[k], slow[k]) for k in slow), str(fast))
check('TPB per voxel matches loop version', np.isclose(metrics.tpb_per_voxel(img, vals), tpb_slow(img, vals)),
      f'{metrics.tpb_per_voxel(img, vals):.4f}')

# 2. TPB worked out by hand. One layer [[0,1],[2,0]]: the single edge along z has all
#    three phases around it -> 1 edge / 4 voxels = 0.25. Two identical layers: 2 edges
#    along z; edges along y and x only ever see two phases -> 2 / 8 = 0.25
one = np.array([[[0, 1], [2, 0]]], np.uint8)
check('TPB by hand, 1 layer', metrics.tpb_per_voxel(one, [0, 1, 2]) == 0.25)
check('TPB by hand, 2 layers', metrics.tpb_per_voxel(np.concatenate([one, one]), [0, 1, 2]) == 0.25)
check('TPB is None for 2 phases', metrics.tpb_per_voxel(one, [0, 1]) is None)

# 3. S2(0) = fraction; with no structure, S2(r > 0) ~ fraction^2
noise = rng.random((40, 40, 40)) < 0.3
s = metrics.two_point(noise, 0, 10)
check('S2(0) equals the phase fraction', np.isclose(s[0], noise.mean()))
check('random noise: S2(r>0) ~ fraction^2', all(abs(x - noise.mean() ** 2) < 0.01 for x in s[1:]),
      f'(fraction^2 = {noise.mean() ** 2:.4f}, S2(1..10) = {min(s[1:]):.4f}..{max(s[1:]):.4f})')

# 4. Continuity: straight rods along z -> C(r) = 1. Rods with a one-voxel gap every 10
#    voxels -> a line of 10 voxels always hits a gap, so C(r) = 0 from r = 9
rods = np.zeros((100, 30, 30), np.uint8)
rods[:, 5:10, 5:10] = 255
rods[:, 18:23, 15:20] = 255
C = metrics.continuity(metrics.lineal_path(rods == 255, 0, 64))
check('straight rods: C(r) = 1 for every r', np.allclose(C, 1))
cut = rods.copy()
cut[::10] = 0
C = metrics.continuity(metrics.lineal_path(cut == 255, 0, 64))
check('rods cut every 10: C(r) = 0 for r >= 9', np.allclose(C[9:], 0))
check('rods cut every 10: C(r) falls from 1 for r < 9', C[0] == 1 and all(C[r] > C[r + 1] > 0 for r in range(8)),
      f'C(1..8) = {np.round(C[1:9], 3).tolist()}')
check('rods across the axis: C along y drops to 0', metrics.continuity(metrics.lineal_path(rods == 255, 1, 20))[10] == 0)

# 5. Fibre geometry on a made-up fibre volume: discs of radius 5 on a square grid,
#    20 voxels apart, every other row shifted by 10, running along z
Y, X = 100, 120
yy, xx = np.mgrid[0:Y, 0:X]
sec = np.zeros((Y, X), bool)
for row, cy in enumerate(range(10, Y, 20)):
    for cx in range(10 + 10 * (row % 2), X, 20):
        sec |= (yy - cy) ** 2 + (xx - cx) ** 2 <= 25
fib = np.repeat(np.where(sec, 255, 0).astype(np.uint8)[None], 80, axis=0)
d = metrics.describe_volume(fib, fibres=True)
f = d['fibres']
area = int(sec[0:20, 0:20].sum())  # one disc, inside the first cell
check('fibre value and axis guessed', f['fibre_value'] == 255 and f['fibre_axis'] == 'z', str(f['guess']))
check('straight fibres: straight = True, C = 1', f['straight'] and np.allclose(f['continuity']['C'], 1))
check('fibre area and radius', f['area_px']['min'] == f['area_px']['max'] == area
      and np.isclose(f['radius_from_area']['mean'], np.sqrt(area / np.pi)),
      f'(area {area} px, radius {np.sqrt(area / np.pi):.3f})')
check('nearest spacing = 20', np.isclose(f['nearest_centre_spacing']['min'], 20)
      and np.isclose(f['nearest_centre_spacing']['max'], 20))
check('packing pattern: 2 neighbours at 20, 4 at 22.36',
      f['neighbour_distances_middle_fibre'] == [20.0, 20.0, 22.36, 22.36, 22.36, 22.36],
      str(f['neighbour_distances_middle_fibre']))
check('round fibres: height/width = 1', f['height_to_width']['min'] == f['height_to_width']['max'] == 1)

# 6. A generated volume missing a phase still reports it (as 0) when given the real values
d = metrics.describe_volume(np.zeros((10, 10, 10), np.uint8), values=[0, 128, 255])
check('missing phase reported as 0', [p['fraction'] for p in d['phases']] == [1.0, 0.0, 0.0])

print('All metric checks passed.')
