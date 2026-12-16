'''
Microstructure metrics for segmented 3D volumes (real or generated).

A volume is a 3D array of phase values (e.g. 0/128/255) with axes z, y, x.
All lengths are in voxels (no known voxel size).
'''
from collections import deque

import numpy as np

AXES = 'zyx'


def _along(a, axis):
    """View of array a with the given axis moved to the front (no copy)."""
    return np.moveaxis(a, axis, 0)


# ---------------------------------------------------------------- general metrics

def phase_fractions(img, values):
    """Fraction of each phase, plus min/max/std of the per-slice fraction along each axis."""
    out = []
    for v in values:
        mask = img == v
        per_axis = {}
        for ax in range(3):
            other = tuple(a for a in range(3) if a != ax)
            f = mask.mean(axis=other)
            per_axis[AXES[ax]] = {'min': float(f.min()), 'max': float(f.max()), 'std': float(f.std())}
        out.append({'value': int(v), 'fraction': float(mask.mean()), 'slice_fraction': per_axis})
    return out


def neighbour_equal(img):
    """Per axis, fraction of voxels equal to their next neighbour (1.0 = no change along it)."""
    return {AXES[ax]: float(np.mean(np.diff(img.astype(np.int16), axis=ax) == 0)) for ax in range(3)}


def two_point(mask, axis, rmax):
    """Two-point correlation S2(r), r = 0..rmax: probability that two voxels r apart along
    the axis are both in the phase. S2(0) = fraction; tends to fraction^2 without structure."""
    m = _along(mask, axis)
    n = m.shape[0]
    s = [float(m.mean())]
    for r in range(1, min(rmax, n - 1) + 1):
        s.append(float((m[:n - r] & m[r:]).mean()))
    return s


def lineal_path(mask, axis, rmax):
    """Lineal path L(r), r = 0..rmax: probability that r + 1 consecutive voxels along the
    axis all lie in the phase. L(0) = fraction."""
    m = _along(mask, axis)
    n = m.shape[0]
    run = m.copy()  # run[i] = voxels i..i+r all in the phase (r = 0 here)
    L = [float(m.mean())]
    for r in range(1, min(rmax, n - 1) + 1):
        run = run[:-1] & m[r:]
        L.append(float(run.mean()))
    return L


def continuity(L):
    """Continuity C(r) = L(r) / L(0): 1 at every r for unbroken straight fibres, falls with r
    when they are broken."""
    if not L or L[0] == 0:
        return [0.0] * len(L)
    return [x / L[0] for x in L]


def interface_per_voxel(img, values):
    """Interface area per voxel for each phase pair: shared voxel faces / number of voxels."""
    pairs = [(a, b) for i, a in enumerate(values) for b in values[i + 1:]]
    counts = {p: 0 for p in pairs}
    for ax in range(3):
        m = _along(img, ax)
        lo, hi = m[:-1], m[1:]  # each pair of neighbours along this axis shares one face
        for a, b in pairs:
            counts[(a, b)] += int(np.count_nonzero(((lo == a) & (hi == b)) | ((lo == b) & (hi == a))))
    return {f'{int(a)}-{int(b)}': c / img.size for (a, b), c in counts.items()}


def tpb_per_voxel(img, values):
    """Triple-phase boundary density: voxel edges whose 4 surrounding voxels contain all
    three phases, per voxel. None unless there are exactly 3 phases."""
    if len(values) != 3:
        return None
    total = 0
    for ax in range(3):
        m = _along(img, ax)
        # Each edge along this axis is surrounded by a 2x2 square of voxels
        quad = (m[:, :-1, :-1], m[:, 1:, :-1], m[:, :-1, 1:], m[:, 1:, 1:])
        has = [np.logical_or.reduce([q == v for q in quad]) for v in values]
        total += int(np.count_nonzero(has[0] & has[1] & has[2]))
    return total / img.size


# ---------------------------------------------------------------- fibres

def components(mask):
    """4-connected regions of a 2D boolean image, as arrays of (row, col) pixels."""
    seen = np.zeros_like(mask, bool)
    regions = []
    H, W = mask.shape
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        queue = deque([(r0, c0)])
        seen[r0, c0] = True
        pixels = []
        while queue:
            r, c = queue.popleft()
            pixels.append((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and not seen[nr, nc]:
                    seen[nr, nc] = True
                    queue.append((nr, nc))
        regions.append(np.array(pixels))
    return regions


def identify_fibres(img, values):
    """Guess fibre axis (most neighbour-equal) and fibre value (phase with the most separate
    regions in the middle cross-section; the matrix is one region)."""
    ne = neighbour_equal(img)
    axis = max(ne, key=ne.get)
    fax = AXES.index(axis)
    sec = np.take(img, img.shape[fax] // 2, axis=fax)
    counts = {int(v): len(components(sec == v)) for v in values}
    return max(counts, key=counts.get), axis, counts


def whole_fibres(sec_mask):
    """(all regions, regions not touching the edge) of one cross-section."""
    H, W = sec_mask.shape
    regions = components(sec_mask)
    whole = [c for c in regions
             if c[:, 0].min() > 0 and c[:, 1].min() > 0 and c[:, 0].max() < H - 1 and c[:, 1].max() < W - 1]
    return regions, whole


def _stats(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return None
    return {'mean': float(x.mean()), 'std': float(x.std()), 'min': float(x.min()), 'max': float(x.max())}


def fibre_cross_sections(img, fibre_value, fibre_axis, step=20):
    """Fibre size, shape and spacing pooled over cross-sections every `step` slices, as
    distributions rather than grid sizes (generated fibres won't sit on a grid)."""
    fax = AXES.index(fibre_axis)
    n = img.shape[fax]
    idxs = list(range(step // 2, n, step)) or [n // 2]
    areas, ratios, nearest, vfs, n_regions, n_whole = [], [], [], [], [], []
    for i in idxs:
        sec = np.take(img, i, axis=fax) == fibre_value
        regions, whole = whole_fibres(sec)
        vfs.append(float(sec.mean()))
        n_regions.append(len(regions))
        n_whole.append(len(whole))
        for c in whole:
            areas.append(len(c))
            ratios.append((np.ptp(c[:, 0]) + 1) / (np.ptp(c[:, 1]) + 1))  # height / width
        if len(whole) > 1:
            cents = np.array([c.mean(axis=0) for c in whole])
            d = np.sqrt(((cents[:, None] - cents[None]) ** 2).sum(-1))
            np.fill_diagonal(d, np.inf)
            nearest.extend(d.min(axis=1).tolist())

    # Packing: distances from the most central fibre to neighbours within 1.5x its nearest
    sec = np.take(img, n // 2, axis=fax) == fibre_value
    _, whole = whole_fibres(sec)
    pattern = []
    if len(whole) > 1:
        cents = np.array([c.mean(axis=0) for c in whole])
        mid = np.argmin(((cents - np.array(sec.shape) / 2) ** 2).sum(1))
        d = np.sqrt(((cents - cents[mid]) ** 2).sum(1))
        d = np.sort(d[d > 0])
        pattern = [round(float(x), 2) for x in d[d < 1.5 * d[0]]]

    areas = np.array(areas, float)
    vf = float(np.mean(vfs))
    return {
        'slices': {'axis': fibre_axis, 'indices': idxs},
        'vf_per_cross_section': _stats(vfs),
        'regions_per_cross_section': _stats(n_regions),
        'whole_fibres_measured': int(sum(n_whole)),
        'area_px': _stats(areas),
        'radius_from_area': _stats(np.sqrt(areas / np.pi)),  # radius of a circle with that area
        'height_to_width': _stats(ratios),  # 1 for round fibres
        # Vf / mean fibre area: independent of any grid
        'fibres_per_1000px2': float(1000 * vf / areas.mean()) if areas.size else None,
        'nearest_centre_spacing': _stats(nearest),
        'neighbour_distances_middle_fibre': pattern,
    }


# ---------------------------------------------------------------- everything at once

def describe_volume(img, values=None, fibres=False, fibre_value=None, fibre_axis=None, rmax=64):
    """All metrics for one volume, as a JSON-ready dict.

    :param values: phase values to measure (default: those present); pass the real data's
        so a phase missing from a generated volume shows as 0
    :param fibre_value, fibre_axis: default guessed with identify_fibres
    """
    if img.ndim != 3:
        raise ValueError(f'Expected a 3D volume, got shape {img.shape}')
    values = [int(v) for v in (values if values is not None else np.unique(img))]
    out = {
        'shape_zyx': list(img.shape),
        'phase_values': values,
        'phases': phase_fractions(img, values),
        'neighbour_equal_fraction': neighbour_equal(img),
        'interface_per_voxel': interface_per_voxel(img, values),
        'tpb_per_voxel': tpb_per_voxel(img, values),
        'curves': {'rmax': rmax, 'two_point': {}, 'lineal_path': {}},
    }
    for v in values:
        mask = img == v
        out['curves']['two_point'][str(v)] = {AXES[ax]: two_point(mask, ax, rmax) for ax in range(3)}
        out['curves']['lineal_path'][str(v)] = {AXES[ax]: lineal_path(mask, ax, rmax) for ax in range(3)}

    if fibres:
        guessed = None
        if fibre_value is None or fibre_axis is None:
            gv, ga, counts = identify_fibres(img, values)
            guessed = {'fibre_value': gv, 'fibre_axis': ga, 'regions_in_middle_cross_section': counts}
            fibre_value = gv if fibre_value is None else fibre_value
            fibre_axis = ga if fibre_axis is None else fibre_axis
        C = continuity(out['curves']['lineal_path'][str(fibre_value)][fibre_axis])
        out['fibres'] = {
            'fibre_value': int(fibre_value),
            'fibre_axis': fibre_axis,
            'given_or_guessed': 'guessed' if guessed else 'given',
            'guess': guessed,
            # every slice along the fibre axis identical
            'straight': out['neighbour_equal_fraction'][fibre_axis] == 1.0,
            'continuity': {'C': C, **{f'C{r}': (C[r] if r < len(C) else None) for r in (16, 32, 64)}},
            **fibre_cross_sections(img, fibre_value, fibre_axis),
        }
    return out
