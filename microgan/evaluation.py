'''
Pass criteria for a training run (docs/evaluation.md), as pure functions.

Training health (section B) comes from log.csv. WGAN-GP's critic settles at slope
g = 1 + W / (2 lambda), so the logged Wasserstein estimate W_hat should equal
2 lambda g (g - 1). Per window of iterations:
  ratio     W_hat / 2 lambda g (g - 1)       1 if the critic is at its best trade-off
  spread    sqrt(GP / lambda - (g - 1)^2) / g  spread of the per-sample slopes, relative to g
            (exact: GP / lambda = mean((g_i - 1)^2) = (g - 1)^2 + variance of the g_i)
  distance  W_hat / g                          estimate of the real-fake distance
  spike     largest penalty / median penalty

Output (C) and variety (D) compare generated volumes with a noise floor: the same
measures on non-overlapping real crops of the generated volume's size.
'''
import math
import statistics as st

import numpy as np

from . import metrics

# Thresholds (docs/evaluation.md)
RATIO_MAX = 1.10      # B2: hard fail above this
RATIO_LOW = 0.90      # B2: investigate below this
G_GUARD = 1.3         # B2: ratio scored only where the window's median g is above this
RATIO_FROM = 250      # B2: windows starting after this iteration
SPREAD_WARN = 0.15    # B3: investigate above this
SPREAD_FAIL = 0.20    # B3: hard fail above this
LATE_FROM = 500       # B3, B5: windows starting after this iteration
RISE_MAX = 0.10       # B4: no window's distance more than this above the lowest so far
SPIKE_MAX = 5.0       # B5: largest penalty / median in a window
COLLAPSE = 0.9        # D: mean voxel agreement between seeds at or above this = collapse
FEATURE_THRESHOLD = math.exp(-1)  # C7: feature size where normalised S2 drops below 1/e
FEATURE_MIN_FRACTION = 0.2  # C7: score feature size only for phases at least this common
RMAX = 48             # longest S2 distance, voxels

PASS, INVESTIGATE, FAIL, NOT_SCORED = 'PASS', 'INVESTIGATE', 'FAIL', 'NOT SCORED'


# ---------------------------------------------------------------- B: training health

def _row_values(r, lam):
    W, g, gp = float(r['wasserstein']), float(r['grad_norm']), float(r['gradient_penalty'])
    pred = 2 * lam * g * (g - 1)
    return {
        'g': g,
        'ratio': W / pred if abs(pred) > 1e-12 else None,
        'spread': math.sqrt(max(gp / lam - (g - 1) ** 2, 0.0)) / g if g > 0 else None,
        'distance': W / g if g > 0 else None,
        'gp': gp,
    }


def _median(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def windows(rows, lam, window=250):
    """Per window of `window` rows: start, end, and medians of g, ratio, spread, distance;
    spike = largest penalty / median penalty."""
    out = []
    for a in range(0, len(rows), window):
        vals = [_row_values(r, lam) for r in rows[a:a + window]]
        gps = [v['gp'] for v in vals]
        med_gp = st.median(gps)
        out.append({
            'start': int(rows[a]['iteration']),
            'end': int(rows[min(a + window, len(rows)) - 1]['iteration']),
            'g': _median(v['g'] for v in vals),
            'ratio': _median(v['ratio'] for v in vals),
            'spread': _median(v['spread'] for v in vals),
            'distance': _median(v['distance'] for v in vals),
            'spike': max(gps) / med_gp if med_gp > 0 else None,
        })
    return out


def log_health(rows, lam, window=250, end_level=None):
    """Section B verdicts from log.csv rows (csv.DictReader dicts).

    :param end_level: distance to compare the last 1,000 iterations with (reported only)
    """
    ws = windows(rows, lam, window)

    # B2: ratio, only where the predicted value isn't too small to compare with
    scored = [w for w in ws if w['start'] > RATIO_FROM and w['g'] is not None and w['g'] > G_GUARD
              and w['ratio'] is not None]
    if not scored:
        b2 = {'verdict': NOT_SCORED, 'detail': f'no window after iteration {RATIO_FROM} with median g > {G_GUARD}'}
    else:
        hi = max(scored, key=lambda w: w['ratio'])
        lo = min(scored, key=lambda w: w['ratio'])
        verdict = FAIL if hi['ratio'] > RATIO_MAX else INVESTIGATE if lo['ratio'] < RATIO_LOW else PASS
        b2 = {'verdict': verdict,
              'detail': f'ratio {lo["ratio"]:.3f}–{hi["ratio"]:.3f} over {len(scored)} windows '
                        f'(fail above {RATIO_MAX}, investigate below {RATIO_LOW}); '
                        f'{len(ws) - len(scored)} window(s) not scored'}

    late = [w for w in ws if w['start'] > LATE_FROM]
    # B3: spread of the per-sample slopes
    sp = [w for w in late if w['spread'] is not None]
    if not sp:
        b3 = {'verdict': NOT_SCORED, 'detail': f'no window after iteration {LATE_FROM}'}
    else:
        top = max(w['spread'] for w in sp)
        verdict = FAIL if top > SPREAD_FAIL else INVESTIGATE if top > SPREAD_WARN else PASS
        b3 = {'verdict': verdict, 'detail': f'spread {min(w["spread"] for w in sp):.1%}–{top:.1%} of g '
                                            f'(investigate above {SPREAD_WARN:.0%}, fail above {SPREAD_FAIL:.0%})'}

    # B4: no rise of the distance estimate above the lowest window so far
    rises, lowest = [], None
    for w in ws:
        d = w['distance']
        if d is None:
            continue
        if lowest is not None and lowest > 0:
            rises.append((d / lowest - 1, w))
        lowest = d if lowest is None else min(lowest, d)
    if not rises:
        b4 = {'verdict': NOT_SCORED, 'detail': 'fewer than two windows'}
    else:
        worst, w = max(rises, key=lambda x: x[0])
        b4 = {'verdict': FAIL if worst > RISE_MAX else PASS,
              'detail': f'largest rise above the lowest window so far {worst:+.1%} '
                        f'(iterations {w["start"]}–{w["end"]}; fail above {RISE_MAX:+.0%})'}

    # B5: no spikes
    sk = [w for w in late if w['spike'] is not None]
    if not sk:
        b5 = {'verdict': NOT_SCORED, 'detail': f'no window after iteration {LATE_FROM}'}
    else:
        top = max(sk, key=lambda w: w['spike'])
        b5 = {'verdict': FAIL if top['spike'] > SPIKE_MAX else PASS,
              'detail': f'largest penalty / median up to {top["spike"]:.1f} '
                        f'(iterations {top["start"]}–{top["end"]}; fail above {SPIKE_MAX:g})'}

    last = [_row_values(r, lam)['distance'] for r in rows[-1000:]]
    last_med = _median(last)
    if end_level is None:
        progress = f'distance over the last {len(last)} iterations: {last_med:.4g} (no end level given)'
    else:
        progress = (f'distance over the last {len(last)} iterations: {last_med:.4g}, '
                    f'{"below" if last_med < end_level else "not below"} the end level {end_level:g} (not scored)')
    return {'windows': ws, 'B2': b2, 'B3': b3, 'B4': b4, 'B5': b5, 'progress': progress}


# ---------------------------------------------------------------- C, D: volumes

def feature_size(s2, f, threshold=FEATURE_THRESHOLD):
    """First r (voxels) where normalised S2, (S2(r) - f^2) / (f - f^2), drops below threshold.

    f is the volume's own fraction, so a fraction error doesn't shift it. None if f is 0 or 1
    or the curve never drops that far.
    """
    if not 0 < f < 1:
        return None
    for r in range(1, len(s2)):
        if (s2[r] - f * f) / (f - f * f) < threshold:
            return r
    return None


def voxel_agreement(a, b):
    """Fraction of voxels with the same phase in two volumes of the same shape."""
    if a.shape != b.shape:
        raise ValueError(f'Volumes differ in shape: {a.shape} vs {b.shape}')
    return float(np.mean(a == b))


def crop_offsets(shape, crop):
    """Offsets of the 8 non-overlapping corner crops of size `crop` in a volume of `shape`."""
    for n, c in zip(shape, crop):
        if n < 2 * c:
            raise ValueError(f'A volume of {tuple(shape)} holds no 8 non-overlapping crops of {tuple(crop)}')
    return [(z, y, x) for z in (0, shape[0] - crop[0]) for y in (0, shape[1] - crop[1])
            for x in (0, shape[2] - crop[2])]


def crops(img, crop):
    """The 8 non-overlapping crops (see crop_offsets), as (offset, view) pairs."""
    return [(o, img[o[0]:o[0] + crop[0], o[1]:o[1] + crop[1], o[2]:o[2] + crop[2]])
            for o in crop_offsets(img.shape, crop)]


def feature_phases(fractions):
    """Phases with at least FEATURE_MIN_FRACTION of the real data ({value: fraction})."""
    return [v for v, f in fractions.items() if f >= FEATURE_MIN_FRACTION]


def measure(img, values, feature_values, rmax=RMAX):
    """Section C measures of one volume, as {name: value or None}.

    'feature size <v>' is the mean over axes; 'axis difference <v>' is max - min of the
    per-axis feature sizes.
    """
    out = {}
    for p in metrics.phase_fractions(img, values):
        out[f'fraction {p["value"]}'] = p['fraction']
    for k, v in metrics.interface_per_voxel(img, values).items():
        out[f'interface {k}'] = v
    tpb = metrics.tpb_per_voxel(img, values)
    if tpb is not None:
        out['tpb'] = tpb
    for v in feature_values:
        mask = img == v
        f = float(mask.mean())
        sizes = {ax: feature_size(metrics.two_point(mask, i, rmax), f) for i, ax in enumerate(metrics.AXES)}
        for ax, s in sizes.items():
            out[f'feature size {v} {ax}'] = s
        ok = [s for s in sizes.values() if s is not None]
        out[f'feature size {v}'] = float(np.mean(ok)) if len(ok) == 3 else None
        out[f'axis difference {v}'] = float(max(ok) - min(ok)) if len(ok) == 3 else None
    return out


def scored_names(values, feature_values, three_phases):
    """Names of the measures scored in section C, in report order."""
    names = [f'fraction {v}' for v in values]
    names += [f'feature size {v}' for v in feature_values] + [f'axis difference {v}' for v in feature_values]
    pairs = [f'{a}-{b}' for i, a in enumerate(values) for b in values[i + 1:]]
    names += [f'interface {p}' for p in pairs] + (['tpb'] if three_phases else [])
    return names


def is_fraction_dependent(name):
    """C8: TPB and interface depend on fractions, so are scored only if all fractions are within the floor."""
    return name == 'tpb' or name.startswith('interface ')


def floor_summary(whole, crop_measures):
    """Noise floor: each crop's difference from the whole data with min, max, range
    ('axis difference': the crops' own values)."""
    out = {}
    for name in whole:
        if name.startswith('axis difference'):
            vals = [m[name] for m in crop_measures if m.get(name) is not None]
            kind = 'value'
        else:
            vals = [m[name] - whole[name] for m in crop_measures
                    if m.get(name) is not None and whole[name] is not None]
            kind = 'difference from whole'
        if vals:
            out[name] = {'kind': kind, 'values': vals, 'min': min(vals), 'max': max(vals),
                         'range': max(vals) - min(vals)}
    return out


def error(name, value, whole):
    """Difference from the whole data ('axis difference': the value itself, 0 is perfect)."""
    if value is None:
        return None
    if name.startswith('axis difference'):
        return value
    return None if whole.get(name) is None else value - whole[name]


def within_floor(name, err, floor):
    """True if err is inside the crops' [min, max] ('axis difference': at most max)."""
    if err is None or name not in floor:
        return False
    f = floor[name]
    if f['kind'] == 'value':
        return err <= f['max']
    return f['min'] <= err <= f['max']


def trend(errors, width):
    """'shrinking', 'flat' or 'growing': change in |error| from first to last copy, against
    the floor's range `width`. None if an end is missing."""
    if not errors or errors[0] is None or errors[-1] is None:
        return None
    change = abs(errors[-1]) - abs(errors[0])
    if change < -width:
        return 'shrinking'
    if change > width:
        return 'growing'
    return 'flat'


def c_outcome(final_within, trends, phases_present):
    """'baseline candidate' (all within the floor at the end), 'run longer' (nothing growing,
    something shrinking, all phases present), else 'next question'."""
    if final_within and all(final_within.values()):
        return 'baseline candidate'
    t = [x for x in trends.values() if x is not None]
    if phases_present and 'growing' not in t and 'shrinking' in t:
        return 'run longer'
    return 'next question'


def d_verdict(seed_agreements, real_pair_max):
    """Section D: FAIL if mean seed agreement >= COLLAPSE, INVESTIGATE if above the highest
    real-crop agreement, else PASS."""
    m = float(np.mean(seed_agreements))
    if m >= COLLAPSE:
        return FAIL, m
    if m > real_pair_max:
        return INVESTIGATE, m
    return PASS, m
