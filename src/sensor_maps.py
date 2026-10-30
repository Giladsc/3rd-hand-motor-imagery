#%%
"""
Sensor-level ERD maps with an exact, family-wise error controlled test per map.

    contrast_cells()     per participant: mean-log power per contrast x band x sensor
    exact_pass()         exact sign-flip enumeration -> step-down max-|t| per family
    run_sensor_maps()    the published design on a TFR tree
                         -> Figures/<label>/Group/SensorMaps/{sensor_maps.npz, .json}
    plot_sensor_maps()   one topomap per contrast x band, surviving sensors in black

THE MEASUREMENT. Each participant's saved TFR is a log-ratio against the baseline,
q = log10(P / mean_B P). Averaging that over a band is not the same as baselining the
band, so the measurement here is the mean-log: q - mean_B(q), i.e. log10 P minus its
own baseline-time mean, with baseline B = [-2.0, -0.5] s, averaged over the closed
window 0.5-4.5 s and over a band's 1 Hz bins, edges inclusive (Mu 8-13 Hz, Beta 13-30
Hz). A contrast is the paired difference of two conditions' maps.

THE TEST. Under the null of no difference, each participant's difference map is as
likely as its negation, so flipping the sign of a participant's WHOLE row - every
sensor, band and contrast at once - is exchangeable and carries the dependence between
cells into the null. With N participants there are 2**N sign vectors; |t| is unchanged
by flipping everyone, so enumerating the 2**(N-1) vectors with participant 0 fixed
gives exactly the same p-values as the full 2**N set, at half the cost. Every p here is
exact, not Monte Carlo. N = 21 is 1,048,576 vectors.

Within a family, the step-down max-|t| (Westfall & Young 1993; Romano & Wolf 2005)
compares each cell's |t| with the null maximum over the cells ranked at or below it,
which controls the family-wise error rate strongly and is uniformly more powerful than
the single-step max. The published family is ONE MAP: a contrast x band over all 65
sensors, FWER .05 within it ('map|<contrast>|<band>'). The stricter scopes, one family
per contrast and one over everything, and Benjamini-Hochberg on the exact per-cell p as
an extent map, are written alongside so the choice of family can be read off the output
rather than argued about.

DEGENERATE CELLS. A cell whose values are all exactly zero has t = 0 (a dropped,
re-interpolated channel can do this). A cell with identical non-zero values is a data
fault and raises. Under a permutation, zero spread with a non-zero mean is |t| = +inf,
the limit, and counts against the cell.

The pure functions (observed_t ... bh) need only numpy, so tests/test_sensor_maps.py
checks them against a brute-force enumeration without the analysis stack.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

REL_TOL = 1e-12   # degenerate spread, relative to the cell's sum of squares
CMP_TOL = 1e-10   # relative slack when comparing a permuted |t| with the observed one

CONDITIONS = ('MiddleHand', 'RightHand', 'LeftHand', 'FixatedRest')
SHORT = {'MiddleHand': 'TH', 'RightHand': 'RH', 'LeftHand': 'LH', 'FixatedRest': 'FR'}

DESIGN = {
    'version': 1,
    'measurement': 'mean-log: q - mean_B(q), q = saved log10(P / mean_B P)',
    'baseline': [-2.0, -0.5],
    'window': [0.5, 4.5],
    'bands': {'Mu': [8, 13], 'Beta': [13, 30]},
    'contrasts': [['RightHand', 'LeftHand'], ['MiddleHand', 'RightHand'],
                  ['MiddleHand', 'LeftHand'], ['MiddleHand', 'FixatedRest']],
    'primary_family': 'map: one contrast x band, all sensors',
    'procedure': 'exact sign-flip enumeration, 2**(N-1) vectors with the first sign fixed; '
                 'Westfall-Young / Romano-Wolf step-down max-|t|',
    'secondary': ['contrast-wide and all-cell max-|t| families', 'BH q .05 on exact per-cell p'],
    'alpha': 0.05,
}


class DegenerateCellError(ValueError):
    """A cell whose observed values are identical but not zero: a data fault."""


#%%
# ============================================================
# The statistics (pure numpy)
# ============================================================

def observed_t(X):
    """
    One-sample t per column of ``X`` (participants x cells), with the degenerate rules
    of the module docstring. Returns ``(t, all_zero)``.
    """
    X = np.asarray(X, dtype=float)
    if not np.isfinite(X).all():
        bad = np.unique(np.nonzero(~np.isfinite(X))[1])
        raise ValueError(f'non-finite values in cells {bad.tolist()[:20]}')
    n = X.shape[0]
    s2 = (X ** 2).sum(0)
    mean = X.mean(0)
    ss = ((X - mean) ** 2).sum(0)
    all_zero = s2 == 0.0
    constant = (~all_zero) & (ss <= REL_TOL * s2)
    if constant.any():
        raise DegenerateCellError(f'constant non-zero cells: {np.nonzero(constant)[0].tolist()}')
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(all_zero, 0.0, mean / np.sqrt(ss / (n - 1) / n))
    return t, all_zero


def permuted_abs_t(signs, X, s2):
    """|t| for each sign vector (rows of ``signs``) and cell; ``s2`` = column sums of squares.

    Flipping signs leaves each cell's sum of squares unchanged, so only the sum moves:
    the spread is s2 - s1 * mean, with no second pass over the data.
    """
    n = X.shape[0]
    s1 = signs @ X
    mean = s1 / n
    ss = np.maximum(s2[None, :] - s1 * mean, 0.0)
    degenerate = ss <= REL_TOL * s2[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.abs(mean) / np.sqrt(ss / (n - 1) / n)
    t = np.where(degenerate, np.where(np.abs(s1) > 0, np.inf, 0.0), t)
    return np.where(s2[None, :] == 0.0, 0.0, t)


def exact_signs(n, start, stop):
    """Sign vectors ``start .. stop-1`` of the 2**(n-1) with participant 0 fixed at +1.

    Vector k has participant j+1 negative when bit j of k is set, so code 0 is the
    identity and the codes enumerate every pattern exactly once.
    """
    codes = np.arange(start, stop)
    signs = np.ones((len(codes), n))
    signs[:, 1:] = 1.0 - 2.0 * ((codes[:, None] >> np.arange(n - 1)) & 1)
    return signs


def exact_pass(X, families, alpha=0.05, block=2048):
    """
    One enumeration over every sign vector, serving any number of families.

    ``X`` is participants x cells; ``families`` maps a name to the cell indices it
    covers (families may overlap). Returns ``t``, the exact per-cell ``p_unadjusted``,
    ``n_patterns`` and, per family, full-length ``p_stepdown`` and ``p_singlestep`` arrays
    (NaN outside the family) and the single-step ``critical_t`` at ``alpha``.

    A cell's p counts the vectors whose |t| reaches its own (the identity included, so
    no p is below 1 / 2**(N-1)). The step-down p for the cell ranked j in its family
    counts the vectors whose maximum over the cells ranked j and below reaches it, made
    monotone afterwards so a weaker cell never gets a smaller p than a stronger one.
    """
    X = np.asarray(X, dtype=float)
    n, m = X.shape
    t, all_zero = observed_t(X)
    thr = np.abs(t) * (1.0 - CMP_TOL)
    s2 = (X ** 2).sum(0)
    total = 2 ** (n - 1)
    fam = {}
    for name, idx in families.items():
        idx = np.asarray(idx)
        order = idx[np.argsort(-np.abs(t[idx]), kind='stable')]
        fam[name] = {'order': order, 'thr': thr[order], 'sd': np.zeros(len(idx), np.int64),
                     'ss': np.zeros(len(idx), np.int64), 'null_max': np.empty(total)}
    count = np.zeros(m, np.int64)
    for start in range(0, total, block):
        stop = min(start + block, total)
        A = permuted_abs_t(exact_signs(n, start, stop), X, s2)
        count += (A >= thr[None, :]).sum(0)
        for f in fam.values():
            tail_max = np.maximum.accumulate(A[:, f['order']][:, ::-1], axis=1)[:, ::-1]
            f['sd'] += (tail_max >= f['thr'][None, :]).sum(0)
            f['ss'] += (tail_max[:, :1] >= f['thr'][None, :]).sum(0)
            f['null_max'][start:stop] = tail_max[:, 0]
    p = count / total
    p[all_zero] = 1.0
    out = {'t': t, 'p_unadjusted': p, 'n_patterns': total, 'families': {}}
    for name, f in fam.items():
        p_sd = np.full(m, np.nan)
        p_ss = np.full(m, np.nan)
        p_sd[f['order']] = np.minimum(np.maximum.accumulate(f['sd'] / total), 1.0)
        p_ss[f['order']] = np.minimum(f['ss'] / total, 1.0)
        zero = f['order'][all_zero[f['order']]]
        p_sd[zero] = p_ss[zero] = 1.0
        null_desc = np.sort(f['null_max'])[::-1]
        out['families'][name] = {'p_stepdown': p_sd, 'p_singlestep': p_ss,
                                 'critical_t': float(null_desc[int(np.floor(alpha * total))])}
    return out


def bh(p, q=0.05):
    """Benjamini-Hochberg step-up: adjusted p in input order, and the rejection mask."""
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p, kind='stable')
    adjusted = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out, out <= q


def map_families(contrast_names, band_names, n_sensors):
    """The three family scopes over cells laid out (contrast, band, sensor)."""
    per_contrast = len(band_names) * n_sensors
    families = {'all': np.arange(len(contrast_names) * per_contrast)}
    for c, name in enumerate(contrast_names):
        families[f'contrast|{name}'] = np.arange(c * per_contrast, (c + 1) * per_contrast)
    for c, name in enumerate(contrast_names):
        for b, band in enumerate(band_names):
            start = c * per_contrast + b * n_sensors
            families[f'map|{name}|{band}'] = np.arange(start, start + n_sensors)
    return families


#%%
# ============================================================
# The cells, from a TFR tree
# ============================================================

def contrast_name(pair):
    return f'{SHORT[pair[0]]}-{SHORT[pair[1]]}'


def condition_cells(group, design=DESIGN):
    """``Q[participant, condition, sensor, frequency]``: the window mean of the mean-log.

    ``group`` is ``tfr_group.load_group_tfrs`` output; conditions in ``CONDITIONS`` order.
    """
    times, freqs = np.asarray(group.times), np.asarray(group.freqs)
    b_lo, b_hi = design['baseline']
    w_lo, w_hi = design['window']
    b_mask = (times >= b_lo) & (times <= b_hi)
    w_mask = (times >= w_lo) & (times <= w_hi)
    subjects = list(group.subjects)
    Q = np.zeros((len(subjects), len(CONDITIONS), len(group.ch_names), len(freqs)))
    for i, subject in enumerate(subjects):
        for c, condition in enumerate(CONDITIONS):
            q = group.by_subject[subject][condition].data
            q = q - q[:, :, b_mask].mean(-1, keepdims=True)
            Q[i, c] = q[:, :, w_mask].mean(-1)
    return Q, freqs


def contrast_cells(Q, freqs, design=DESIGN):
    """``X[participant, cell]`` with cells ordered (contrast, band, sensor)."""
    blocks = []
    for a, b in design['contrasts']:
        diff = Q[:, CONDITIONS.index(a)] - Q[:, CONDITIONS.index(b)]
        for lo, hi in design['bands'].values():
            blocks.append(diff[:, :, (freqs >= lo) & (freqs <= hi)].mean(-1))
    return np.concatenate(blocks, axis=1)


def design_hash(design=DESIGN):
    return hashlib.sha1(json.dumps(design, sort_keys=True).encode()).hexdigest()[:12]


def run_sensor_maps(label='TFR_fcz', subjects=None, paths=None, design=DESIGN, block=2048):
    """
    The published sensor maps on one TFR tree, written to
    ``Figures/<label>/Group/SensorMaps/``.

    ``subjects`` defaults to every study participant with recordings. The exact pass
    takes a few minutes at N = 21 (2**20 vectors x 520 cells).
    """
    from .tfr_batch import list_subjects, project_paths
    from .tfr_group import load_group_tfrs

    paths = paths or project_paths(label=label)
    subjects = list(subjects) if subjects is not None else list_subjects(paths)
    group = load_group_tfrs(subjects, events=list(CONDITIONS), paths=paths)
    Q, freqs = condition_cells(group, design)
    X = contrast_cells(Q, freqs, design)
    names = [contrast_name(pair) for pair in design['contrasts']]
    bands = list(design['bands'])
    families = map_families(names, bands, len(group.ch_names))
    result = exact_pass(X, families, design['alpha'], block=block)
    q_bh, rejected_bh = bh(result['p_unadjusted'], design['alpha'])

    family_names = list(families)
    out_dir = paths.figures / 'Group' / 'SensorMaps'
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / 'sensor_maps.npz', t=result['t'], p_unadjusted=result['p_unadjusted'],
        q_bh=q_bh, family_names=np.array(family_names),
        p_stepdown=np.array([result['families'][k]['p_stepdown'] for k in family_names]),
        p_singlestep=np.array([result['families'][k]['p_singlestep'] for k in family_names]),
        critical_t=np.array([result['families'][k]['critical_t'] for k in family_names]),
        contrasts=np.array(names), bands=np.array(bands), channels=np.array(group.ch_names),
        subjects=np.array(list(group.subjects)), condition_cells=Q, freqs=freqs,
        n_patterns=result['n_patterns'], design_hash=design_hash(design))

    per_map = {}
    alpha = design['alpha']
    for name in names:
        for band in bands:
            key = f'map|{name}|{band}'
            idx = families[key]
            p = result['families'][key]['p_stepdown'][idx]
            t = result['t'][idx]
            per_map[f'{name} {band}'] = {
                'n_significant': int((p <= alpha).sum()),
                'sensors': [group.ch_names[i] for i in np.flatnonzero(p <= alpha)],
                'direction': {'more ERD in first': int(((p <= alpha) & (t < 0)).sum()),
                              'less ERD in first': int(((p <= alpha) & (t > 0)).sum())},
                'critical_t': result['families'][key]['critical_t']}
    summary = {'design': design, 'design_hash': design_hash(design), 'label': label,
               'n': len(group.subjects), 'subjects': list(group.subjects),
               'n_patterns': result['n_patterns'], 'maps': per_map,
               'stricter_scopes': {k: int((result['families'][k]['p_stepdown'][families[k]]
                                           <= alpha).sum())
                                   for k in family_names if not k.startswith('map|')},
               'bh_cells': int(rejected_bh.sum())}
    (out_dir / 'sensor_maps.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    for key, entry in per_map.items():
        print(f'  {key:12s} {entry["n_significant"]:2d} sensors  '
              f'(critical |t| {entry["critical_t"]:.2f})')
    return summary


def plot_sensor_maps(label='TFR_fcz', paths=None, info=None):
    """One topomap per contrast x band from ``sensor_maps.npz``; surviving sensors in black.

    ``info`` supplies channel positions; by default it is read from the first saved TFR.
    """
    import matplotlib.pyplot as plt
    import mne

    from .tfr_batch import project_paths

    paths = paths or project_paths(label=label)
    out_dir = paths.figures / 'Group' / 'SensorMaps'
    data = np.load(out_dir / 'sensor_maps.npz')
    names, bands = [str(x) for x in data['contrasts']], [str(x) for x in data['bands']]
    family_names = [str(x) for x in data['family_names']]
    channels = [str(x) for x in data['channels']]
    if info is None:
        first = sorted(paths.tfrs.glob(f'{data["subjects"][0]}_*_tfr.h5'))[0]
        tfr = mne.time_frequency.read_tfrs(first)
        tfr = tfr[0] if isinstance(tfr, list) else tfr
        info = mne.pick_info(tfr.info, [tfr.info.ch_names.index(ch) for ch in channels])
    n_sensors = len(channels)
    X = contrast_cells(data['condition_cells'], data['freqs'])
    fig, axes = plt.subplots(len(bands), len(names), figsize=(2.6 * len(names), 2.6 * len(bands)),
                             squeeze=False)
    for c, name in enumerate(names):
        for b, band in enumerate(bands):
            start = (c * len(bands) + b) * n_sensors
            cells = np.arange(start, start + n_sensors)
            p = data['p_stepdown'][family_names.index(f'map|{name}|{band}'), cells]
            values = X[:, cells].mean(0)
            limit = np.abs(values).max()
            ax = axes[b, c]
            mne.viz.plot_topomap(values, info, axes=ax, show=False, cmap='RdBu_r',
                                 vlim=(-limit, limit), mask=p <= DESIGN['alpha'],
                                 mask_params=dict(marker='o', markerfacecolor='k',
                                                  markeredgecolor='k', markersize=4))
            ax.set_title(f'{name}  {band}', fontsize=9)
    fig.suptitle('Mean-log power difference, 0.5-4.5 s; black: step-down max-|t|, '
                 'FWER .05 per map', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / 'sensor_maps.png', dpi=200)
    plt.close(fig)
    return out_dir / 'sensor_maps.png'
