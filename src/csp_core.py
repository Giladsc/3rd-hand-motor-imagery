#%%
"""
The pure machinery behind the CSP interpretability analysis (src/csp_interpret.py):
sensor-space patterns under +drct, sign alignment, and the metrics that say whether a
component is sensorimotor, lateralised or sitting on the montage's edge.

Pure (numpy + pyriemann), so tests/test_csp.py can load it straight off its path,
without the analysis stack.

WHY PATTERNS, NOT FILTERS. A CSP filter w says how to COMBINE channels to extract a
component; it is shaped as much by the noise it cancels as by the signal it keeps, so its
topography is not interpretable (Haufe et al. 2014). The pattern a - the component's
forward projection onto the scalp - is. MNE stores it as ``CSP.patterns_``.

PATTERNS UNDER +drct. The CSP is fitted on X' = M_r^-1/2 X, each recording r whitened by
its own reference M_r. A component s = w'^T X' projects onto X' as a' s, hence onto the
sensors as X = M_r^1/2 X' ~ (M_r^1/2 a') s. So its sensor pattern is recording-specific,
M_r^1/2 a'; ``sensor_patterns`` returns the trial-weighted mean over recordings.
"""

import numpy as np
from pyriemann.utils.base import sqrtm

# The montage's lateral / temporal edge: where muscle (temporalis) and eye-movement
# artifacts load, and where a sensorimotor component should NOT concentrate.
EDGE_CHANNELS = ('T7', 'T8', 'TP7', 'TP8', 'TP9', 'TP10', 'FC5', 'FC6', 'P7', 'P8')
# The stage-5 ROIs (tfr_stats), so CSP and the TFR statistics speak about the same scalp.
LEFT_ROI = ('FC5', 'FC3', 'C5', 'C3', 'CP5', 'CP3')
RIGHT_ROI = ('FC4', 'FC6', 'C4', 'C6', 'CP4', 'CP6')
MID_ROI = ('FC1', 'FC2', 'C1', 'Cz', 'C2', 'CP1', 'CPz', 'CP2')


def sensor_patterns(patterns_aligned, refs, weights):
    """
    ``(n_components, n_channels)`` sensor patterns from patterns fitted on drct-aligned
    data: for each recording M_r^1/2 a', averaged with weights (training trial counts).
    """
    patterns_aligned = np.atleast_2d(np.asarray(patterns_aligned, dtype=float))
    total = float(sum(weights[r] for r in refs))
    out = np.zeros_like(patterns_aligned)
    for r, reference in refs.items():
        out += weights[r] * (sqrtm(reference) @ patterns_aligned.T).T
    return out / total


def unit_norm(patterns):
    """Each row scaled to unit L2 norm (patterns have no natural scale)."""
    patterns = np.atleast_2d(np.asarray(patterns, dtype=float))
    norms = np.linalg.norm(patterns, axis=1, keepdims=True)
    return patterns / np.where(norms == 0, 1.0, norms)


def align_signs(patterns, template=None, n_iter=5):
    """
    Flip each row's sign so the rows agree: against ``template`` if given, else against
    their own mean, iterated from the first row (a pattern's sign is arbitrary).
    """
    p = unit_norm(patterns)
    if template is not None:
        t = np.asarray(template, dtype=float)
        return p * np.where(p @ t < 0, -1.0, 1.0)[:, None]
    t = p[0].copy()
    for _ in range(n_iter):
        p = p * np.where(p @ t < 0, -1.0, 1.0)[:, None]
        t = p.mean(axis=0)
    return p


def roi_energy_fraction(pattern, ch_names, roi):
    """Share of the pattern's energy (squared weights) on the channels in ``roi``."""
    pattern = np.asarray(pattern, dtype=float)
    mask = np.isin(np.asarray(ch_names), roi)
    total = float(np.sum(pattern ** 2))
    return float(np.sum(pattern[mask] ** 2) / total) if total else float('nan')


def lateralization_index(pattern, ch_names, left=LEFT_ROI, right=RIGHT_ROI):
    """(E_left - E_right) / (E_left + E_right) on squared weights: +1 = all left."""
    pattern = np.asarray(pattern, dtype=float)
    names = np.asarray(ch_names)
    e_left = float(np.sum(pattern[np.isin(names, left)] ** 2))
    e_right = float(np.sum(pattern[np.isin(names, right)] ** 2))
    return (e_left - e_right) / (e_left + e_right) if e_left + e_right else float('nan')


def class_profile(features, y, classes):
    """
    ``(means, favours)`` for log-variance features (trials x components): the per-class mean
    of each component, z-scored across the classes, and for each component the class with
    the LOWEST variance - the one it captures as ERD (power suppressed while imagining).
    """
    features = np.asarray(features, dtype=float)
    y = np.asarray(y)
    means = np.array([features[y == c].mean(axis=0) for c in classes])      # K x n_comp
    sd = means.std(axis=0, keepdims=True)
    z = (means - means.mean(axis=0, keepdims=True)) / np.where(sd == 0, 1.0, sd)
    favours = [classes[i] for i in np.argmin(means, axis=0)]
    return z, favours


def separation(features, y, a, b):
    """Per component, Cohen's d of the log-variance: (mean_a - mean_b) / pooled SD.
    Negative = lower variance (stronger ERD) for class a."""
    features = np.asarray(features, dtype=float)
    y = np.asarray(y)
    fa, fb = features[y == a], features[y == b]
    pooled = np.sqrt((fa.var(axis=0, ddof=1) * (len(fa) - 1) + fb.var(axis=0, ddof=1)
                      * (len(fb) - 1)) / (len(fa) + len(fb) - 2))
    return (fa.mean(axis=0) - fb.mean(axis=0)) / np.where(pooled == 0, 1.0, pooled)


def spatial_consistency(patterns):
    """Mean pairwise |correlation| between rows (one per subject): 1 = identical maps."""
    p = np.asarray(patterns, dtype=float)
    p = p - p.mean(axis=1, keepdims=True)
    p = unit_norm(p)
    c = np.abs(p @ p.T)
    n = len(p)
    return float((c.sum() - n) / (n * (n - 1))) if n > 1 else float('nan')
