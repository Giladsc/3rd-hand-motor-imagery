"""
Tests for src/csp_core.py - the pattern maths the CSP interpretability analysis rests on.

  * BACK-PROJECTION UNDER +drct. A source planted with a known scalp pattern, recorded
    through a recording-specific linear transform and then drct-whitened, must come back
    as that recording's true sensor pattern once the CSP pattern is mapped with M^1/2.
  * PATTERN METRICS on hand-made patterns: ROI energy share, lateralization index, sign
    alignment, spatial consistency.
  * CLASS PROFILE on synthetic ERD data: the class whose variance drops is the one a
    component 'favours'.

Run under BCIEnvironment:
    python -m pytest tests/test_csp.py -q
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from mne.decoding import CSP
from pyriemann.utils.base import invsqrtm, sqrtm

_SPEC = importlib.util.spec_from_file_location(
    'csp_core', Path(__file__).resolve().parents[1] / 'src' / 'csp_core.py')
cc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cc)

CH = ['C3', 'C4', 'Cz', 'FC5', 'T7', 'CP1']


def _spd(n, seed):
    a = np.random.default_rng(seed).standard_normal((n, n))
    return a @ a.T + n * np.eye(n)


def _planted(n_trials=120, n_ch=6, seed=0):
    """Two classes; one source whose variance drops in class 1 (ERD), with pattern `a`."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n_ch)
    y = np.repeat([0, 1], n_trials // 2)
    X = rng.standard_normal((n_trials, n_ch, 300)) * 0.3
    amp = np.where(y == 0, 3.0, 0.5)
    X += a[None, :, None] * (amp[:, None, None] * rng.standard_normal((n_trials, 1, 300)))
    return X, y, a


def test_back_projection_recovers_the_recording_pattern():
    X, y, a = _planted()
    B = sqrtm(_spd(6, 1))                         # the recording's own linear transform
    Xr = np.einsum('ij,njt->nit', B, X)           # what the amplifier records
    M = _spd(6, 2)                                # any SPD reference
    Xw = np.einsum('ij,njt->nit', invsqrtm(M), Xr)
    csp = CSP(n_components=2, reg=None, log=True, norm_trace=False).fit(Xw, y)
    back = cc.sensor_patterns(csp.patterns_[:2], {'r': M}, {'r': 1})
    truth = B @ a                                 # the source's pattern in THIS recording
    best = max(abs(np.corrcoef(row, truth)[0, 1]) for row in back)
    assert best > 0.99


def test_sensor_patterns_is_the_weighted_mean_over_recordings():
    p = np.random.default_rng(0).standard_normal((3, 6))
    M1, M2 = _spd(6, 3), _spd(6, 4)
    got = cc.sensor_patterns(p, {'a': M1, 'b': M2}, {'a': 30, 'b': 10})
    want = (30 * (sqrtm(M1) @ p.T).T + 10 * (sqrtm(M2) @ p.T).T) / 40
    np.testing.assert_allclose(got, want)


def test_roi_fraction_and_lateralization():
    p = np.array([2.0, 0.0, 0.0, 1.0, 0.0, 0.0])          # C3 and FC5: all left
    assert cc.roi_energy_fraction(p, CH, ('T7', 'FC5')) == pytest.approx(1 / 5)
    assert cc.lateralization_index(p, CH, left=('C3', 'FC5'), right=('C4',)) == 1.0
    q = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])          # C4 only
    assert cc.lateralization_index(q, CH, left=('C3',), right=('C4',)) == -1.0
    assert np.isnan(cc.lateralization_index(np.zeros(6), CH, left=('C3',), right=('C4',)))


def test_align_signs_makes_rows_agree():
    base = np.array([1.0, 2.0, -1.0, 0.5, 0.0, 0.3])
    rows = np.array([base, -base * 2, base * 0.5 + 0.01])
    aligned = cc.align_signs(rows)
    assert (aligned @ aligned[0] > 0).all()
    assert np.allclose(np.linalg.norm(aligned, axis=1), 1.0)
    flipped = cc.align_signs(rows, template=-base)
    assert (flipped @ -base > 0).all()


def test_spatial_consistency_bounds():
    base = np.array([1.0, 2.0, -1.0, 0.5, 0.0, 0.3])
    assert cc.spatial_consistency(np.array([base, -3 * base])) == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    assert cc.spatial_consistency(rng.standard_normal((40, 6))) < 0.6


def test_class_profile_names_the_erd_class():
    X, y, _ = _planted()
    csp = CSP(n_components=2, reg=None, log=True, norm_trace=False).fit(X, y)
    feats = csp.transform(X)
    z, favours = cc.class_profile(feats, np.where(y == 0, 'rest', 'imagery'),
                                  ['rest', 'imagery'])
    d = cc.separation(feats, np.where(y == 0, 'rest', 'imagery'), 'imagery', 'rest')
    strongest = int(np.argmax(np.abs(d)))
    # the planted source loses variance in 'imagery': the component carrying it favours it
    assert favours[strongest] == 'imagery' and d[strongest] < 0
    assert z.shape == (2, 2)
