"""
Tests for src/sensor_maps.py: the exact pass against brute force and MNE, the family
scopes, the degenerate rules, family-wise error control, BH, and the cell layout.

    python -m pytest tests/test_sensor_maps.py -q

The module is loaded off its path: its statistics need only numpy.
"""
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / 'src' / 'sensor_maps.py'
_spec = importlib.util.spec_from_file_location('sensor_maps', SRC)
sm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sm)


def corr_data(rng, n, m, rho=0.6, df=None):
    L = np.linalg.cholesky(rho * np.ones((m, m)) + (1 - rho) * np.eye(m))
    Z = rng.standard_t(df, size=(n, m)) if df else rng.normal(size=(n, m))
    return Z @ L.T


def all_abs_t(X):
    """|t| under every one of the 2**n sign vectors, mirror images included."""
    n = X.shape[0]
    rows = []
    for s in itertools.product([1.0, -1.0], repeat=n):
        Y = np.array(s)[:, None] * X
        rows.append(np.abs(Y.mean(0) / (Y.std(0, ddof=1) / np.sqrt(n))))
    return np.array(rows)


def brute(X):
    """(per-cell p, single-step p, step-down p) by full enumeration, written plainly."""
    t, _ = sm.observed_t(X)
    A = all_abs_t(X)
    thr = np.abs(t) * (1 - 1e-10)
    per_cell = (A >= thr).mean(0)
    single = np.array([(A.max(1) >= thr[j]).mean() for j in range(len(t))])
    order = np.argsort(-np.abs(t), kind='stable')
    step = np.empty(len(t))
    running = 0.0
    for rank, j in enumerate(order):
        p = (A[:, order[rank:]].max(1) >= thr[j]).mean()
        running = max(running, p)
        step[j] = running
    return per_cell, single, step


# ---------------------------------------------------------------- against references
def test_exact_pass_matches_full_enumeration():
    """Half the sign vectors with participant 0 fixed give the full 2**n answer."""
    rng = np.random.default_rng(0)
    X = corr_data(rng, 9, 6) + np.array([1.2, 0, 0, -0.8, 0, 0.3])
    res = sm.exact_pass(X, {'all': np.arange(6)}, block=37)
    per_cell, single, step = brute(X)
    assert res['n_patterns'] == 2 ** 8
    assert np.allclose(res['p_unadjusted'], per_cell)
    assert np.allclose(res['families']['all']['p_singlestep'], single)
    assert np.allclose(res['families']['all']['p_stepdown'], step)


def test_stepdown_is_monotone_and_never_above_singlestep():
    rng = np.random.default_rng(1)
    for _ in range(5):
        X = corr_data(rng, 10, 12) + rng.choice([0, 0, 1.0, -1.0], size=12)
        fam = sm.exact_pass(X, {'all': np.arange(12)}, block=100)['families']['all']
        t, _ = sm.observed_t(X)
        order = np.argsort(-np.abs(t), kind='stable')
        assert np.all(np.diff(fam['p_stepdown'][order]) >= -1e-15)
        assert np.all(fam['p_stepdown'] <= fam['p_singlestep'] + 1e-15)


def test_matches_mne_exact_permutation_t_test():
    """MNE 1.6.1 enumerates exactly when n_permutations = 2**(n-1); its p is the single-step max."""
    from mne.stats import permutation_t_test
    rng = np.random.default_rng(2)
    X = corr_data(rng, 12, 8) + np.array([1.0, 0, 0, 0, -0.7, 0, 0, 0])
    _, p_mne, H0 = permutation_t_test(X, n_permutations=2 ** 11, tail=0, verbose=False)
    assert H0.size == 2 ** 11
    ours = sm.exact_pass(X, {'all': np.arange(8)})['families']['all']['p_singlestep']
    assert np.allclose(ours, p_mne, rtol=0, atol=1e-12)


def test_a_family_is_tested_as_if_alone_and_blocks_do_not_matter():
    rng = np.random.default_rng(3)
    X = corr_data(rng, 10, 25) + np.r_[np.full(5, 1.0), np.zeros(20)]
    half = np.arange(12)
    both = sm.exact_pass(X, {'all': np.arange(25), 'half': half}, block=64)
    alone = sm.exact_pass(X[:, half], {'all': np.arange(12)}, block=2048)
    assert np.allclose(both['families']['half']['p_stepdown'][half],
                       alone['families']['all']['p_stepdown'])
    assert np.isnan(both['families']['half']['p_stepdown'][12:]).all()
    again = sm.exact_pass(X, {'all': np.arange(25)}, block=1000)
    assert np.array_equal(again['families']['all']['p_stepdown'],
                          both['families']['all']['p_stepdown'])


# ---------------------------------------------------------------- degenerate rules
def test_degenerate_rules():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(8, 3))
    X[:, 1] = 0.0
    t, all_zero = sm.observed_t(X)
    assert t[1] == 0 and all_zero[1]
    fam = sm.exact_pass(X, {'all': np.arange(3)})['families']['all']
    assert fam['p_stepdown'][1] == 1.0 and fam['p_singlestep'][1] == 1.0
    X[:, 1] = 0.37
    with pytest.raises(sm.DegenerateCellError):
        sm.observed_t(X)
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        sm.observed_t(X)


def test_permuted_zero_spread_counts_as_infinite():
    """Equal magnitudes: the all-same-sign image has zero spread and a non-zero mean."""
    X = np.array([[1.0], [-1.0], [1.0], [1.0], [-1.0], [1.0]])
    signs = np.array([[1, -1, 1, 1, -1, 1.0], [1, 1, 1, 1, 1, 1.0]])
    at = sm.permuted_abs_t(signs, X, (X ** 2).sum(0))
    assert np.isinf(at[0, 0]) and np.isfinite(at[1, 0])
    p = sm.exact_pass(X, {'all': [0]})['families']['all']['p_singlestep'][0]
    assert p >= 1 / 2 ** 5


# ---------------------------------------------------------------- error control (exact, N = 12)
@pytest.mark.parametrize('df', [None, 5])
def test_family_wise_error_under_the_global_null(df):
    rng = np.random.default_rng(10 if df is None else 11)
    n_sim, rejected = 300, 0
    for _ in range(n_sim):
        X = corr_data(rng, 12, 30, rho=0.5, df=df)
        p = sm.exact_pass(X, {'all': np.arange(30)})['families']['all']['p_stepdown']
        rejected += (p <= 0.05).any()
    # a true rate of .05 exceeds .09 in 300 runs with probability < .005
    assert rejected / n_sim <= 0.09, rejected / n_sim


def test_strong_control_with_effects_next_to_null_cells():
    """Cells 0-4 carry large effects; the error rate is counted over cells 5-29 only."""
    rng = np.random.default_rng(12)
    n_sim, false_rejections, found = 300, 0, 0
    mu = np.r_[np.full(5, 1.5), np.zeros(25)]
    for _ in range(n_sim):
        X = corr_data(rng, 12, 30, rho=0.6) + mu
        p = sm.exact_pass(X, {'all': np.arange(30)})['families']['all']['p_stepdown']
        false_rejections += (p[5:] <= 0.05).any()
        found += (p[:5] <= 0.05).sum()
    assert false_rejections / n_sim <= 0.09, false_rejections / n_sim
    assert found / (5 * n_sim) > 0.5


def test_planted_effects_are_found_with_their_sign():
    rng = np.random.default_rng(13)
    X = corr_data(rng, 16, 20, rho=0.3)
    X[:, 3] += 2.0
    X[:, 9] -= 2.0
    res = sm.exact_pass(X, {'all': np.arange(20)})
    p = res['families']['all']['p_stepdown']
    assert p[3] <= 0.05 and res['t'][3] > 0
    assert p[9] <= 0.05 and res['t'][9] < 0


def test_bh_matches_scipy():
    from scipy.stats import false_discovery_control
    rng = np.random.default_rng(21)
    p = np.concatenate([rng.uniform(size=200), rng.uniform(0, 1e-3, size=20)])
    adjusted, rejected = sm.bh(p, 0.05)
    assert np.allclose(adjusted, false_discovery_control(p, method='bh'))
    assert np.array_equal(rejected, adjusted <= 0.05)


# ---------------------------------------------------------------- layout
def test_families_follow_the_contrast_band_sensor_layout():
    fam = sm.map_families(['A-B', 'C-D'], ['Mu', 'Beta'], 3)
    assert fam['all'].tolist() == list(range(12))
    assert fam['contrast|C-D'].tolist() == list(range(6, 12))
    assert fam['map|A-B|Beta'].tolist() == [3, 4, 5]
    assert fam['map|C-D|Mu'].tolist() == [6, 7, 8]


def test_contrast_cells_average_band_edges_inclusive():
    """Q is built so each value names its condition and frequency; the cells must match."""
    freqs = np.arange(4.0, 35.0)
    n, n_ch = 2, 3
    Q = np.zeros((n, len(sm.CONDITIONS), n_ch, len(freqs)))
    for c in range(len(sm.CONDITIONS)):
        Q[:, c] = (c + 1) * 100 + freqs[None, None, :]
    X = sm.contrast_cells(Q, freqs)
    assert X.shape == (n, len(sm.DESIGN['contrasts']) * len(sm.DESIGN['bands']) * n_ch)
    # first contrast is RightHand - LeftHand: (2 - 3) * 100 at every frequency and sensor
    assert np.allclose(X[:, :2 * n_ch], -100.0)
    # band edges are inclusive: a frequency-only Q gives the band's mean frequency
    Qf = np.broadcast_to(freqs, Q.shape).copy()
    Qf[:, sm.CONDITIONS.index('LeftHand')] = 0.0
    Xf = sm.contrast_cells(Qf, freqs)
    assert np.allclose(Xf[:, :n_ch], np.mean(np.arange(8, 14)))      # Mu 8-13 Hz
    assert np.allclose(Xf[:, n_ch:2 * n_ch], np.mean(np.arange(13, 31)))   # Beta 13-30 Hz
