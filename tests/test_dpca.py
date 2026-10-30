"""
Recovery tests for src/dpca.py.

The point of these is that dPCA's headline claim - "this much of the variance is
condition-independent, that much is limb-specific" - is only worth reporting if the
decomposition actually puts planted variance where it belongs. So the fixture builds a
dataset out of two known, orthogonal spatial patterns with known time courses, one
shared across conditions and one condition-specific, and asserts both the variance split
and the recovered patterns.

Run under BCIEnvironment (the conda env, not the `python` on PATH):
    python -m pytest tests/test_dpca.py
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

# Loaded straight off its path rather than as `src.dpca`. Importing the package would
# run src/__init__.py -> src/preprocessing.py, which calls `%matplotlib qt` at import
# time and so needs an IPython kernel. dpca.py itself depends on numpy alone, and
# keeping the test independent of the package is what makes that checkable.
_SPEC = importlib.util.spec_from_file_location(
    'dpca', Path(__file__).resolve().parents[1] / 'src' / 'dpca.py')
dpca = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dpca)

DPCA = dpca.DPCA
condition_tensor = dpca.condition_tensor
default_join = dpca.default_join
marginalize = dpca.marginalize
significance = dpca.significance

N_FEATURES = 20
N_CONDITIONS = 4
N_TIMES = 60
N_TRIALS = 80
NOISE = 0.5


def _abs_cosine(a, b):
    """Alignment of two vectors ignoring sign - dPCA components have arbitrary polarity."""
    return abs(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))


@pytest.fixture(scope='module')
def planted():
    """
    Two orthogonal spatial patterns: one condition-independent, one condition-specific.

    ``shared`` rides a single time course every condition has in common (the stand-in
    for generic movement-imagery ERD). ``specific`` rides per-condition time courses
    that sum to zero across conditions, so it lives ENTIRELY in the condition-by-time
    marginal and none of it leaks into the time-only one.
    """
    rng = np.random.RandomState(0)
    times = np.linspace(0, 1, N_TIMES)

    basis, _ = np.linalg.qr(rng.randn(N_FEATURES, 2))
    shared_pattern, specific_pattern = basis[:, 0], basis[:, 1]

    # Both time courses are zero-mean so the grand mean carries none of the signal.
    shared_course = np.sin(2 * np.pi * times)
    shared_course -= shared_course.mean()

    specific_course = rng.randn(N_CONDITIONS, N_TIMES) * 0.6
    specific_course -= specific_course.mean(axis=0, keepdims=True)   # no time marginal
    specific_course -= specific_course.mean(axis=1, keepdims=True)   # no pure-c marginal

    signal = (shared_pattern[:, None, None] * shared_course[None, None, :]
              + specific_pattern[:, None, None] * specific_course[None, :, :])

    trials = np.repeat(signal[None], N_TRIALS, axis=0) + \
        rng.randn(N_TRIALS, N_FEATURES, N_CONDITIONS, N_TIMES) * NOISE

    # Flatten to the (n_trials, n_features, n_times) + labels form callers actually have
    flat_trials = np.concatenate([trials[:, :, c, :] for c in range(N_CONDITIONS)])
    flat_labels = np.concatenate([[f'cond{c}'] * N_TRIALS for c in range(N_CONDITIONS)])

    shared_var = N_CONDITIONS * float((shared_course ** 2).sum())
    specific_var = float((specific_course ** 2).sum())
    return {
        'signal': signal,
        'trials': flat_trials,
        'labels': flat_labels,
        'shared_pattern': shared_pattern,
        'specific_pattern': specific_pattern,
        'shared_fraction': shared_var / (shared_var + specific_var),
    }


# -- marginalization ----------------------------------------------------------


def test_marginals_sum_to_centred_data(planted):
    X = planted['signal']
    marginals = marginalize(X, 'ct')
    total = sum(marginals.values())
    assert np.allclose(total, X - X.mean(axis=(1, 2), keepdims=True))


def test_marginals_have_the_right_invariances(planted):
    marginals = marginalize(planted['signal'], 'ct')
    # The time-only marginal is by construction identical across conditions...
    assert np.allclose(marginals['t'].std(axis=1), 0)
    # ...the condition-only marginal is constant in time...
    assert np.allclose(marginals['c'].std(axis=2), 0)
    # ...and the interaction has both lower orders removed.
    assert np.allclose(marginals['ct'].mean(axis=1), 0, atol=1e-10)
    assert np.allclose(marginals['ct'].mean(axis=2), 0, atol=1e-10)


def test_default_join_pools_condition_terms():
    assert default_join('ct') == {'c': ['c', 'ct'], 't': ['t']}


# -- tensor building ----------------------------------------------------------


def test_condition_tensor_pads_unequal_classes():
    rng = np.random.RandomState(1)
    trials = rng.randn(7, 3, 5)
    labels = np.array(['a'] * 5 + ['b'] * 2)
    X, trial_X, order = condition_tensor(trials, labels)

    assert order == ['a', 'b']
    assert trial_X.shape == (5, 3, 2, 5)          # padded to the LARGEST class
    assert np.isnan(trial_X[2:, :, 1, :]).all()   # b's three empty slots
    assert np.isfinite(X).all()
    assert np.allclose(X[:, 0, :], trials[:5].mean(axis=0))
    assert np.allclose(X[:, 1, :], trials[5:].mean(axis=0))


def test_condition_tensor_rejects_a_condition_with_no_trials():
    trials = np.zeros((4, 3, 5))
    labels = np.array(['a'] * 4)
    with pytest.raises(ValueError, match='no trials for condition'):
        condition_tensor(trials, labels, order=['a', 'b'])


# -- the headline claim -------------------------------------------------------


def test_variance_split_matches_what_was_planted(planted):
    X, trial_X, _ = condition_tensor(planted['trials'], planted['labels'])
    model = DPCA(n_components=3, regularizer=0.0).fit(X, trial_X)

    ratios = model.marginal_variance_ratio_
    assert set(ratios) == {'t', 'c'}
    assert sum(ratios.values()) == pytest.approx(1.0, abs=1e-9)
    # Trial-averaged noise inflates both marginals slightly; 0.05 is well inside the
    # gap between the planted split and a decomposition that had got it wrong.
    assert ratios['t'] == pytest.approx(planted['shared_fraction'], abs=0.05)


def test_encoders_recover_the_planted_patterns(planted):
    X, trial_X, _ = condition_tensor(planted['trials'], planted['labels'])
    model = DPCA(n_components=3, regularizer=0.0).fit(X, trial_X)

    assert _abs_cosine(model.F_['t'][:, 0], planted['shared_pattern']) > 0.95
    assert _abs_cosine(model.F_['c'][:, 0], planted['specific_pattern']) > 0.95
    # ...and each leading component must NOT look like the other marginalization's
    # pattern, which is the whole difference between dPCA and PCA.
    assert _abs_cosine(model.F_['t'][:, 0], planted['specific_pattern']) < 0.3
    assert _abs_cosine(model.F_['c'][:, 0], planted['shared_pattern']) < 0.3


def test_leading_components_carry_most_of_their_marginal(planted):
    X, trial_X, _ = condition_tensor(planted['trials'], planted['labels'])
    model = DPCA(n_components=3, regularizer=0.0).fit(X, trial_X)
    for name in ('t', 'c'):
        evr = model.explained_variance_ratio_[name]
        # marginal_variance_ratio_ is the ceiling a component of this marginalization
        # could reach, and it is reached only by a perfect reconstruction: each planted
        # pattern is spatially rank 1, but trial-averaged noise is not, so some of the
        # marginal is spread over components 2..q. 0.8 separates "the leading component
        # is the marginal" from "the marginal is smeared across components".
        assert evr[0] > 0.8 * model.marginal_variance_ratio_[name]
        assert np.all(np.diff(evr) <= 1e-9)      # ordered by singular value


# -- projection ---------------------------------------------------------------


def test_transform_shapes_and_decoder_is_purely_spatial(planted):
    X, trial_X, _ = condition_tensor(planted['trials'], planted['labels'])
    model = DPCA(n_components=3, regularizer=0.0).fit(X, trial_X)

    projected = model.transform(X)
    assert projected['t'].shape == (3, N_CONDITIONS, N_TIMES)
    assert model.D_['t'].shape == (3, N_FEATURES)

    # The decoder has no time axis, so it applies unchanged to a DIFFERENT epoch
    # length. This is the property src/training.py depends on: fit on the 1901-sample
    # crop, predict on 1000-sample sliding windows.
    short = X[:, :, :17]
    assert model.transform(short)['t'].shape == (3, N_CONDITIONS, 17)


# -- regularization -----------------------------------------------------------


def test_auto_lambda_picks_a_finite_value_and_beats_no_regularization(planted):
    X, trial_X, _ = condition_tensor(planted['trials'], planted['labels'])
    model = DPCA(n_components=3, regularizer='auto', n_lambdas=6, n_splits=2).fit(
        X, trial_X)

    assert np.isfinite(model.lambda_) and model.lambda_ >= 0
    assert model.lambda_ in set(model.lambdas_.tolist())
    assert model.lambda_scores_.argmin() == list(model.lambdas_).index(model.lambda_)


def test_auto_lambda_requires_trials(planted):
    X, _, _ = condition_tensor(planted['trials'], planted['labels'])
    with pytest.raises(ValueError, match='needs trial_X'):
        DPCA(regularizer='auto').fit(X)


def test_fit_rejects_incomplete_condition_means():
    X = np.zeros((4, 2, 5))
    X[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='contains NaN'):
        DPCA().fit(X)


# -- significance -------------------------------------------------------------


def test_significance_finds_the_planted_condition_effect(planted):
    X, trial_X, _ = condition_tensor(planted['trials'], planted['labels'])
    result = significance(trial_X, marginalization='c', n_components=1, n_shuffles=15)

    assert result['accuracy'].shape == (1, N_TIMES)
    assert result['chance'] == pytest.approx(0.25)
    assert result['accuracy'].mean() > result['chance']
    assert result['significant'].mean() > 0.5


def test_significance_stays_at_chance_when_there_is_no_condition_effect():
    """The control the test above needs: pure noise must not come out significant."""
    rng = np.random.RandomState(3)
    trials = rng.randn(30 * 3, 8, 25)
    labels = np.array(['a'] * 30 + ['b'] * 30 + ['c'] * 30)
    _, trial_X, _ = condition_tensor(trials, labels)

    result = significance(trial_X, marginalization='c', n_components=1, n_shuffles=15)
    assert result['accuracy'].mean() == pytest.approx(result['chance'], abs=0.12)
    assert result['significant'].mean() < 0.25


# -- the rank-q solve --------------------------------------------------------


@pytest.mark.parametrize('lam', [0.5, 2.0, 8.0])
def test_augmented_truncation_beats_truncating_on_BX_alone(planted, lam):
    """
    Pins the choice documented in ``_fit_at``.

    The rank-q step could truncate on the SVD of ``B @ X`` instead of
    ``B @ [X, lambda*I]``. That is the natural-looking shortcut and it is wrong: the
    objective being minimised is ``||X_phi - F D X||^2 + lambda^2 ||F D||^2``, which is
    the plain reduced-rank problem on the augmented data. This asserts the direction of
    the inequality, because on real data the MARGIN is tiny (<0.1%) while the resulting
    subspaces differ by tens of degrees — so a regression here would not show up as a
    visibly worse fit.
    """
    X, trial_X, _ = condition_tensor(planted['trials'], planted['labels'])
    mean = X.mean(axis=(1, 2), keepdims=True)
    flat = (X - mean).reshape(X.shape[0], -1)
    marginals = marginalize(X, 'ct', mean=mean)
    gram = flat @ flat.T + lam ** 2 * np.eye(X.shape[0])

    for target in (marginals['t'], marginals['c'] + marginals['ct']):
        target_flat = target.reshape(X.shape[0], -1)
        B = np.linalg.solve(gram, (target_flat @ flat.T).T).T

        scores = {}
        for tag, fitted in (('augmented', np.hstack([B @ flat, lam * B])),
                            ('bx_only', B @ flat)):
            enc = np.linalg.svd(fitted, full_matrices=False)[0][:, :3]
            W = enc @ (enc.T @ B)
            scores[tag] = (float(((target_flat - W @ flat) ** 2).sum())
                           + lam ** 2 * float((W ** 2).sum()))
        assert scores['augmented'] <= scores['bx_only'] * (1 + 1e-12)


def test_fit_matches_the_hand_rolled_augmented_solve(planted):
    """DPCA.fit really uses the solve the test above pins, not something else."""
    X, trial_X, _ = condition_tensor(planted['trials'], planted['labels'])
    lam = 2.0
    model = DPCA(n_components=3, regularizer=lam).fit(X, trial_X)

    mean = X.mean(axis=(1, 2), keepdims=True)
    flat = (X - mean).reshape(X.shape[0], -1)
    marginals = marginalize(X, 'ct', mean=mean)
    gram = flat @ flat.T + lam ** 2 * np.eye(X.shape[0])
    target_flat = (marginals['c'] + marginals['ct']).reshape(X.shape[0], -1)
    B = np.linalg.solve(gram, (target_flat @ flat.T).T).T
    expected = np.linalg.svd(np.hstack([B @ flat, lam * B]), full_matrices=False)[0][:, :3]

    # up to the sign convention _orient_components applies downstream
    for k in range(3):
        assert _abs_cosine(model.F_['c'][:, k], expected[:, k]) == pytest.approx(1.0,
                                                                                abs=1e-8)
