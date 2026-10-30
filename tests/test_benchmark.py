"""
Tests for src/benchmark_core.py - the rules the classifier benchmark's validity rests on.

What is pinned, and why each matters:

  * FOLDS. One assignment per subject, restricted per task. A trial must keep its fold
    in every task (so cross-task and cross-method differences are paired), train and
    test must never share a trial, and every trial must be tested exactly n_repeats
    times. The imagery-vs-rest tasks must share their FixatedRest trials fold for fold.
  * +drct IS LEAK-FREE. The per-recording references come from the TRAINING rows
    only: perturbing the test trials, however violently, must not move a single
    reference or a single aligned training trial.
  * +drct IS CORRECT. Signal-level whitening equals covariance-level recentering for a
    sample covariance, and each recording's aligned training trials sit at the identity.
  * THE INNER SEARCH SEES ONLY THE TRAINING FOLD, checked with an estimator that
    records every row it is ever fitted on.
  * METRICS AND PAIRED STATISTICS on hand-computed cases, including a class that is
    never predicted.

Run under BCIEnvironment (the conda env, not the `python` on PATH):
    python -m pytest tests/test_benchmark.py -q
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Loaded straight off its path: importing `src.benchmark_core` would run
# src/__init__.py, which star-imports modules that call `%matplotlib qt` at import time.
_SPEC = importlib.util.spec_from_file_location(
    'benchmark_core', Path(__file__).resolve().parents[1] / 'src' / 'benchmark_core.py')
bc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bc)

N_REPEATS = 2


def _labels(counts=(45, 45, 45, 30), seed=0):
    """A shuffled label vector with the paradigm's class sizes (LH, RH, MH, FR)."""
    y = np.concatenate([[c] * n for c, n in zip(bc.CLASS_ORDER, counts)])
    return np.random.default_rng(seed).permutation(y)


def _recordings(n, n_recordings=3):
    """Contiguous recording blocks, as the concatenated epochs carry them."""
    return np.array([f'S_MI{1 + i * n_recordings // n}.xdf' for i in range(n)])


# -- folds ---------------------------------------------------------------------

def test_fold_assignment_does_not_depend_on_how_labels_are_spelled():
    """The runner stratifies on event codes, the stored runs did too; strings must agree."""
    y = _labels()
    codes = np.array([{'LeftHand': 8, 'RightHand': 7, 'MiddleHand': 33,
                       'FixatedRest': 1}[c] for c in y])
    for (tr_a, te_a), (tr_b, te_b) in zip(bc.fold_assignment(y), bc.fold_assignment(codes)):
        assert np.array_equal(tr_a, tr_b) and np.array_equal(te_a, te_b)


@pytest.mark.parametrize('task', [t for t in bc.TASKS if bc.TASK_FAMILY[t] != 'idle'])
def test_restricted_folds_are_a_valid_evaluation_of_every_task(task):
    y = _labels()
    folds = bc.fold_assignment(y, n_repeats=N_REPEATS)
    keep = np.isin(y, bc.TASKS[task])
    restricted = bc.restrict_folds(folds, keep)
    bc.assert_folds(restricted, y, bc.TASKS[task], N_REPEATS, keep=keep)
    # membership is inherited from the four-class assignment, never redrawn
    for (tr4, te4), (tr, te) in zip(folds, restricted):
        assert set(te) <= set(te4) and set(tr) <= set(tr4)
        assert set(te) == set(te4) & set(np.flatnonzero(keep))


def test_imagery_vs_rest_tasks_share_their_rest_trials_fold_for_fold():
    y = _labels(counts=(48, 45, 49, 32))
    matched = bc.match_imagery_counts(y, _recordings(len(y)))
    folds = bc.fold_assignment(y, n_repeats=N_REPEATS)
    rest_rows = {}
    for task in ('LH_vs_FR', 'RH_vs_FR', 'MH_vs_FR'):
        keep = np.isin(y, bc.TASKS[task]) & matched
        rest_rows[task] = [tuple(te[y[te] == bc.REST])
                           for _, te in bc.restrict_folds(folds, keep)]
    assert rest_rows['LH_vs_FR'] == rest_rows['RH_vs_FR'] == rest_rows['MH_vs_FR']


def test_assert_folds_catches_overlap_and_double_testing():
    y = _labels()
    folds = bc.fold_assignment(y, n_repeats=N_REPEATS)
    tr, te = folds[0]
    leaky = [(np.concatenate([tr, te[:1]]), te)] + folds[1:]
    with pytest.raises(AssertionError, match='share rows'):
        bc.assert_folds(leaky, y, bc.CLASS_ORDER, N_REPEATS)
    with pytest.raises(AssertionError, match='tested'):
        bc.assert_folds(folds + folds[:1], y, bc.CLASS_ORDER, N_REPEATS)


# -- matched subsampling -------------------------------------------------------

def test_matching_trims_only_the_larger_imagery_classes_deterministically():
    y = _labels(counts=(48, 45, 49, 32))
    rec = _recordings(len(y))
    keep = bc.match_imagery_counts(y, rec, seed=22)
    assert np.array_equal(keep, bc.match_imagery_counts(y, rec, seed=22))
    kept = pd.Series(y[keep]).value_counts()
    assert kept['LeftHand'] == kept['RightHand'] == kept['MiddleHand'] == 45
    assert kept['FixatedRest'] == 32                 # the rest class is never touched
    assert keep[y == 'RightHand'].all()              # already at the target


def test_matching_is_a_no_op_when_counts_are_equal():
    y = _labels()
    assert bc.match_imagery_counts(y, _recordings(len(y))).all()


# -- imagery vs Idle -------------------------------------------------------------

def _labels5(counts=(48, 45, 49, 32, 170), seed=0):
    """A five-class cache's labels: the four classes plus the inter-trial Rest epochs."""
    classes = bc.CLASS_ORDER + ('Rest',)
    y = np.concatenate([[c] * n for c, n in zip(classes, counts)])
    return np.random.default_rng(seed).permutation(y)


def _idle_keep(y, task, matched, idle):
    labels = bc.task_labels(y, task)
    keep = np.isin(labels, bc.TASKS[task]) & matched & ((labels != bc.IDLE) | idle)
    return labels, keep


def test_task_labels_merge_the_rest_conditions_only_for_idle_tasks():
    y = np.array(['LeftHand', 'FixatedRest', 'Rest', 'MiddleHand'])
    assert list(bc.task_labels(y, 'MH_vs_Idle')) == ['LeftHand', 'Idle', 'Idle',
                                                     'MiddleHand']
    for task in ('4class', 'MH_vs_FR', 'LH_vs_RH'):
        assert list(bc.task_labels(y, task)) == list(y)


def test_idle_is_one_balanced_draw_shared_by_the_three_idle_tasks():
    y = _labels5()
    matched = bc.match_imagery_counts(y, _recordings(len(y)))
    idle = bc.idle_selection(y, matched, seed=22)
    assert np.array_equal(idle, bc.idle_selection(y, matched, seed=22))
    assert idle.sum() == 45                                  # the matched imagery count
    assert np.isin(y[idle], bc.IDLE_SOURCES).all()
    kept_idle = []
    for task in ('LH_vs_Idle', 'RH_vs_Idle', 'MH_vs_Idle'):
        labels, keep = _idle_keep(y, task, matched, idle)
        counts = pd.Series(labels[keep]).value_counts()
        assert counts['Idle'] == 45 and counts.drop('Idle').iloc[0] == 45
        kept_idle.append(tuple(np.flatnonzero(keep & (labels == bc.IDLE))))
    assert kept_idle[0] == kept_idle[1] == kept_idle[2]


def test_idle_selection_keeps_a_small_pool_whole():
    y = _labels5(counts=(45, 45, 45, 10, 20))
    idle = bc.idle_selection(y, np.ones(len(y), dtype=bool))
    assert idle.sum() == 30 and np.isin(y[idle], bc.IDLE_SOURCES).all()


@pytest.mark.parametrize('task', ['LH_vs_Idle', 'RH_vs_Idle', 'MH_vs_Idle'])
def test_idle_tasks_restrict_the_five_class_folds_validly(task):
    y = _labels5()
    matched = bc.match_imagery_counts(y, _recordings(len(y)))
    idle = bc.idle_selection(y, matched)
    labels, keep = _idle_keep(y, task, matched, idle)
    folds = bc.fold_assignment(y, n_repeats=N_REPEATS)
    restricted = bc.restrict_folds(folds, keep)
    bc.assert_folds(restricted, labels, bc.TASKS[task], N_REPEATS, keep=keep)


# -- +drct ---------------------------------------------------------------------

def _drifting_trials(n_per_rec=30, n_ch=4, n_times=300, n_recordings=3, seed=1):
    """Trials whose spatial covariance differs by recording - the drift +drct removes."""
    rng = np.random.default_rng(seed)
    X, rec = [], []
    for r in range(n_recordings):
        mixing = np.eye(n_ch) + 0.6 * rng.standard_normal((n_ch, n_ch))
        X.append(np.einsum('ij,njt->nit', mixing,
                           rng.standard_normal((n_per_rec, n_ch, n_times))))
        rec += [f'rec{r}'] * n_per_rec
    return np.concatenate(X), np.array(rec)


def test_drct_references_ignore_the_test_trials_entirely():
    X, rec = _drifting_trials()
    train = np.flatnonzero(np.arange(len(X)) % 5 != 0)
    test = np.setdiff1d(np.arange(len(X)), train)

    refs, _ = bc.recording_references(bc.trial_covariances(X), rec, train)
    aligned = bc.align_by_recording(X, rec, refs)

    corrupted = X.copy()
    corrupted[test] = 1e3 * np.random.default_rng(9).standard_normal(corrupted[test].shape)
    refs_c, _ = bc.recording_references(bc.trial_covariances(corrupted), rec, train)
    aligned_c = bc.align_by_recording(corrupted, rec, refs_c)

    for r in refs:
        assert np.array_equal(refs[r], refs_c[r])
    assert np.array_equal(aligned[train], aligned_c[train])


def test_drct_signal_whitening_equals_covariance_recentering():
    X, rec = _drifting_trials()
    train = np.arange(len(X))
    covs = bc.trial_covariances(X, estimator='scm')
    refs, _ = bc.recording_references(covs, rec, train)
    aligned = bc.align_by_recording(X, rec, refs)
    from pyriemann.utils.base import invsqrtm
    from pyriemann.utils.mean import mean_riemann
    for r, reference in refs.items():
        rows = rec == r
        W = invsqrtm(reference)
        expected = np.einsum('ij,njk,lk->nil', W, covs[rows], W)
        assert np.allclose(bc.trial_covariances(aligned[rows], estimator='scm'), expected)
        # each recording's (training) trials now have the identity as their mean
        assert np.allclose(mean_riemann(expected), np.eye(X.shape[1]), atol=1e-6)


def test_drct_falls_back_to_the_pooled_mean_for_a_thin_recording():
    X, rec = _drifting_trials()
    train = np.flatnonzero((rec != 'rec2') | (np.arange(len(X)) % 10 == 0))  # 3 from rec2
    refs, log = bc.recording_references(bc.trial_covariances(X), rec, train, min_trials=10)
    assert isinstance(log['rec2'], str) and log['rec2'].startswith('pooled')
    assert log['rec0'] == 30 and log['rec1'] == 30
    assert not np.allclose(refs['rec2'], refs['rec0'])


# -- the inner search ----------------------------------------------------------

class _Recorder(BaseEstimator, TransformerMixin):
    """Remembers the row ids (column 0) of every array it is fitted on."""
    seen = []

    def fit(self, X, y=None):
        _Recorder.seen.append(set(np.asarray(X)[:, 0].astype(int)))
        return self

    def transform(self, X):
        return np.asarray(X)[:, 1:]


def test_inner_search_never_sees_the_outer_test_rows():
    rng = np.random.default_rng(3)
    n = 120
    y = np.repeat(['a', 'b', 'c'], n // 3)
    features = rng.standard_normal((n, 5)) + (y == 'a')[:, None]
    X = np.column_stack([np.arange(n), features])
    outer_train = np.flatnonzero(np.arange(n) % 4 != 0)

    _Recorder.seen = []
    estimator = Pipeline([('rec', _Recorder()), ('scaler', StandardScaler()),
                          ('lr', LogisticRegression(max_iter=500))])
    model, best = bc.fit_with_inner_search(estimator, X[outer_train], y[outer_train],
                                           {'lr__C': [0.1, 1.0]}, inner_splits=3)
    allowed = set(outer_train)
    assert _Recorder.seen and all(ids <= allowed for ids in _Recorder.seen)
    assert len({len(ids) for ids in _Recorder.seen}) > 1   # the inner folds really ran
    assert best['lr__C'] in (0.1, 1.0)
    assert set(model.predict(X[:5])) <= {'a', 'b', 'c'}


def test_hoisting_lifts_only_known_stateless_heads():
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    tangent = Pipeline([('cov', Covariances()), ('ts', TangentSpace()),
                        ('lr', LogisticRegression())])
    head, tail = bc.hoist_stateless_head(tangent, {'lr__C': [1.0]})
    assert [name for name, _ in head] == ['cov']
    assert [name for name, _ in tail.steps] == ['ts', 'lr']

    plain = Pipeline([('scaler', StandardScaler()), ('lr', LogisticRegression())])
    head, tail = bc.hoist_stateless_head(plain, {'lr__C': [1.0]})
    assert head == [] and tail is plain

    with pytest.raises(ValueError, match='hoisted'):
        bc.hoist_stateless_head(tangent, {'cov__estimator': ['scm', 'oas']})


# -- metrics -------------------------------------------------------------------

def test_metrics_from_a_hand_computed_confusion_matrix():
    classes = ['LeftHand', 'RightHand', 'MiddleHand']
    cm = np.array([[8, 2, 0],      # LH: recall 0.8
                   [3, 7, 0],      # RH: recall 0.7
                   [5, 5, 0]])     # MH: recall 0, and MH is never predicted
    m = bc.metrics_from_cm(cm, classes)
    assert m['balanced_accuracy'] == pytest.approx((0.8 + 0.7 + 0.0) / 3)
    assert m['accuracy'] == pytest.approx(15 / 30)
    assert m['precision']['LeftHand'] == pytest.approx(8 / 16)
    assert m['precision']['MiddleHand'] == 0.0
    assert m['never_predicted'] == ['MiddleHand']
    f1_lh = 2 * 0.5 * 0.8 / 1.3
    assert m['f1']['LeftHand'] == pytest.approx(f1_lh)
    assert m['f1']['MiddleHand'] == 0.0


def test_confusion_counts_follow_the_requested_class_order():
    cm = bc.confusion_counts(['LeftHand', 'FixatedRest', 'FixatedRest'],
                             ['LeftHand', 'LeftHand', 'FixatedRest'],
                             ['LeftHand', 'FixatedRest'])
    assert np.array_equal(cm, [[1, 0], [1, 1]])


def test_group_cm_is_the_mean_of_row_normalised_matrices():
    a = np.array([[9, 1], [5, 5]])
    b = np.array([[1, 1], [0, 40]])      # a subject with far more trials of class 2
    mean, sd = bc.group_cm([a, b])
    assert np.allclose(mean, (bc.normalized_cm(a) + bc.normalized_cm(b)) / 2)
    assert np.allclose(mean.sum(axis=1), 1.0)
    assert sd.shape == (2, 2)


# -- paired statistics ---------------------------------------------------------

def test_paired_summary_on_a_crafted_vector():
    delta = pd.Series([0.10, 0.20, -0.05, 0.0, 0.30], index=list('ABCDE'))
    s = bc.paired_summary(delta)
    assert (s['k_pos'], s['k_neg'], s['k_tie']) == (3, 1, 1)
    assert s['sign_test_p'] == pytest.approx(0.625)          # 3 of 4 signed, two-sided
    assert s['mean'] == pytest.approx(0.11)
    assert s['median'] == pytest.approx(0.10)
    # dropping E (the largest gain) gives the smallest leave-one-out mean
    assert s['drop1_min'] == pytest.approx(0.25 / 4)
    assert s['drop1_min_without'] == 'E'
    assert s['ci95_low'] < s['mean'] < s['ci95_high']


def test_describe_uses_the_t_interval():
    values = np.array([0.5, 0.6, 0.7])
    d = bc.describe(values)
    from scipy.stats import t
    half = t.ppf(0.975, 2) * values.std(ddof=1) / np.sqrt(3)
    assert d['ci95_high'] - d['mean'] == pytest.approx(half)


# -- leave-one-recording-out with a calibration buffer ---------------------------

def _loro_setup():
    """Three recordings of 30, 30 and 15 trials, onsets shuffled within recordings."""
    rng = np.random.default_rng(5)
    rec = np.array(['r0'] * 30 + ['r1'] * 30 + ['r2'] * 15)
    onsets = np.concatenate([rng.permutation(30) + 1000 * i for i in range(2)]
                            + [rng.permutation(15) + 2000])
    y = np.resize(np.array(bc.CLASS_ORDER), len(rec))
    return rec, onsets, y


def test_loro_folds_hold_each_recording_out_behind_a_buffer():
    rec, onsets, y = _loro_setup()
    folds = bc.loro_folds(rec, onsets, buffer_size=10, min_scored=10)
    assert [f['held_out'] for f in folds] == ['r0', 'r1']   # r2 is too short to hold out
    bc.assert_loro_folds(folds, rec, onsets)
    for f in folds:
        rows = np.flatnonzero(rec == f['held_out'])
        earliest = rows[np.argsort(onsets[rows])][:10]
        assert set(f['buffer']) == set(earliest)
        assert len(f['score']) == 20
        assert not (rec[f['train']] == f['held_out']).any()
        assert 'r2' in set(rec[f['train']])                 # still trains the others


def test_restricted_loro_keeps_the_buffer_whole():
    rec, onsets, y = _loro_setup()
    keep = np.isin(y, bc.TASKS['LH_vs_RH'])
    folds = bc.restrict_loro(bc.loro_folds(rec, onsets), keep)
    bc.assert_loro_folds(folds, rec, onsets, keep=keep)
    for f in folds:
        assert set(y[f['score']]) <= set(bc.TASKS['LH_vs_RH'])
        assert len(f['buffer']) == 10                       # label-free: every class


def test_assert_loro_folds_catches_a_leak():
    rec, onsets, y = _loro_setup()
    folds = bc.loro_folds(rec, onsets)
    leaky = [dict(folds[0], train=np.concatenate([folds[0]['train'], folds[0]['score'][:1]]))]
    with pytest.raises(AssertionError, match='held-out recording'):
        bc.assert_loro_folds(leaky, rec, onsets)
    late = [dict(folds[0], buffer=folds[0]['score'][:10], score=folds[0]['buffer'])]
    with pytest.raises(AssertionError, match='earliest'):
        bc.assert_loro_folds(late, rec, onsets)


# -- per-subject above-chance test -----------------------------------------------

def test_permutation_statistic_is_mean_balanced_accuracy_over_repeats():
    rng = np.random.default_rng(2)
    classes = ['LeftHand', 'RightHand', 'FixatedRest']
    y = rng.choice(classes, 60)
    preds = np.array([np.where(rng.random(60) < 0.6, y, rng.choice(classes, 60))
                      for _ in range(2)])
    observed, _ = bc.prediction_permutation_p(y, preds, classes, n_perm=50)
    expected = np.mean([bc.metrics_from_cm(bc.confusion_counts(y, p, classes), classes)
                        ['balanced_accuracy'] for p in preds])
    assert observed == pytest.approx(expected)


def test_permutation_p_is_minimal_for_perfect_predictions():
    y = np.repeat(['LeftHand', 'RightHand'], 20)
    observed, p = bc.prediction_permutation_p(y, np.stack([y, y]), ['LeftHand', 'RightHand'],
                                              n_perm=999)
    assert observed == 1.0 and p == pytest.approx(1 / 1000)


def test_permutation_p_holds_its_level_under_the_null():
    rng = np.random.default_rng(11)
    classes = ['LeftHand', 'RightHand']
    ps = []
    for k in range(300):
        y = rng.choice(classes, 60)
        preds = rng.choice(classes, (2, 60))            # predictions independent of y
        ps.append(bc.prediction_permutation_p(y, preds, classes, n_perm=199, seed=k)[1])
    assert 0.02 <= np.mean(np.array(ps) < 0.05) <= 0.09


def test_calibrated_threshold_holds_the_empirical_false_positive_rate():
    null_p = np.concatenate([[0.001, 0.004, 0.02], np.linspace(0.06, 1.0, 97)])
    t = bc.calibrated_chance_threshold(null_p, target=0.05)
    assert (null_p < t).mean() <= 0.05          # at most 5% of the nulls rejected
    assert (null_p < 0.05).mean() == 0.03       # (here the nominal .05 happens to hold)
    # rejecting below 0.06 takes 3 of 100 - still <= 5% - and nothing larger qualifies
    # until 0.06's successor, which would reject 4%, and so on up to 5 of 100
    assert (null_p < t).mean() == 0.05
    liberal = np.array([0.001, 0.004, 0.02, 0.03, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8] * 10)
    t_lib = bc.calibrated_chance_threshold(liberal, target=0.05)
    assert (liberal < 0.05).mean() == 0.4       # the nominal threshold rejects 40%
    assert t_lib == pytest.approx(0.001)        # only 'below the smallest null' holds 5%
    # a liberal test gets a stricter threshold than .05; a conservative one a looser one
    assert t_lib < 0.05 < t


def test_bh_adjusted_on_a_known_case():
    q = bc.bh_adjusted([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(q, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])


# -- blocks --------------------------------------------------------------------

@pytest.mark.parametrize('name, block', [
    ('S01_MI1.xdf', 1), ('S02_MI2-2.xdf', 2), ('S02_MI3-3.xdf', 3), ('S03_MI1-2.xdf', 1),
    ('S04_MI3_5.xdf', 3), ('S05_MI35.xdf', 3), ('S06_MI35.xdf', 3), ('S07_MI4.xdf', 4)])
def test_block_from_filename_reads_the_first_digit(name, block):
    assert bc.block_from_filename(name) == block


def test_block_overrides_win_and_unknown_names_raise():
    assert bc.block_from_filename('S08_MI4.xdf', {'S08_MI4.xdf': 3}) == 3
    with pytest.raises(ValueError, match='no block number'):
        bc.block_from_filename('odd_name.xdf')


def test_xdf_start_time_reads_the_file_header(tmp_path):
    xml = b'<?xml version="1.0"?><info><version>1.0</version>' \
          b'<datetime>1999-01-01T09:30:00+0100</datetime></info>'
    content = (2 + len(xml)).to_bytes(4, 'little')
    path = tmp_path / 'x.xdf'
    path.write_bytes(b'XDF:' + bytes([4]) + content + (1).to_bytes(2, 'little') + xml)
    assert bc.xdf_start_time(path) == '1999-01-01T09:30:00+0100'


def test_block_labels_map_every_trial_and_refuse_unknown_files():
    subject_map = {'blocks': {1: ['S_MI1.xdf', 'S_MI1-2.xdf'], 2: ['S_MI2.xdf']}}
    rec = np.array(['S_MI1.xdf', 'S_MI1-2.xdf', 'S_MI2.xdf'])
    assert list(bc.block_labels(rec, subject_map)) == [1, 1, 2]
    with pytest.raises(ValueError, match='no block'):
        bc.block_labels(np.array(['S_MI3.xdf']), subject_map)


def test_equalize_block_counts_levels_every_class_across_blocks():
    # block 1 is split over two files and is larger; block 2 is short of LH
    y = np.array(['LH'] * 10 + ['RH'] * 8 + ['LH'] * 6 + ['RH'] * 8)
    block = np.array([1] * 18 + [2] * 14)
    rec = np.array(['a'] * 9 + ['b'] * 9 + ['c'] * 14)
    keep = bc.equalize_block_counts(y, block, rec, seed=3)
    assert np.array_equal(keep, bc.equalize_block_counts(y, block, rec, seed=3))
    for cls in ('LH', 'RH'):
        counts = {b: int(((y == cls) & (block == b) & keep).sum()) for b in (1, 2)}
        assert counts[1] == counts[2]
    assert int(((y == 'LH') & keep).sum()) == 12        # 6 per block
    assert keep[block == 2].all()                        # the short block is untouched


def test_tied_classes_share_one_target_in_every_block():
    y = np.array(['LH'] * 15 + ['MH'] * 12 + ['FR'] * 10 + ['LH'] * 14 + ['MH'] * 15 + ['FR'] * 9)
    block = np.array([1] * 37 + [2] * 38)
    rec = np.where(block == 1, 'a', 'b')
    keep = bc.equalize_block_counts(y, block, rec, tied=('LH', 'MH'))
    for b in (1, 2):
        counts = {c: int(((y == c) & (block == b) & keep).sum()) for c in ('LH', 'MH', 'FR')}
        assert counts['LH'] == counts['MH'] == 12        # the tied minimum
        assert counts['FR'] == 9                          # untied: its own minimum


def test_lobo_and_chronological_folds_never_train_on_the_test_block():
    block = np.repeat([1, 2, 3, 4], 5)
    for b, tr, te in bc.lobo_folds(block):
        assert set(block[te]) == {b} and b not in set(block[tr])
    folds = bc.chronological_folds(block)
    cumulative = [(k, trb) for s, k, trb, _, _ in folds if s == 'cumulative']
    assert cumulative == [(2, (1,)), (3, (1, 2)), (4, (1, 2, 3))]
    replay = [(k, trb) for s, k, trb, _, _ in folds if s == 'replay']
    assert replay == [(3, (1, 2)), (4, (1, 2))]
    for scheme, k, trb, tr, te in folds:
        assert set(block[te]) == {k} and set(block[tr]) == set(trb)
        assert max(block[tr]) < k                           # only the past trains


def test_slope_is_the_least_squares_trend():
    assert bc.slope([0.5, 0.6, 0.7]) == pytest.approx(0.1)
    assert bc.slope([0.7, 0.5, 0.7]) == pytest.approx(0.0)


def test_fingerprint_is_stable_and_sensitive():
    spec = {'method': 'ts+lr', 'grid': {'lr__C': [0.1, 1.0]}, 'window': [0.0, 5.0]}
    assert bc.fingerprint(spec) == bc.fingerprint(dict(reversed(list(spec.items()))))
    assert bc.fingerprint(spec) != bc.fingerprint(dict(spec, window=[0.0, 4.0]))
