"""
Tests for the real-time windowed analysis: +drct in the windowed path
(benchmark_core.align_fold) and the metrics derived from stored per-trial predictions
(src/windowed_stats.py).

What is pinned, and why each matters:

  * +drct IS INDUCTIVE PER TRIAL. A test trial's aligned signal depends on the training
    data and on that trial alone: perturbing one test trial must change that trial and
    nothing else. The same check applied to test-batch recentering (+rct's rule) must
    FAIL - proof that the check can see transduction at all.
  * +drct IS EXACT UNDER WINDOWING. Whitening the whole epoch then cutting a window
    equals whitening the window: cov(W X_w) = W cov(X_w) W^T.
  * FALLBACKS. A recording with too few training trials, or none, gets the pooled
    training mean, and the log says which.
  * METRICS on hand-computed cases: per-window recall / informedness / balanced
    accuracy, the vote and its tie rule, latency and its censoring, onsets and the
    pre-cue canary. The latency null must keep each trial's prediction sequence.

Run under BCIEnvironment:
    python -m pytest tests/test_windowed.py -q
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pyriemann.estimation import Covariances
from pyriemann.utils.base import invsqrtm
from pyriemann.utils.mean import mean_riemann
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold

_SRC = Path(__file__).resolve().parents[1] / 'src'


def _load(name):
    # Straight off the path: `import src.x` runs src/__init__.py, which star-imports
    # modules that call `%matplotlib qt` at import time.
    spec = importlib.util.spec_from_file_location(name, _SRC / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bc = _load('benchmark_core')
ws = _load('windowed_stats')

A, B, C, D = ws.CLASS_ORDER


def _signals(n_trials, n_times, n_ch=4, seed=0, scale_by_rec=None, recording=None):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_trials, n_ch, n_times))
    if scale_by_rec is not None:
        for rec, gain in scale_by_rec.items():
            X[recording == rec] *= gain
    return X


# ---------------------------------------------------------------- +drct (align_fold)

def _fold(seed=0):
    recording = np.repeat(['r1.xdf', 'r2.xdf'], 20)
    X = _signals(40, 400, seed=seed, recording=recording,
                 scale_by_rec={'r1.xdf': 1.0, 'r2.xdf': 3.0})
    train = np.r_[0:15, 20:35]
    test = np.r_[15:20, 35:40]
    return X, recording, train, test


def test_drct_changes_only_the_perturbed_test_trial():
    X, rec, train, test = _fold()
    X_test = X[test].copy()
    _, base, _ = bc.align_fold(X[train][:, :, 100:300], rec[train], X_test, rec[test])
    X_test[3] *= 50.0                                # one test trial, violently changed
    X_test[3] += 7.0
    _, moved, _ = bc.align_fold(X[train][:, :, 100:300], rec[train], X_test, rec[test])
    others = np.arange(len(test)) != 3
    np.testing.assert_array_equal(moved[others], base[others])
    assert not np.allclose(moved[3], base[3])


def test_the_check_detects_test_batch_recentering():
    """The same perturbation under +rct's rule (whiten by the test batch's own mean)
    moves every other test trial - so the test above would catch a transductive step."""
    X, _, _, test = _fold()

    def batch_recenter(Xt):
        W = invsqrtm(mean_riemann(Covariances('oas').fit_transform(Xt)))
        return np.einsum('ij,njt->nit', W, Xt)

    X_test = X[test].copy()
    base = batch_recenter(X_test)
    X_test[3] *= 50.0
    moved = batch_recenter(X_test)
    others = np.arange(len(test)) != 3
    assert not np.allclose(moved[others], base[others])


def test_drct_training_side_ignores_test_data():
    X, rec, train, test = _fold()
    tr1, _, log1 = bc.align_fold(X[train], rec[train], X[test], rec[test])
    tr2, _, log2 = bc.align_fold(X[train], rec[train], X[test] * 100 + 3, rec[test])
    np.testing.assert_array_equal(tr1, tr2)
    assert log1 == log2 == {'r1.xdf': 15, 'r2.xdf': 15}


def test_drct_whitening_commutes_with_windowing():
    X, rec, train, test = _fold()
    _, aligned, _ = bc.align_fold(X[train], rec[train], X[test], rec[test])
    covs = Covariances('oas').fit_transform(X[train])
    W = invsqrtm(mean_riemann(covs[rec[train] == 'r2.xdf']))
    window = slice(120, 320)
    row = np.flatnonzero(rec[test] == 'r2.xdf')[0]
    Xw = X[test][row][:, window]
    sample_cov = lambda M: M @ M.T / M.shape[1]
    np.testing.assert_allclose(sample_cov(aligned[row][:, window]), W @ sample_cov(Xw) @ W.T,
                               rtol=1e-10, atol=1e-12)


def test_drct_fallbacks_are_logged():
    X, rec, train, test = _fold()
    rec = rec.astype('<U32')                         # room for the longer names below
    rec[[0, 1, 2]] = 'tiny.xdf'                      # 3 training trials < min_trials
    rec[[36, 37]] = 'only_test.xdf'                  # no training trials at all
    _, _, log = bc.align_fold(X[train], rec[train], X[test], rec[test], min_trials=10)
    assert log['tiny.xdf'].startswith('pooled (3')
    assert log['only_test.xdf'] == 'pooled (0 training trials)'
    assert log['r2.xdf'] == 15


# ---------------------------------------------------------------- predictions

def test_assemble_predictions_places_every_trial_once_per_repeat():
    y = np.array([A] * 12 + [B] * 12 + [C] * 12 + [D] * 8)
    folds = list(RepeatedStratifiedKFold(n_splits=4, n_repeats=2, random_state=1).split(y, y))
    collected = [{'test_idx': te, 'y_pred': np.tile(y[te], (5, 1))} for _, te in folds]
    pred = ws.assemble_predictions(collected, len(y), n_splits=4)
    assert pred.shape == (2, 5, len(y))
    assert (pred == y[None, None, :]).all()
    with pytest.raises(ValueError):
        ws.assemble_predictions(collected[:-1], len(y), n_splits=4)


def test_window_metrics_hand_computed():
    y = np.array([A, A, B, B])
    pred = np.array([[[A, B, B, B]]])                # one repeat, one window
    m = ws.window_metrics(y, pred, classes=(A, B))
    np.testing.assert_allclose(m['recall'][0], [0.5, 1.0])
    np.testing.assert_allclose(m['fpr'][0], [0.0, 0.5])
    np.testing.assert_allclose(m['informedness'][0], [0.5, 0.5])
    assert m['bal_acc'][0] == pytest.approx(0.75)
    assert m['acc'][0] == pytest.approx(0.75)


def test_window_metrics_matches_sklearn_pooled_over_repeats():
    rng = np.random.default_rng(3)
    y = rng.choice(list(ws.CLASS_ORDER), size=60)
    pred = rng.choice(list(ws.CLASS_ORDER), size=(2, 3, 60))
    m = ws.window_metrics(y, pred)
    for w in range(3):
        expected = balanced_accuracy_score(np.r_[y, y], np.r_[pred[0, w], pred[1, w]])
        assert m['bal_acc'][w] == pytest.approx(expected)


def test_informedness_is_zero_for_an_uninformative_bias():
    """Always predicting A: A's recall is 1, but so is its false-positive rate."""
    y = np.array([A, B, C, D] * 5)
    pred = np.full((1, 1, len(y)), A)
    m = ws.window_metrics(y, pred)
    assert m['recall'][0, 0] == 1.0
    np.testing.assert_allclose(m['informedness'][0, :], 0.0)


def test_vote_majority_and_recency_tie_break():
    assert ws.vote([A, A, B]) == A
    assert ws.vote([A, B, A, B]) == B                # tie -> the most recent tied class
    assert ws.vote([B, A, C, C, A]) == A             # A and C tied, A came last


def test_vote_uses_only_feedback_windows():
    w = np.array([-1.0, 0.0, 0.5, 1.0, 5.0, 5.5])
    y = np.array([A])
    # windows at/before the cue and after 5 s say B; the feedback period says A
    pred = np.array([[[B], [B], [A], [A], [A], [B]]])
    v = ws.vote_metrics(y, pred, w, classes=(A, B))
    assert v['votes'][0, 0] == A


def test_first_latency_run_and_censoring():
    w = np.array([-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    # trial 0: correct at 0.5 and from 0.75 on; trial 1: only before the cue; trial 2: never
    correct = np.array([[0, 0, 0],
                        [1, 1, 0],
                        [0, 0, 0],
                        [1, 0, 0],
                        [1, 0, 0],
                        [1, 0, 0],
                        [1, 0, 0]], dtype=bool)[None]
    lat1 = ws.first_latency(correct, w, run=1)
    np.testing.assert_array_equal(lat1[0], [0.5, np.inf, np.inf])
    lat3 = ws.first_latency(correct, w, run=3)
    np.testing.assert_array_equal(lat3[0], [1.0, np.inf, np.inf])   # 0.5, 0.75, 1.0
    assert ws.capped_mean(lat1, 1.5) == pytest.approx((0.5 + 1.5 + 1.5) / 3)
    np.testing.assert_allclose(ws.reached_curve(lat1, [0.25, 0.5, 1.0]), [0, 1 / 3, 1 / 3])


def test_latency_null_keeps_each_trials_prediction_sequence():
    """A decoder that always says A reaches 'correct' exactly for the trials LABELLED A.
    Permuting labels moves which trials those are, never how many - so every permutation
    reaches the same fraction. A null that reshuffled predictions would not."""
    y = np.array([A] * 6 + [B] * 14)
    w = np.array([0.25, 0.5, 0.75])
    pred = np.full((2, 3, len(y)), A)
    null = ws.latency_null(y, pred, w, run=1, n_perm=50, seed=0)
    reached = np.isfinite(null).mean(axis=(1, 2))
    np.testing.assert_allclose(reached, 6 / 20)


def test_onset_and_precue_canary():
    w = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    p = np.array([0.5, 0.01, 0.2, 0.3, 0.04])
    assert ws.onset(p, w) == 1.0
    assert ws.precue_hits(p, w) == [-0.5]
    assert ws.onset(np.ones(5), w) is None


def test_collapse_scores_the_live_idle_command():
    """A 3-class MH/FR/Rest model read as MH vs Idle: FR<->Rest confusions cost nothing,
    a decoder that always says Idle is at chance, a perfect one at 1."""
    collapse = {'Idle': ('FixatedRest', 'Rest')}
    y = np.array(['MiddleHand'] * 4 + ['FixatedRest'] * 3 + ['Rest'] * 3)
    swapped = np.where(y == 'FixatedRest', 'Rest', np.where(y == 'Rest', 'FixatedRest', y))
    rec = {'y_true': y, 'pred': swapped[None, None, :],
           'classes': np.array(['MiddleHand', 'FixatedRest', 'Rest'])}
    out = ws.collapse_record(rec, collapse)
    assert list(out['classes']) == ['MiddleHand', 'Idle']
    np.testing.assert_array_equal(out['y_true_source'], y)
    classes = list(out['classes'])
    assert ws.window_metrics(out['y_true'], out['pred'], classes)['bal_acc'][0] == 1.0
    # ... while the model's own 3-class score sees the swap
    src = ws.window_metrics(out['y_true_source'], out['pred_source'],
                            list(out['classes_source']))['bal_acc'][0]
    assert src == pytest.approx(1 / 3)
    all_idle = ws.collapse_record(dict(rec, pred=np.full((1, 1, len(y)), 'Rest')), collapse)
    assert ws.window_metrics(all_idle['y_true'], all_idle['pred'], classes)['bal_acc'][0] == 0.5


def test_masked_cells_are_left_out_and_no_mask_changes_nothing():
    w = np.array([-1.0, 1.0, 3.0])
    y = np.array([A, A, B, B])
    # trial 3 is wrong at the first two windows; masking those cells leaves a perfect score
    pred = np.array([[[A, A, B, A], [A, A, B, A], [A, A, B, B]]])
    valid = ws.valid_mask(w, [-np.inf, -np.inf, -np.inf, 2.0], [np.inf] * 4)
    np.testing.assert_array_equal(valid[:, 3], [False, False, True])
    masked = ws.window_metrics(y, pred, (A, B), valid=valid)
    np.testing.assert_allclose(masked['bal_acc'], [1.0, 1.0, 1.0])
    plain = ws.window_metrics(y, pred, (A, B))
    np.testing.assert_allclose(plain['bal_acc'], [0.75, 0.75, 1.0])
    for key in plain:
        np.testing.assert_array_equal(plain[key], ws.window_metrics(
            y, pred, (A, B), valid=np.ones((3, 4), bool))[key])
    # the vote uses valid windows only; a trial with none is left out of the score
    v = ws.vote_metrics(y, pred, w, (A, B), period=(-2.0, 5.0), valid=valid)
    assert v['votes'][0, 3] == B and v['bal_acc'] == 1.0
    none = valid.copy()
    none[:, 3] = False
    v = ws.vote_metrics(y, pred, w, (A, B), period=(-2.0, 5.0), valid=none)
    assert v['votes'][0, 3] == '' and v['bal_acc'] == 1.0


def test_rest_bounds_come_from_the_next_event_of_the_same_recording():
    import pandas as pd
    from types import SimpleNamespace
    ns = _lift_windowed_batch({'REST_CLASS', '_window_bounds'})
    ns.update(np=np, pd=pd)
    # recording a: MH @ 0 s, Rest @ 5 s, FR @ 11 s, Rest @ 16 s (last); b: Rest @ 1 s, MH @ 7.5 s
    sf = 100.0
    events = np.array([[0, 0, 33], [500, 0, 55], [1100, 0, 1], [1600, 0, 55],
                       [100, 0, 55], [750, 0, 33]])
    epochs = SimpleNamespace(event_id={'MiddleHand': 33, 'Rest': 55, 'FixatedRest': 1},
                             events=events, info={'sfreq': sf},
                             metadata=pd.DataFrame({'recording': list('aaaabb')}))
    lo, hi = ns['_window_bounds'](epochs, 2.0)
    np.testing.assert_array_equal(lo, [-np.inf, 2.0, -np.inf, 2.0, 2.0, -np.inf])
    np.testing.assert_array_equal(hi, [np.inf, 6.0, np.inf, np.inf, 6.5, np.inf])


def test_collapsed_task_is_an_idle_task_and_the_old_one_is_unchanged():
    ns = _lift_windowed_batch({'_IDLE', 'WINDOWED_TASKS', 'is_idle_task'})
    assert ns['is_idle_task']('MH_FR_Rest') and ns['is_idle_task']('MH_Idle')
    assert not ns['is_idle_task']('MH_FR')
    spec = ns['WINDOWED_TASKS']['MH_FR_Rest']
    # no merge and no task balance: the Rest-trigger balance (Rest -> min(MH, FR)) applies
    assert 'merge' not in spec and 'balance' not in spec
    assert ns['WINDOWED_TASKS']['MH_Idle'] == {
        'classes': ('MiddleHand', 'Idle'), 'merge': {'Idle': ('FixatedRest', 'Rest')},
        'balance': 'Idle'}


# ------------------------------------------------------ analysis trees (1 s windows)

def _lift_windowed_batch(wanted):
    """exec just the named top-level defs/assignments of windowed_batch (no src import)."""
    import ast
    source = _SRC / 'windowed_batch.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    keep = [node for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in wanted)
            or (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets))]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(source), 'exec'), ns)
    return ns


def test_default_tree_keeps_todays_names_and_others_get_distinct_ones():
    ns = _lift_windowed_batch({'ANALYSIS', '_short_label', '_short_name'})
    label = 'MH_FR_LH_RH_fcz_interp_causal_ica90'
    assert ns['ANALYSIS'] == 'Windowed'
    assert ns['_short_name'](label) == ns['_short_label'](label) == 'causal_ica90'
    assert ns['_short_name'](label, 'Windowed_1s') == 'causal_ica90_1s'
    assert ns['_short_name'](label, 'Windowed_1s_train1s') == 'causal_ica90_1s_train1s'
    assert ns['_short_name']('MH_FR_LH_RH_fcz_interp') == 'fir'
