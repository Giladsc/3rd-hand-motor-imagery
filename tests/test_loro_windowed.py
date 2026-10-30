"""
Tests for the held-out-block windowed analysis (src/loro_windowed.py) and the hooks it added.

What is pinned, and why each matters:

  * THE SPLIT. Training and test rows are disjoint, the test side is the held-out block
    only, and any other block (block 4) is in neither.
  * THE WARM-UP. The reference trials are the first k CUED trials in time, and nothing
    at or before the last of them can be scored.
  * held_out_refs IS A PURE ADDITION. Without it align_fold is unchanged; with it, a
    test-only recording takes the given reference instead of the pooled training mean,
    and it can never replace a reference estimated from training rows.
  * PER-WINDOW CHANCE. Exactly 1/K wherever every class is present; with a class masked
    out of a window, the mean predicted rate of the classes that remain.
  * MATCHED TRIALS. Records are cut to the common trial_ids, and only trial-length
    arrays are cut (w_times survives even when it has as many entries as trials).
  * PROTOCOL CAVEATS. The random-fold caveats are replaced, nothing else.

Run under BCIEnvironment:
    python -m pytest tests/test_loro_windowed.py -q
"""

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pyriemann.estimation import Covariances
from pyriemann.utils.base import invsqrtm
from pyriemann.utils.mean import mean_riemann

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


def _lift_windowed_batch(wanted, extra=None):
    """exec just the named top-level defs/assignments of windowed_batch (no src import)."""
    source = _SRC / 'windowed_batch.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    keep = [node for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in wanted)
            or (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets))]
    ns = {'np': np, **(extra or {})}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(source), 'exec'), ns)
    return ns


# ------------------------------------------------------------------------------- split

def test_split_is_disjoint_and_leaves_other_blocks_out():
    block = np.array([1, 1, 2, 3, 2, 3, 4, 4, 3, 1])
    train, test, excluded = bc.block_holdout_split(block, (1, 2), 3)
    assert set(block[train]) == {1, 2} and set(block[test]) == {3}
    assert set(block[excluded]) == {4}
    assert not set(train) & set(test)
    assert sorted(np.concatenate([train, test, excluded])) == list(range(len(block)))


def test_split_refuses_a_missing_side_or_a_block_on_both():
    with pytest.raises(ValueError):
        bc.block_holdout_split(np.array([1, 1, 2, 2]), (1, 2), 3)
    with pytest.raises(ValueError):
        bc.block_holdout_split(np.array([1, 2, 3]), (1, 2, 3), 3)


# ------------------------------------------------------------------------------ warm-up

def test_warmup_is_the_first_k_cued_trials_in_time():
    rng = np.random.default_rng(0)
    order = rng.permutation(40)                  # time rank per row, rows out of order
    is_cue = np.ones(40, dtype=bool)
    is_cue[::3] = False                          # interleaved non-cue (Rest) epochs
    warm, cutoff = bc.warmup_selection(order, is_cue, k=10)
    cue_rows = np.flatnonzero(is_cue)
    expected = np.sort(cue_rows[np.argsort(order[cue_rows])][:10])
    assert np.array_equal(warm, expected)
    assert cutoff == order[warm].max()
    scored = np.flatnonzero(order > cutoff)
    assert not set(scored) & set(warm)           # no reference trial is ever scored
    assert (order[scored] > order[warm].max()).all()


def test_warmup_needs_k_cued_trials():
    with pytest.raises(ValueError):
        bc.warmup_selection(np.arange(10), np.r_[np.ones(5), np.zeros(5)].astype(bool), k=6)


# -------------------------------------------------------------- align_fold held_out_refs

def _fold():
    rng = np.random.default_rng(1)
    rec_train = np.repeat(['b1.xdf', 'b2.xdf'], 15)
    rec_test = np.repeat(['b3.xdf'], 8)
    X_train = rng.standard_normal((30, 4, 200))
    X_train[rec_train == 'b2.xdf'] *= 2.0
    X_test = 3.0 * rng.standard_normal((8, 4, 500))
    return X_train, rec_train, X_test, rec_test


def test_without_held_out_refs_align_fold_is_unchanged():
    X_train, rec_train, X_test, rec_test = _fold()
    a = bc.align_fold(X_train, rec_train, X_test, rec_test)
    b = bc.align_fold(X_train, rec_train, X_test, rec_test, held_out_refs=None)
    for x, y in zip(a[:2], b[:2]):
        assert np.array_equal(x, y)
    assert a[2] == b[2] and a[2]['b3.xdf'].startswith('pooled')


def test_held_out_ref_replaces_only_the_pooled_fallback():
    X_train, rec_train, X_test, rec_test = _fold()
    warm = np.random.default_rng(2).standard_normal((20, 4, 200)) * 3.0
    reference = mean_riemann(Covariances('oas').fit_transform(warm))
    train_a, test_a, log = bc.align_fold(X_train, rec_train, X_test, rec_test,
                                         held_out_refs={'b3.xdf': (reference, 'warm-up')})
    expected = np.einsum('ij,njt->nit', invsqrtm(reference), X_test)
    assert np.allclose(test_a, expected)
    assert log['b3.xdf'] == 'warm-up'
    train_b, _, _ = bc.align_fold(X_train, rec_train, X_test, rec_test)
    assert np.array_equal(train_a, train_b)      # the training side is untouched


def test_held_out_ref_cannot_replace_a_training_reference():
    X_train, rec_train, X_test, rec_test = _fold()
    with pytest.raises(ValueError):
        bc.align_fold(X_train, rec_train, X_test, rec_test,
                      held_out_refs={'b1.xdf': (np.eye(4), 'nope')})


# ------------------------------------------------------------------------ chance by window

def test_chance_is_exactly_one_over_k_when_every_class_is_present():
    y = np.array(['A', 'B', 'C', 'A', 'B', 'C'])
    pred = np.array([[list('AABBCA'), list('CCCCCC')]])      # (1 repeat, 2 windows, 6)
    chance = ws.chance_by_window(y, pred, ['A', 'B', 'C'])
    assert chance.tolist() == [1 / 3, 1 / 3]


def test_chance_follows_the_predictions_when_a_class_is_masked():
    y = np.array(['A', 'B', 'C', 'A', 'B', 'C'])
    pred = np.array([[list('CCCCCC'), list('AABCCC')]])
    valid = np.ones((2, 6), dtype=bool)
    valid[:, y == 'C'] = False                   # C absent from both windows
    chance = ws.chance_by_window(y, pred, ['A', 'B', 'C'], valid=valid)
    # window 0: the four valid trials are all predicted C -> P(A) = P(B) = 0
    assert chance[0] == 0.0
    # window 1: valid trials 0, 1, 3, 4 predicted A, A, C, C -> (P(A) + P(B)) / 2
    assert chance[1] == pytest.approx((2 / 4 + 0 / 4) / 2)
    bal = ws.window_metrics(y, pred, ['A', 'B', 'C'], valid=valid)['bal_acc']
    assert bal[0] == 0.0                         # observed equals its own null there


# ------------------------------------------------------------------------- matched trials

def test_match_trials_cuts_every_record_to_the_common_trials():
    ns = _lift_windowed_batch({'_subset_trials', '_match_trials'})
    w = np.arange(4.0)                           # as many windows as trials: must survive
    full = {'y_true': np.array(list('ABAB')), 'pred': np.array([[list('ABBA')] * 4]),
            'trial_id': np.array([10, 11, 12, 13]), 'w_times': w,
            'valid': np.ones((4, 4), dtype=bool), 'classes': np.array(['A', 'B'])}
    part = {'y_true': np.array(list('BAB')), 'pred': np.array([[list('BAA')] * 4]),
            'trial_id': np.array([11, 12, 13]), 'w_times': w,
            'valid': np.ones((4, 3), dtype=bool), 'classes': np.array(['A', 'B'])}
    out = ns['_match_trials']({'p': {'S': full}, 'q': {'S': part}}, ['p', 'q'])
    a, b = out['p']['S'], out['q']['S']
    assert a['trial_id'].tolist() == b['trial_id'].tolist() == [11, 12, 13]
    assert a['y_true'].tolist() == list('BAB')
    assert a['pred'].shape == (1, 4, 3) and a['valid'].shape == (4, 3)
    assert np.array_equal(a['w_times'], w)


def test_match_trials_needs_trial_ids():
    ns = _lift_windowed_batch({'_subset_trials', '_match_trials'})
    rec = {'y_true': np.array(['A']), 'pred': np.array([[['A']]])}
    with pytest.raises(ValueError):
        ns['_match_trials']({'p': {'S': rec}, 'q': {'S': rec}}, ['p', 'q'])


# ------------------------------------------------------------------------ protocol caveats

def test_protocol_replaces_only_the_random_fold_caveats():
    ns = _lift_windowed_batch({'_CV_CAVEAT_PREFIXES', '_protocol_caveats'})
    caveats = ['CAUSALITY. x', 'RANDOM FOLDS ARE NOT DEPLOYMENT. y', 'CV is Repeated z',
               'acc_eval_within_sem w', 'A SEPARATE AND POSSIBLY LARGER LEAK v', 'TIME AXIS. t']
    assert ns['_protocol_caveats'](caveats) == caveats
    out = ns['_protocol_caveats'](caveats, {'caveats': ['HELD-OUT BLOCK.']})
    assert out == ['CAUSALITY. x', 'TIME AXIS. t', 'HELD-OUT BLOCK.']
