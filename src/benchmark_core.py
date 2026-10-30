#%%
"""
The pure machinery behind the classifier benchmark (src/benchmark.py): the folds, the
leak-free per-recording recentering, the metrics, the paired statistics and the inner
hyperparameter search.

Nothing here imports the ``src`` package, so every rule the benchmark's validity
rests on can be tested without the analysis stack: tests/test_benchmark.py loads this
module straight off its path, as tests/test_dpca.py does for dpca.py. Dependencies: numpy, scipy, pandas, sklearn and
pyriemann.

THE THREE RULES THIS MODULE ENFORCES
------------------------------------
1. One fold assignment per subject. ``fold_assignment`` is the repo's standard
   RepeatedStratifiedKFold over the FULL four-class label set, and every task only
   restricts it (``restrict_folds``). A trial therefore sits in the same test fold in
   the four-class task and in every binary task, so any difference between tasks or
   methods is paired at the level of the individual trial.
2. Training data only. The recentering references (``recording_references``) and the
   hyperparameter search (``fit_with_inner_search``) see the outer fold's training
   rows and nothing else. Both have a test pinning it.
3. Every class counts equally. The headline metric is balanced accuracy, whose chance
   level is exactly 1/K whatever the class imbalance, and the group confusion matrix
   is the mean of per-subject ROW-normalised matrices, so neither a large subject nor a
   large class outweighs another.
"""

import hashlib
import json
import re

import numpy as np
import pandas as pd
from pyriemann.estimation import Covariances
from pyriemann.utils.base import invsqrtm
from pyriemann.utils.mean import mean_riemann
from scipy.stats import binomtest
from scipy.stats import t as t_dist
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold)
from sklearn.pipeline import Pipeline

#%%
# ============================================================
# Classes and tasks
# ============================================================

# Every table and matrix uses this order: the conventional natural-hand benchmarks
# first, then Middle Hand, then the rest condition. sklearn would sort alphabetically
# (FixatedRest, LeftHand, MiddleHand, RightHand), which puts the one class the study
# is about in the middle of the pair it is compared against.
CLASS_ORDER = ('LeftHand', 'RightHand', 'MiddleHand', 'FixatedRest')
ABBREV = {'LeftHand': 'LH', 'RightHand': 'RH', 'MiddleHand': 'MH', 'FixatedRest': 'FR',
          'Idle': 'Idle'}
IMAGERY = ('LeftHand', 'RightHand', 'MiddleHand')
REST = 'FixatedRest'

# Idle: FixatedRest and the inter-trial Rest epochs merged into one class, the rule the
# windowed analysis uses (windowed_batch.WINDOWED_TASKS, chosen 2026-09-17). Only a cache
# that holds Rest epochs can run the Idle tasks; the four-class caches cannot.
IDLE = 'Idle'
IDLE_SOURCES = ('FixatedRest', 'Rest')

# {task: classes, in CLASS_ORDER}. The binary tasks come in two families that are
# reported separately from the multiclass task and from each other.
TASKS = {
    '4class': ('LeftHand', 'RightHand', 'MiddleHand', 'FixatedRest'),
    'LH_vs_RH': ('LeftHand', 'RightHand'),
    'MH_vs_LH': ('LeftHand', 'MiddleHand'),
    'MH_vs_RH': ('RightHand', 'MiddleHand'),
    'LH_vs_FR': ('LeftHand', 'FixatedRest'),
    'RH_vs_FR': ('RightHand', 'FixatedRest'),
    'MH_vs_FR': ('MiddleHand', 'FixatedRest'),
    'LH_vs_Idle': ('LeftHand', 'Idle'),
    'RH_vs_Idle': ('RightHand', 'Idle'),
    'MH_vs_Idle': ('MiddleHand', 'Idle'),
}

TASK_FAMILY = {
    '4class': 'multiclass',
    'LH_vs_RH': 'hands', 'MH_vs_LH': 'hands', 'MH_vs_RH': 'hands',
    'LH_vs_FR': 'rest', 'RH_vs_FR': 'rest', 'MH_vs_FR': 'rest',
    'LH_vs_Idle': 'idle', 'RH_vs_Idle': 'idle', 'MH_vs_Idle': 'idle',
}

# The imagery-vs-rest family is MATCHED: the same FixatedRest trials in the same folds,
# and each imagery class subsampled to one common per-subject count, so the three tasks
# differ only in which imagery class faces the rest condition. The imagery-vs-Idle family
# is matched the same way, and its Idle trials are one shared draw (idle_selection).
MATCHED_FAMILIES = ('rest', 'idle')


def task_labels(y, task):
    """
    The labels a task is scored on: for the Idle family, every IDLE_SOURCES trial
    relabelled IDLE; for every other task, ``y`` unchanged.
    """
    y = np.asarray(y)
    if TASK_FAMILY[task] != 'idle':
        return y
    return np.where(np.isin(y, IDLE_SOURCES), IDLE, y)


def idle_selection(y, matched_keep, seed=22):
    """
    A boolean mask over the IDLE_SOURCES trials the Idle tasks keep.

    The pool is every FixatedRest and Rest trial, in trial order; ONE seeded permutation
    of it is drawn and its first n kept, n = the matched imagery count. It is the windowed
    rule (windowed_batch._task_balance_indices): Idle is balanced against the imagery
    class it faces, and LH, RH and MH vs Idle face the SAME Idle trials, so their
    comparison is paired. A pool smaller than n is kept whole.
    """
    y = np.asarray(y)
    matched_keep = np.asarray(matched_keep, dtype=bool)
    keep = np.zeros(len(y), dtype=bool)
    pool = np.flatnonzero(np.isin(y, IDLE_SOURCES))
    counts = [int((matched_keep & (y == c)).sum()) for c in IMAGERY if (y == c).any()]
    if not counts or not len(pool):
        return keep
    n = min(counts)
    chosen = (pool if len(pool) <= n
              else pool[np.random.RandomState(seed).permutation(len(pool))[:n]])
    keep[chosen] = True
    return keep


def ordered(classes):
    """``classes`` in CLASS_ORDER; anything unknown goes last, sorted."""
    known = [c for c in CLASS_ORDER if c in set(classes)]
    return known + sorted(set(classes) - set(CLASS_ORDER))


#%%
# ============================================================
# Folds
# ============================================================

def fold_assignment(y, n_splits=5, n_repeats=2, seed=22):
    """
    ``[(train_idx, test_idx)]`` over ALL trials, stratified on the full label set.

    Identical to ``analysis_common._make_cv_split`` for the same labels and seed -
    RepeatedStratifiedKFold looks only at the number of rows and at ``y`` - so the folds
    match every stored full-epoch result, which is what lets the benchmark's baseline be
    checked fold by fold against the run it claims to reproduce.
    """
    y = np.asarray(y)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                 random_state=seed)
    return [(np.asarray(tr), np.asarray(te))
            for tr, te in cv.split(np.zeros((len(y), 1)), y)]


def restrict_folds(folds, keep):
    """The same folds with every row outside ``keep`` (a boolean mask) removed.

    Membership is inherited, never redrawn: a trial keeps the fold it had in the full
    assignment, whichever task it is being scored in.
    """
    keep = np.asarray(keep, dtype=bool)
    return [(tr[keep[tr]], te[keep[te]]) for tr, te in folds]


def assert_folds(folds, y, classes, n_repeats, keep=None, where=''):
    """
    Raise unless the folds are a valid evaluation of ``classes`` on the rows in ``keep``.

    A fold must never share a row between train and test; every test fold must hold
    every class (a class absent from a test fold makes that fold's per-class recall
    undefined); and every kept row must be tested exactly ``n_repeats`` times - no
    more, which would weight it twice, and no fewer, which would mean it was skipped.
    """
    y = np.asarray(y)
    keep = np.ones(len(y), dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    tested = np.zeros(len(y), dtype=int)
    for k, (tr, te) in enumerate(folds):
        if np.intersect1d(tr, te).size:
            raise AssertionError(f'{where}fold {k}: train and test share rows')
        if (~keep[tr]).any() or (~keep[te]).any():
            raise AssertionError(f'{where}fold {k}: holds rows outside the task')
        for part, rows in (('train', tr), ('test', te)):
            missing = set(classes) - set(y[rows])
            if missing:
                raise AssertionError(f'{where}fold {k}: {part} set lacks {sorted(missing)}')
        tested[te] += 1
    if not (tested[keep] == n_repeats).all():
        counts = sorted(set(tested[keep].tolist()))
        raise AssertionError(f'{where}rows are tested {counts} times, expected {n_repeats}')
    if tested[~keep].any():
        raise AssertionError(f'{where}rows outside the task were tested')


def loro_folds(recording, onsets, buffer_size=10, min_scored=10):
    """
    Leave-one-recording-out folds, each with a calibration buffer.

    For every recording r with at least ``buffer_size + min_scored`` trials, one fold:

        train   every trial of the OTHER recordings
        buffer  r's first ``buffer_size`` trials in time (by ``onsets``) - unlabelled,
                used only as r's recentering reference, never scored
        score   the rest of r

    This is what a new block looks like live: the decoder has the earlier blocks, and a
    short unlabelled warm-up from the new one before it has to decide anything. A
    recording too short to hold a buffer and ``min_scored`` scored trials is never held
    out, but still trains the other folds.
    """
    recording = np.asarray(recording)
    onsets = np.asarray(onsets)
    folds = []
    for rec in pd.unique(recording):
        rows = np.flatnonzero(recording == rec)
        if len(rows) < buffer_size + min_scored:
            continue
        rows = rows[np.argsort(onsets[rows], kind='stable')]
        folds.append({'held_out': rec,
                      'train': np.flatnonzero(recording != rec),
                      'buffer': rows[:buffer_size],
                      'score': np.sort(rows[buffer_size:])})
    return folds


def restrict_loro(folds, keep):
    """LORO folds restricted to a task: train and score filtered, the buffer untouched.

    The buffer is label-free - it only sets the held-out recording's reference - so it
    keeps every class, and is therefore the same set of trials in every task.
    """
    keep = np.asarray(keep, dtype=bool)
    return [dict(f, train=f['train'][keep[f['train']]], score=f['score'][keep[f['score']]])
            for f in folds]


def assert_loro_folds(folds, recording, onsets, keep=None, where=''):
    """
    Raise unless every LORO fold holds its recording out cleanly.

    Training never contains a trial of the held-out recording; buffer and scored trials
    both come from it and never overlap; the buffer is exactly its earliest trials; and
    no trial is scored twice across folds.
    """
    recording = np.asarray(recording)
    onsets = np.asarray(onsets)
    keep = np.ones(len(recording), dtype=bool) if keep is None else np.asarray(keep, bool)
    scored = np.zeros(len(recording), dtype=int)
    for f in folds:
        rec = f['held_out']
        if (recording[f['train']] == rec).any():
            raise AssertionError(f'{where}{rec}: training contains the held-out recording')
        for part in ('buffer', 'score'):
            if (recording[f[part]] != rec).any():
                raise AssertionError(f'{where}{rec}: {part} has trials of another recording')
        if np.intersect1d(f['buffer'], f['score']).size:
            raise AssertionError(f'{where}{rec}: buffer and scored trials overlap')
        rest = np.setdiff1d(np.flatnonzero(recording == rec), f['buffer'])
        if len(rest) and onsets[f['buffer']].max() > onsets[rest].min():
            raise AssertionError(f'{where}{rec}: the buffer is not the earliest trials')
        if (~keep[f['train']]).any() or (~keep[f['score']]).any():
            raise AssertionError(f'{where}{rec}: holds rows outside the task')
        scored[f['score']] += 1
    if (scored > 1).any():
        raise AssertionError(f'{where}a trial is scored in more than one fold')


def match_imagery_counts(y, recording, imagery=IMAGERY, seed=22):
    """
    A boolean mask subsampling each imagery class down to the smallest one's count.

    Used for the imagery-vs-rest family, so LH-vs-FR, RH-vs-FR and MH-vs-FR face the
    rest condition with the same number of imagery trials. Classes not in ``imagery``
    (FixatedRest) are always kept, which is what makes the three tasks share their
    rest trials exactly.

    Trials are dropped from whichever recording currently holds the most of that class
    (ties broken by the seeded generator), one at a time, so the per-recording counts
    stay as even as they were. Most subjects have 45/45/45 and nothing is dropped.
    """
    y = np.asarray(y)
    recording = np.asarray(recording)
    rng = np.random.default_rng(seed)
    keep = np.ones(len(y), dtype=bool)
    present = [c for c in imagery if (y == c).any()]
    if not present:
        return keep
    target = min(int((y == c).sum()) for c in present)
    for cls in present:
        excess = int((y == cls).sum()) - target
        for _ in range(excess):
            rows = np.flatnonzero(keep & (y == cls))
            recs, counts = np.unique(recording[rows], return_counts=True)
            fullest = recs[counts == counts.max()]
            rec = fullest[rng.integers(len(fullest))]
            candidates = rows[recording[rows] == rec]
            keep[candidates[rng.integers(len(candidates))]] = False
    return keep


#%%
# ============================================================
# Leak-free recentering: +drct
# ============================================================

def trial_covariances(X, estimator='oas'):
    """One covariance per trial. Stateless: each trial's matrix depends on that trial."""
    return Covariances(estimator=estimator).fit_transform(np.asarray(X, dtype=float))


def recording_references(covs, recording, train_idx, min_trials=10):
    """
    ``({recording: M_r}, {recording: log})`` from the TRAINING rows only.

    M_r is the Riemannian mean of the covariances of the fold's training trials from
    recording r - every class, no labels used. Test rows never enter any mean, which is
    the whole difference from ``training.RiemannianRecentering`` (+rct), whose test-side
    reference is the mean of the test fold itself.

    A recording with fewer than ``min_trials`` training rows (or none) takes the pooled
    mean of all training rows instead, rather than a reference estimated from a
    handful of matrices. The log records, per recording, the number of training rows
    used or the fallback, so it can travel with the result.
    """
    covs = np.asarray(covs)
    recording = np.asarray(recording)
    train_idx = np.asarray(train_idx)
    pooled = None
    refs, log = {}, {}
    for rec in np.unique(recording):
        rows = train_idx[recording[train_idx] == rec]
        if len(rows) >= min_trials:
            refs[rec] = mean_riemann(covs[rows])
            log[rec] = int(len(rows))
        else:
            if pooled is None:
                pooled = mean_riemann(covs[train_idx])
            refs[rec] = pooled
            log[rec] = f'pooled ({len(rows)} training trials)'
    return refs, log


def align_by_recording(X, recording, refs):
    """
    Every trial of recording r whitened by M_r^-1/2, train and test alike.

    Applied to the SIGNAL, X -> M_r^-1/2 X, rather than to covariances, so it serves
    every method - CSP and the filter bank as much as the tangent-space pipelines. For a
    sample covariance the two are the same operation exactly:
    cov(W X) = W cov(X) W^T.
    """
    X = np.asarray(X, dtype=float)
    recording = np.asarray(recording)
    out = np.empty_like(X)
    covered = np.zeros(len(X), dtype=bool)
    for rec, reference in refs.items():
        rows = recording == rec
        out[rows] = np.einsum('ij,njt->nit', invsqrtm(reference), X[rows])
        covered |= rows
    if not covered.all():
        raise ValueError(f'{int((~covered).sum())} trial(s) belong to a recording with '
                         f'no reference')
    return out


def align_fold(X_train, rec_train, X_test, rec_test, min_trials=10, estimator='oas',
               held_out_refs=None):
    """
    +drct for one fold when train and test are separate arrays of different lengths -
    the windowed analysis trains on a crop and tests on the uncropped epoch.

    ``(X_train_aligned, X_test_aligned, log)``. The references come from the covariances
    of ``X_train`` alone (``recording_references``), so no test sample enters any mean;
    each test trial's output depends on the training data and on that trial only. A
    test recording with no training rows at all takes the pooled training mean, and the
    log says so. Whitening is linear per sample, so aligning the whole test epoch and
    windowing it afterwards is exactly the same as aligning each window.

    ``held_out_refs`` ({test recording: (reference, log text)}) supplies the reference of
    a test recording that has no training rows - a held-out block's warm-up mean - in
    place of the pooled fallback. It never replaces a reference estimated from training
    rows.
    """
    rec_train, rec_test = np.asarray(rec_train), np.asarray(rec_test)
    covs = trial_covariances(X_train, estimator)
    refs, log = recording_references(covs, rec_train, np.arange(len(rec_train)), min_trials)
    for rec, (reference, text) in (held_out_refs or {}).items():
        if rec in refs:
            raise ValueError(f'{rec} has training rows; a held-out reference cannot replace '
                             f'its training reference')
        if rec in set(np.unique(rec_test)):
            refs[rec], log[rec] = reference, text
    missing = sorted(set(np.unique(rec_test)) - set(refs))
    if missing:
        pooled = mean_riemann(covs)
        for rec in missing:
            refs[rec] = pooled
            log[rec] = 'pooled (0 training trials)'
    return (align_by_recording(X_train, rec_train, refs),
            align_by_recording(X_test, rec_test, refs), log)


#%%
# ============================================================
# Hyperparameter search, on the training fold only
# ============================================================

# Pipeline steps with no fitted state, so they can run once, outside the search, without
# leaking anything: each trial's output depends on that trial alone.
STATELESS_HEADS = ('Covariances', 'BandPassFilterBank')


def hoist_stateless_head(pipeline, param_grid):
    """
    ``(head_steps, tail)``: the leading stateless steps, and the rest to search over.

    A grid search refits the whole pipeline once per candidate per inner fold. When the
    pipeline starts with a per-trial covariance, that is ~30 recomputations of the same
    matrices, and they cannot differ - the step learns nothing. Hoisting it computes
    them once. Only classes in STATELESS_HEADS are hoisted, and a grid key that names a
    hoisted step is refused rather than silently ignored.
    """
    if not isinstance(pipeline, Pipeline):
        return [], pipeline
    steps = list(pipeline.steps)
    n = 0
    while n < len(steps) - 1 and type(steps[n][1]).__name__ in STATELESS_HEADS:
        n += 1
    head = steps[:n]
    hoisted = {name for name, _ in head}
    tuned = {key.split('__', 1)[0] for key in (param_grid or {})}
    if hoisted & tuned:
        raise ValueError(f'cannot tune the hoisted stateless step(s) {sorted(hoisted & tuned)}')
    return head, (Pipeline(steps[n:]) if n else pipeline)


def fit_with_inner_search(estimator, X, y, param_grid=None, inner_splits=5, seed=22,
                          scoring='balanced_accuracy'):
    """
    Fit ``estimator`` on ``(X, y)`` - the outer TRAINING fold - and return
    ``(fitted, best_params)``.

    With a ``param_grid``, the value is chosen by an inner StratifiedKFold over these
    same rows, scored on balanced accuracy (the headline metric), then refitted on all
    of them. Nothing outside ``(X, y)`` is visible to the search, so the outer test fold
    plays no part in choosing a hyperparameter.
    """
    if not param_grid:
        return estimator.fit(X, y), {}
    head, tail = hoist_stateless_head(estimator, param_grid)
    search = GridSearchCV(tail, param_grid,
                          cv=StratifiedKFold(n_splits=inner_splits, shuffle=True,
                                             random_state=seed),
                          scoring=scoring, refit=True, error_score='raise')
    model = Pipeline(head + [('search', search)]) if head else search
    model.fit(X, y)
    return model, {k: (v.item() if hasattr(v, 'item') else v)
                   for k, v in search.best_params_.items()}


#%%
# ============================================================
# Metrics
# ============================================================

def confusion_counts(y_true, y_pred, classes):
    """Raw confusion counts, rows = true, columns = predicted, in ``classes`` order."""
    index = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)))
    for t, p in zip(y_true, y_pred):
        cm[index[t], index[p]] += 1
    return cm


def normalized_cm(cm):
    """Row-normalised: each row is the distribution of predictions for one true class."""
    cm = np.asarray(cm, dtype=float)
    return cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)


def metrics_from_cm(cm, classes):
    """
    Balanced accuracy, accuracy, macro-F1 and per-class precision, recall and F1.

    A class that is never predicted has undefined precision; it is scored 0 (sklearn's
    ``zero_division=0``) and listed in ``never_predicted``, so the convention is visible
    rather than silently flattering or penalising.
    """
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    if (support == 0).any():
        raise ValueError(f'class(es) with no true trials: '
                         f'{[c for c, s in zip(classes, support) if s == 0]}')
    recall = tp / support
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {
        'balanced_accuracy': float(recall.mean()),
        'accuracy': float(tp.sum() / cm.sum()),
        'f1_macro': float(f1.mean()),
        'precision': dict(zip(classes, precision.tolist())),
        'recall': dict(zip(classes, recall.tolist())),
        'f1': dict(zip(classes, f1.tolist())),
        'support': dict(zip(classes, support.tolist())),
        'never_predicted': [c for c, n in zip(classes, predicted) if n == 0],
    }


def group_cm(cms):
    """``(mean, sd)`` over subjects of their ROW-NORMALISED confusion matrices.

    Normalising before averaging gives every subject, and within each subject every
    class, the same weight. Pooling raw counts instead would let subjects with more
    trials and the larger hand classes (15 per recording, against 10 FixatedRest)
    dominate the picture.
    """
    stack = np.stack([normalized_cm(cm) for cm in cms])
    sd = stack.std(axis=0, ddof=1) if len(stack) > 1 else np.full(stack.shape[1:], np.nan)
    return stack.mean(axis=0), sd


#%%
# ============================================================
# Paired statistics (subject = unit of analysis)
# ============================================================

def t_ci95_halfwidth(values):
    """Half-width of the 95% CI of the mean from the t distribution; NaN below n=2.

    The same formula as evaluation.t_ci95_halfwidth, restated because evaluation.py
    cannot be imported without an IPython kernel.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return float('nan')
    return float(t_dist.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n))


def describe(values):
    """Mean, SD, 95% CI, min and max of per-subject values."""
    values = np.asarray(values, dtype=float)
    half = t_ci95_halfwidth(values)
    mean = float(values.mean()) if len(values) else float('nan')
    return {'n': int(len(values)), 'mean': mean,
            'sd': float(values.std(ddof=1)) if len(values) > 1 else float('nan'),
            'ci95_low': mean - half, 'ci95_high': mean + half,
            'min': float(values.min()) if len(values) else float('nan'),
            'max': float(values.max()) if len(values) else float('nan')}


def paired_summary(delta):
    """
    What a set of per-subject differences says, in the terms that separate a consistent
    improvement from one carried by a few people.

    ``delta`` is a pandas Series indexed by subject (or anything array-like). Returns
    the mean with its 95% CI, the median, how many subjects improved / got worse /
    tied, an exact two-sided binomial sign test on those counts (ties dropped), Cohen's
    dz, and ``drop1_min`` / ``drop1_max``: the mean recomputed with each subject left
    out in turn, and who that subject was. A mean gain whose ``drop1_min`` is near zero
    rests on one person.
    """
    series = delta if isinstance(delta, pd.Series) else pd.Series(np.asarray(delta, float))
    d = series.to_numpy(dtype=float)
    n = len(d)
    k_pos, k_neg = int((d > 0).sum()), int((d < 0).sum())
    n_signed = k_pos + k_neg
    sd = float(d.std(ddof=1)) if n > 1 else float('nan')
    half = t_ci95_halfwidth(d)
    out = {'n': n, 'mean': float(d.mean()), 'ci95_low': float(d.mean() - half),
           'ci95_high': float(d.mean() + half), 'median': float(np.median(d)),
           'k_pos': k_pos, 'k_neg': k_neg, 'k_tie': n - n_signed,
           'sign_test_p': (float(binomtest(k_pos, n_signed, 0.5).pvalue)
                           if n_signed else 1.0),
           'dz': float(d.mean() / sd) if sd and np.isfinite(sd) and sd > 0 else 0.0}
    if n > 1:
        loo = (d.sum() - d) / (n - 1)
        out.update({'drop1_min': float(loo.min()), 'drop1_max': float(loo.max()),
                    'drop1_min_without': str(series.index[int(np.argmin(loo))]),
                    'drop1_max_without': str(series.index[int(np.argmax(loo))])})
    return out


def prediction_permutation_p(y_true, preds_by_repeat, classes, n_perm=10000, seed=0,
                             chunk=1000):
    """
    ``(observed, p)``: is one subject's decoding better than chance?

    The statistic is balanced accuracy, averaged over CV repeats (each repeat scores
    every trial once). The null permutes the TRUE labels across trials - one
    permutation applied to every repeat, since a label belongs to a trial - against the
    fixed cross-validated predictions, and p = (1 + #{null >= observed}) / (1 + n_perm).

    What it tests: whether the held-out predictions carry information about the labels.
    It does not refit per permutation, so it ignores the dependence cross-validation
    creates between folds (they share training data), which makes it somewhat liberal
    (Combrisson & Jerbi 2015; Varoquaux 2018). Calibrate it where the null is known to
    hold - the pre-cue canary - before leaning on it.

    ``preds_by_repeat``: (n_repeats, n_trials) predictions, aligned with ``y_true``.
    """
    index = {c: i for i, c in enumerate(classes)}
    y = np.array([index[c] for c in y_true])
    preds = np.array([[index[c] for c in row] for row in np.atleast_2d(preds_by_repeat)])
    counts = np.bincount(y, minlength=len(classes))
    present = np.flatnonzero(counts)

    def statistic(labels):                     # labels: (m, n_trials)
        total = np.zeros(len(labels))
        for pred in preds:
            correct = labels == pred[None, :]
            recall = np.stack([(correct & (labels == c)).sum(axis=1) / counts[c]
                               for c in present], axis=1)
            total += recall.mean(axis=1)
        return total / len(preds)

    observed = float(statistic(y[None, :])[0])
    rng = np.random.default_rng(seed)
    exceed = 0
    for start in range(0, n_perm, chunk):
        m = min(chunk, n_perm - start)
        perms = rng.permuted(np.tile(y, (m, 1)), axis=1)
        exceed += int((statistic(perms) >= observed - 1e-12).sum())
    return observed, (1 + exceed) / (1 + n_perm)


def calibrated_chance_threshold(null_p, target=0.05):
    """
    The largest p-threshold whose false-positive rate on known-null tests is <= target.

    ``null_p`` are prediction_permutation_p values from tests where the null is known
    to hold - the pre-cue canary, where no class information exists - so every
    rejection there is a false positive. The prediction-permutation test is liberal (it
    ignores the dependence between CV folds); this is its empirical correction.
    """
    null_p = np.sort(np.asarray(null_p, dtype=float))
    ok = [t for t in np.unique(null_p) if (null_p < t).mean() <= target]
    return float(max(ok)) if ok else float(null_p[0])


def bh_adjusted(pvalues):
    """Benjamini-Hochberg adjusted p-values (q-values), in the input's order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


#%%
# ============================================================
# Blocks: which recording file belongs to which block of the sitting
# ============================================================

CALIBRATION_BLOCKS = (1, 2)       # open loop: no feedback, for every participant
FEEDBACK_BLOCKS = (3, 4)          # an arrow turned green on a correct online prediction


def xdf_start_time(path):
    """The recording start from an XDF file's FileHeader ``<datetime>``, or None.

    Reads only the first chunk, so it costs microseconds whatever the file size. The
    file's modification time is NOT a substitute: it is when recording stopped, and
    copying files can rewrite it (S20's four files share a copy time).
    """
    with open(path, 'rb') as f:
        if f.read(4) != b'XDF:':
            raise ValueError(f'{path} is not an XDF file')
        n_length_bytes = f.read(1)[0]
        length = int.from_bytes(f.read(n_length_bytes), 'little')
        f.read(2)                                          # the chunk tag (FileHeader)
        xml = f.read(length - 2).decode('utf8', 'replace')
    match = re.search(r'<datetime>(.*?)</datetime>', xml)
    return match.group(1) if match else None


def block_from_filename(name, overrides=None):
    """
    The block a recording file belongs to: an override, else the first digit after 'MI'.

    The naming convention is ``<SUBJ>_MI<block>[suffix].xdf``, where the suffix marks a
    continuation of an interrupted block: ``-2``/``-3`` (S13, S14), ``_5`` (S17) and a
    bare ``5`` (S21, S20: 'MI35' reads as block 3, part 5). So the first digit is the
    block. Files the convention does not describe - a missing number, a renumbered
    session - go in ``overrides`` ({file name: block}).
    """
    if overrides and name in overrides:
        return int(overrides[name])
    match = re.search(r'_MI(\d)', name)
    if not match:
        raise ValueError(f'{name}: no block number after MI, and no override')
    return int(match.group(1))


def load_block_map(path):
    """``{subject: {'blocks': {block: [files in time order]}, ...}}`` from blocks.json."""
    raw = json.loads(open(path, encoding='utf8').read())
    subjects = raw['subjects'] if 'subjects' in raw else raw
    out = {}
    for subject, spec in subjects.items():
        blocks = {int(b): [f['file'] if isinstance(f, dict) else f for f in entry['files']]
                  for b, entry in spec['blocks'].items()}
        out[subject] = dict(spec, blocks=blocks)
    return out


def block_labels(recording, subject_map):
    """One block number per trial, from its recording file. Raises on an unmapped file."""
    file_to_block = {f: b for b, files in subject_map['blocks'].items() for f in files}
    recording = np.asarray(recording)
    missing = sorted(set(recording) - set(file_to_block))
    if missing:
        raise ValueError(f'recordings with no block in the map: {missing}')
    return np.array([file_to_block[r] for r in recording])


def equalize_block_counts(y, block, recording, seed=22, tied=()):
    """
    A boolean mask giving every block the same number of trials of each class.

    The per-class target is the smallest count of that class across the subject's
    blocks, so a partial block (S13's 40, S10's 36-trial runs) sets it. Classes in
    ``tied`` share ONE target - the smallest over all of them and all blocks - so that
    (with ``tied=IMAGERY``) the three imagery classes also match each other in every
    block, which keeps the imagery-vs-rest tasks matched inside a block. Within a
    block, trials are dropped from whichever file currently holds the most of that
    class (ties by the seeded generator), one at a time, so a split block keeps its
    parts in proportion. Every block then trains and tests on identical class counts,
    which is what makes within-block scores comparable across blocks.
    """
    y, block, recording = np.asarray(y), np.asarray(block), np.asarray(recording)
    rng = np.random.default_rng(seed)
    keep = np.ones(len(y), dtype=bool)
    blocks = np.unique(block)
    tied = [c for c in tied if (y == c).any()]
    tied_target = (min(int(((y == c) & (block == b)).sum()) for c in tied for b in blocks)
                   if tied else None)
    for cls in np.unique(y):
        target = (tied_target if cls in tied
                  else min(int(((y == cls) & (block == b)).sum()) for b in blocks))
        for b in np.unique(block):
            excess = int(((y == cls) & (block == b)).sum()) - target
            for _ in range(excess):
                rows = np.flatnonzero(keep & (y == cls) & (block == b))
                files, counts = np.unique(recording[rows], return_counts=True)
                fullest = files[counts == counts.max()]
                chosen = fullest[rng.integers(len(fullest))]
                candidates = rows[recording[rows] == chosen]
                keep[candidates[rng.integers(len(candidates))]] = False
    return keep


def lobo_folds(block):
    """Leave-one-block-out: ``[(test_block, train_idx, test_idx)]`` over all trials."""
    block = np.asarray(block)
    return [(int(b), np.flatnonzero(block != b), np.flatnonzero(block == b))
            for b in np.unique(block)]


def chronological_folds(block, replay_train=CALIBRATION_BLOCKS):
    """
    ``[(scheme, test_block, train_blocks, train_idx, test_idx)]``, training only on the past.

    'cumulative': train on every block before k, test on k (k >= 2).
    'replay':     train on the calibration blocks, test each later block - the online
                  condition, where the live decoder was trained on blocks 1-2.
    """
    block = np.asarray(block)
    blocks = sorted(int(b) for b in np.unique(block))
    folds = []
    for k in blocks[1:]:
        earlier = [b for b in blocks if b < k]
        folds.append(('cumulative', k, tuple(earlier),
                      np.flatnonzero(np.isin(block, earlier)), np.flatnonzero(block == k)))
    for k in blocks:
        if k > max(replay_train) and set(replay_train) <= set(blocks):
            folds.append(('replay', k, tuple(replay_train),
                          np.flatnonzero(np.isin(block, replay_train)),
                          np.flatnonzero(block == k)))
    return folds


def block_holdout_split(block, train_blocks=CALIBRATION_BLOCKS, test_block=3):
    """
    ``(train_idx, test_idx, excluded_idx)``: one held-out block, the online condition.

    Training rows are the ``train_blocks`` (the live decoder's calibration blocks), test
    rows ``test_block``; every other block (a fourth block, where one exists) is in
    neither. Raises unless both sides are non-empty.
    """
    block = np.asarray(block)
    if test_block in train_blocks:
        raise ValueError(f'block {test_block} cannot be both trained on and held out')
    train = np.flatnonzero(np.isin(block, train_blocks))
    test = np.flatnonzero(block == test_block)
    if not len(train) or not len(test):
        raise ValueError(f'blocks present {sorted(set(block.tolist()))}: need training blocks '
                         f'{list(train_blocks)} and test block {test_block}')
    excluded = np.setdiff1d(np.arange(len(block)), np.concatenate([train, test]))
    return train, test, excluded


def warmup_selection(order, is_cue, k=20):
    """
    ``(warmup_rows, cutoff)`` for a held-out block's unlabelled warm-up.

    ``order`` is each row's position in time (any sortable key per row), ``is_cue`` marks
    the paradigm's cued trials. The warm-up is the first ``k`` cued trials in time; a
    row is scored only if it comes after the last of them (``order > cutoff``), so no
    scored row enters the reference and none precedes it. Raises if fewer than ``k``
    cued trials exist.
    """
    order = np.asarray(order)
    cues = np.flatnonzero(np.asarray(is_cue, dtype=bool))
    if len(cues) < k:
        raise ValueError(f'{len(cues)} cued trials, fewer than the {k}-trial warm-up')
    cues = cues[np.argsort(order[cues], kind='stable')]
    warmup = np.sort(cues[:k])
    return warmup, order[cues[k - 1]]


def slope(values, x=None):
    """Least-squares slope of ``values`` against ``x`` (default 1..n)."""
    values = np.asarray(values, dtype=float)
    x = np.arange(1, len(values) + 1, dtype=float) if x is None else np.asarray(x, float)
    return float(np.polyfit(x, values, 1)[0])


#%%
# ============================================================
# Reproducibility
# ============================================================

def fingerprint(obj):
    """A short, stable hash of a JSON-able description of a configuration."""
    text = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:16]
