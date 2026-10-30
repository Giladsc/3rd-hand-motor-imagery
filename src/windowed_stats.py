#%%
"""
Per-window, per-trial and real-time metrics for the windowed analysis, computed from
the stored per-trial predictions rather than from the pooled confusion matrices.

The windowed batch scores every 2 s window of every held-out trial. A confusion matrix
per window says how often each class was decoded at that moment; it cannot say what a
live user would experience across a trial. So ``run_windowed_classification_aug_cv``
also hands back the raw predictions (``collect``), stored per subject as
``pred[repeat, window, trial]``, and everything here is derived from that one array:

    window_metrics   accuracy, balanced accuracy, per-class recall and informedness
    vote_metrics     one decision per trial: the majority over its feedback windows
    first_latency    when a trial is first decoded correctly (or first held for a run)
    latency_null     the same under permuted labels - the latency a guesser gets

Pure (numpy + pandas), so tests/test_windowed.py can load it straight off its path,
as tests/test_benchmark.py does for benchmark_core, without the analysis stack.

Windows are labelled by their END time, the moment a live decoder has the window's
last sample and can decide. A window ending at t holds data from [t - win_len, t].
"""

import numpy as np

CLASS_ORDER = ('LeftHand', 'RightHand', 'MiddleHand', 'FixatedRest')
# Merged / non-MI classes a task can add, after the four MI ones.
EXTRA_CLASSES = ('Idle', 'Rest')


def ordered_classes(labels):
    """The classes present in ``labels``: the MI order first, then Idle/Rest, then any other."""
    present = set(np.asarray(labels).tolist())
    known = [c for c in CLASS_ORDER + EXTRA_CLASSES if c in present]
    return known + sorted(present - set(known))


def collapse_labels(labels, collapse):
    """``labels`` with every source class of ``collapse`` ({target: sources}) renamed to its target."""
    to = {s: target for target, sources in collapse.items() for s in sources}
    labels = np.asarray(labels).astype(str)
    return np.vectorize(lambda c: to.get(c, c), otypes=[str])(labels) if labels.size else labels


def collapse_record(rec, collapse):
    """
    One stored prediction record scored on collapsed labels, as a live decoder that reads
    several trained classes as one command does. The model's own labels stay beside it
    as ``*_source``, so per-source rates remain computable.
    """
    out = dict(rec)
    for key in ('y_true', 'pred', 'classes'):
        out[f'{key}_source'] = np.asarray(rec[key]).astype(str)
    out['y_true'] = collapse_labels(rec['y_true'], collapse)
    out['pred'] = collapse_labels(rec['pred'], collapse)
    out['classes'] = np.array(ordered_classes(out['y_true']))
    return out

# The feedback period: the online arrow could change from the cue onward, and imagery
# lasted 5 s. A window belongs to it when its end time is in (0, 5].
FEEDBACK_PERIOD = (0.0, 5.0)


def assemble_predictions(collected, n_trials, n_splits):
    """
    ``pred[repeat, window, trial]`` from ``collect``'s per-fold records.

    RepeatedStratifiedKFold tests every trial exactly once per repeat, and folds come
    repeat by repeat, so fold k belongs to repeat k // n_splits. Raises unless every
    trial was predicted exactly once in every repeat.
    """
    n_repeats = len(collected) // n_splits
    if n_repeats * n_splits != len(collected):
        raise ValueError(f'{len(collected)} folds is not a whole number of repeats of '
                         f'{n_splits}')
    n_windows = collected[0]['y_pred'].shape[0]
    pred = np.full((n_repeats, n_windows, n_trials), '', dtype=object)
    seen = np.zeros((n_repeats, n_trials), dtype=int)
    for k, fold in enumerate(collected):
        r = k // n_splits
        pred[r][:, fold['test_idx']] = fold['y_pred']
        seen[r, fold['test_idx']] += 1
    if not (seen == 1).all():
        raise ValueError('every trial must be tested exactly once per repeat; counts '
                         f'range {seen.min()}..{seen.max()}')
    return pred.astype(str)


def _counts(y_true, y_pred, classes):
    """Confusion counts, rows = true class, columns = predicted, in ``classes`` order."""
    index = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[index[t], index[p]] += 1
    return cm


def rates_from_counts(cm):
    """``(recall, fpr)`` per class from one confusion matrix (one-vs-rest)."""
    cm = np.asarray(cm, dtype=float)
    positives = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    total = cm.sum()
    tp = np.diag(cm)
    with np.errstate(invalid='ignore', divide='ignore'):
        recall = tp / positives
        fpr = (predicted - tp) / (total - positives)
    return recall, fpr


def valid_mask(w_times, lo, hi):
    """
    ``valid[window, trial]``: window end within the trial's ``[lo, hi]`` (seconds from its
    own event). Idle tasks use it to drop the windows of a Rest epoch that hold a
    neighbouring trial - before ``lo`` the previous trial's imagery, after ``hi`` the
    next cue.
    """
    w = np.asarray(w_times, dtype=float)[:, None]
    return (w >= np.asarray(lo, dtype=float)[None, :] - 1e-9) & \
           (w <= np.asarray(hi, dtype=float)[None, :] + 1e-9)


def window_metrics(y_true, pred, classes=CLASS_ORDER, valid=None):
    """
    Per window, pooled over repeats: ``acc``, ``bal_acc``, and per class ``recall``,
    ``fpr`` and ``informedness`` (J = recall - fpr), each of shape (n_windows[, n_classes]).
    ``valid[window, trial]`` (optional) leaves the False cells out of every count.

    Informedness is the per-class measure to test: its null is 0 whatever the
    classifier's bias towards a class, whereas a class's recall has a null equal to how
    often that class is predicted. Balanced accuracy's null is 1/K.
    """
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    n_repeats, n_windows, _ = pred.shape
    k = len(classes)
    acc = np.empty(n_windows)
    recall = np.empty((n_windows, k))
    fpr = np.empty((n_windows, k))
    for w in range(n_windows):
        keep = slice(None) if valid is None else np.asarray(valid[w], dtype=bool)
        cm = sum(_counts(y_true[keep], pred[r, w][keep], classes) for r in range(n_repeats))
        recall[w], fpr[w] = rates_from_counts(cm)
        acc[w] = np.trace(cm) / cm.sum()
    return {'acc': acc, 'bal_acc': np.nanmean(recall, axis=1), 'recall': recall,
            'fpr': fpr, 'informedness': recall - fpr}


def chance_by_window(y_true, pred, classes=CLASS_ORDER, valid=None):
    """
    Per window, the balanced accuracy expected from predictions independent of the true
    class, given how often each class was actually predicted there:
    mean over the classes PRESENT in that window of P(pred = c).

    With every class present the rates sum to 1 and this is exactly 1/K. It differs only
    when ``valid`` removes a whole class from a window - a five-class task's Rest epochs
    before win_len - where balanced accuracy averages over fewer classes while the
    classifier can still predict the absent one, so 1/K would be the wrong null.
    """
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    n_repeats, n_windows, _ = pred.shape
    out = np.empty(n_windows)
    for w in range(n_windows):
        keep = (np.ones(len(y_true), dtype=bool) if valid is None
                else np.asarray(valid[w], dtype=bool))
        present = [c for c in classes if (y_true[keep] == c).any()]
        if len(present) == len(classes):
            out[w] = 1.0 / len(classes)    # the rates sum to 1: exact, not a float sum
            continue
        p = pred[:, w][:, keep].ravel()
        out[w] = np.mean([np.mean(p == c) for c in present]) if len(p) else np.nan
    return out


def feedback_windows(w_times, period=FEEDBACK_PERIOD):
    """Boolean mask of the windows whose end time lies in (start, end]."""
    w_times = np.asarray(w_times, dtype=float)
    return (w_times > period[0] + 1e-9) & (w_times <= period[1] + 1e-9)


def vote(pred_trial, classes=CLASS_ORDER):
    """
    One trial's decision from its window predictions (in time order): the most
    frequent class, a tie going to the tied class predicted most recently - what a live
    display showing the running majority would be showing at the end.
    """
    pred_trial = list(pred_trial)
    counts = {c: pred_trial.count(c) for c in classes}
    top = max(counts.values())
    tied = {c for c, n in counts.items() if n == top}
    for p in reversed(pred_trial):
        if p in tied:
            return p
    raise ValueError('no prediction to vote on')


def vote_metrics(y_true, pred, w_times, classes=CLASS_ORDER, period=FEEDBACK_PERIOD,
                 valid=None):
    """
    ``votes[repeat, trial]`` over the feedback windows, and the vote's balanced
    accuracy and per-class recall pooled over repeats. With ``valid[window, trial]``, a
    trial votes over its valid feedback windows only; one with none gets vote '' and is
    left out of the scores.
    """
    y_true = np.asarray(y_true)
    in_period = feedback_windows(w_times, period)
    pred = np.asarray(pred)[:, in_period, :]
    ok = (np.ones(pred.shape[1:], dtype=bool) if valid is None
          else np.asarray(valid, dtype=bool)[in_period])
    votes = np.array([[vote(pred[r, ok[:, i], i], classes) if ok[:, i].any() else ''
                       for i in range(pred.shape[2])] for r in range(pred.shape[0])])
    scored = ok.any(axis=0)
    cm = sum(_counts(y_true[scored], votes[r][scored], classes) for r in range(len(votes)))
    recall, fpr = rates_from_counts(cm)
    return {'votes': votes, 'bal_acc': float(np.nanmean(recall)), 'recall': recall,
            'informedness': recall - fpr, 'acc': float(np.trace(cm) / cm.sum())}


def first_latency(correct, w_times, run=1, period=FEEDBACK_PERIOD):
    """
    Seconds from the cue until a trial is decoded correctly for ``run`` consecutive
    windows, read at the END of the run (when a live decoder could know it held).

    ``correct`` is boolean ``[..., window, trial]``. Only windows ending inside the
    feedback period count, so a run straddling the cue does not. A trial that never
    gets there is ``inf`` (censored at the end of the period).
    """
    correct = np.asarray(correct, dtype=bool)
    mask = feedback_windows(w_times, period)
    times = np.asarray(w_times, dtype=float)[mask]
    c = correct[..., mask, :]
    if run > 1:
        # held[t] = the `run` windows ending at t are all correct
        held = np.ones(c.shape[:-2] + (c.shape[-2] - run + 1, c.shape[-1]), dtype=bool)
        for j in range(run):
            held &= c[..., j:c.shape[-2] - run + 1 + j, :]
        c, times = held, times[run - 1:]
    hit = c.any(axis=-2)
    first = np.argmax(c, axis=-2)
    return np.where(hit, times[first], np.inf)


def capped_mean(latency, cap):
    """Mean latency with never-reached trials counted as ``cap`` (restricted mean)."""
    return float(np.mean(np.minimum(np.asarray(latency, dtype=float), cap)))


def reached_curve(latency, grid):
    """Fraction of trials whose latency is <= t, for each t in ``grid``."""
    latency = np.asarray(latency, dtype=float).ravel()
    return np.array([np.mean(latency <= t + 1e-9) for t in grid])


def latency_null(y_true, pred, w_times, run=1, n_perm=1000, seed=0,
                 period=FEEDBACK_PERIOD):
    """
    Latencies under permuted labels: the true labels are shuffled across trials (one
    permutation shared by all repeats), each trial keeping its own prediction
    sequence. What is broken is only the link between a trial's predictions and its
    class - so this is the latency a decoder with the same output statistics but no
    information would reach. Returns ``latency[perm, repeat, trial]``.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    out = np.empty((n_perm, pred.shape[0], pred.shape[2]))
    for b in range(n_perm):
        y_perm = rng.permutation(y_true)
        out[b] = first_latency(pred == y_perm[None, None, :], w_times, run, period)
    return out


def onset(p, w_times, alpha=0.05, after=0.0):
    """End time of the first window after ``after`` with p < alpha, else None."""
    p = np.asarray(p, dtype=float)
    w_times = np.asarray(w_times, dtype=float)
    hits = np.flatnonzero((w_times > after + 1e-9) & (p < alpha))
    return float(w_times[hits[0]]) if len(hits) else None


def precue_hits(p, w_times, alpha=0.05):
    """End times of windows that finish at or before the cue yet are significant -
    each one is a canary failure (no class information can exist there)."""
    p = np.asarray(p, dtype=float)
    w_times = np.asarray(w_times, dtype=float)
    return [float(t) for t in w_times[(w_times <= 1e-9) & (p < alpha)]]
