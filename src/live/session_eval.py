#%%
"""
Scoring a live session against ground truth.

An asynchronous decoder does not emit one decision per trial - it emits a
continuous stream of labels, changing whenever its opinion changes. Trial-level
accuracy has nothing to count in that setting, so everything here is weighted by
**duration**: the question is how much *time* was labelled correctly, not how
many discrete decisions happened to be right.

    run                        ground truth
    |--Rest--|--Left----|      |--Rest------|--Left--|
             ^ decoder switched early; the overlap accounting charges
               exactly that much time to (true=Rest, pred=Left)

``duration_confusion_and_metrics`` builds a confusion matrix whose cells are
**seconds**, then derives precision, recall, F1 and Cohen's kappa from it.
Kappa matters here more than usual: a decoder that emits one label forever can
post a high accuracy simply because that class dominates the session, and kappa
is what exposes it.

These functions lived in the live notebook as scratch, where ``_to_intervals``
was defined three separate times and only one of the three sorted its output.
Since ``pair_segments`` is a two-pointer merge that REQUIRES
sorted input, the notebook's numbers depended on which cell had been executed
last. There is now one canonical implementation, and it sorts.
"""

import re

import mne
import numpy as np
import pandas as pd

__all__ = [
    'to_intervals',
    'pair_segments',
    'predictions_to_annotations',
    'duration_confusion_and_metrics',
    'true_label_durations',
    'window_annotations',
    'relabel_annotations',
]

_EPS = 1e-12


def predictions_to_annotations(events, session_end_s, label_lag_s=0.0,
                               time_offset=0.0, orig_time=None):
    """Decoder transitions -> ``mne.Annotations`` spanning the session.

    :class:`~src.live.sinks.RecordingSink` keeps one entry per *decision*, and
    with ``LiveConfig.emit_on_change_only`` those entries are transitions rather
    than a label per chunk. Everything else in this module works on spans, so a
    label has to be treated as holding until the next one replaces it - the last
    one until ``session_end_s``.

    Parameters
    ----------
    events : list of dict
        ``RecordingSink.events``: ``{'label': str, 'onset_s': float, ...}``.
        Entries with ``onset_s=None`` are skipped.
    session_end_s : float
        Where the final label stops. Usually ``ReplaySource.duration_s``.
    label_lag_s : float
        Seconds to shift every onset EARLIER. This is not cosmetic: the loop
        stamps a decision with ``sample_index / sfreq`` (``loop.py``), which is
        the sample the classified window *ended* on, while the window itself
        covers the preceding ``window_samples``. Scoring an end-stamped label
        against ground truth charges the decoder for a delay it did not have.
        Pass ``config.window_samples / sfreq`` to undo that; the default of 0
        leaves timestamps exactly as given.
    time_offset : float
        Added to every onset. ``ReplaySource(start_s=...)`` restarts ``onset_s``
        at zero while the recording's markers stay on the recording clock, so
        scoring a partial replay needs ``start_s`` back.
    orig_time : datetime or None
        Passed through to :class:`mne.Annotations`; must match the ground-truth
        stream's own ``orig_time`` for the two to be comparable.

    Returns
    -------
    mne.Annotations
        One span per transition. Zero-length spans - two decisions landing on
        the same timestamp - are dropped rather than emitted as empty
        intervals, which :func:`pair_segments` would silently ignore anyway.
    """
    stamped = [(float(event['onset_s']) - float(label_lag_s) + float(time_offset),
                str(event['label']))
               for event in events if event.get('onset_s') is not None]
    if not stamped:
        return mne.Annotations([], [], [], orig_time=orig_time)

    stamped.sort(key=lambda pair: pair[0])
    session_end_s = float(session_end_s)

    onsets, durations, labels = [], [], []
    for i, (start, label) in enumerate(stamped):
        end = stamped[i + 1][0] if i + 1 < len(stamped) else session_end_s
        end = min(end, session_end_s)
        if end - start > 0:
            onsets.append(start)
            durations.append(end - start)
            labels.append(label)

    return mne.Annotations(onsets, durations, labels, orig_time=orig_time)


def to_intervals(ann, include_desc=None):
    """Annotations -> ``[(start, end, label), ...]`` sorted by start time.

    The sort is a **precondition of** :func:`pair_segments`, not a cosmetic
    detail: that function advances two pointers through two interval lists and
    assumes both are ordered. Feed it unsorted input and it silently misses
    overlaps rather than failing.

    Parameters
    ----------
    ann : mne.Annotations
    include_desc : iterable of str, optional
        Keep only these labels.
    """
    onset = np.asarray(ann.onset, float)
    duration = np.asarray(ann.duration, float)
    description = np.asarray(ann.description, dtype=object)

    if include_desc is not None:
        keep = np.isin(description, list(include_desc))
        onset, duration, description = onset[keep], duration[keep], description[keep]

    order = np.argsort(onset, kind='mergesort')      # stable: ties keep input order
    onset, duration, description = onset[order], duration[order], description[order]

    return [(float(s), float(s + d), str(label))
            for s, d, label in zip(onset, duration, description)]


def pair_segments(ann_pred, ann_true, include_desc=None, min_len=0.0,
                  include_pred=None, include_true=None):
    """Overlapping stretches of the two streams, as ``(start, end, pred, true)``.

    Walks both interval lists once, emitting the intersection wherever a
    predicted interval and a true interval overlap in time. Slivers shorter than
    ``min_len`` are dropped - without that, a decoder that flickers for one
    sample at every boundary contributes a swarm of meaningless cells.

    Parameters
    ----------
    include_desc : iterable of str, optional
        Label filter applied to BOTH streams.
    include_pred, include_true : iterable of str, optional
        Per-stream filters, each overriding ``include_desc`` for its own side.
        Filtering the two sides differently is what lets a caller restrict
        ground truth to the scored classes while still SEEING what the decoder
        emitted over that time - ``Noise`` from the artifact gate, say. Filter
        both and that time disappears instead of being reported.
    """
    predicted = to_intervals(
        ann_pred, include_pred if include_pred is not None else include_desc)
    truth = to_intervals(
        ann_true, include_true if include_true is not None else include_desc)

    segments = []
    i = j = 0
    while i < len(predicted) and j < len(truth):
        pred_start, pred_end, pred_label = predicted[i]
        true_start, true_end, true_label = truth[j]

        start = max(pred_start, true_start)
        end = min(pred_end, true_end)
        if end > start and (end - start) >= float(min_len):
            segments.append((start, end, pred_label, true_label))

        # advance whichever interval ends first
        if pred_end <= true_end:
            i += 1
        else:
            j += 1
    return segments


def duration_confusion_and_metrics(ann_pred, ann_true, labels, min_len=0.0):
    """Duration-weighted confusion matrix and the metrics derived from it.

    Parameters
    ----------
    ann_pred, ann_true : mne.Annotations
        Decoder output and ground truth, on the same time base.
    labels : list of str
        Ordered; defines the matrix axes. Ground-truth time under any other
        label is not scored at all, so the caller controls exactly which classes
        are scored. A PREDICTION outside this list is different: the true time
        it covers is real, so it is reported under ``excluded_seconds`` rather
        than dropped.
    min_len : float
        Discard overlaps shorter than this many seconds.

    Returns
    -------
    confusion : pandas.DataFrame
        Rows are true classes, columns predicted; **cells are seconds**.
    row_norm : pandas.DataFrame
        Row-normalised - read across a row for that class's recall.
    col_norm : pandas.DataFrame
        Column-normalised - read down a column for that class's precision.
    metrics : dict
        ``total_seconds``, ``accuracy``, ``kappa``, ``per_class``
        (precision/recall/f1/support_seconds), ``macro``, ``weighted``, plus
        ``excluded_seconds``, ``excluded_total_seconds`` and
        ``covered_fraction``.

    Notes
    -----
    Rows that receive no time at all give a recall of 0 rather than NaN, so a
    class the decoder never produced still appears in the table instead of
    vanishing from the report.

    ``accuracy`` and ``kappa`` are computed over the matrix ALONE - over the
    time the decoder committed to one of ``labels``. A decoder whose artifact
    gate rejects half the session can therefore post a high accuracy on the
    half that remains, which is exactly why ``covered_fraction`` sits beside
    them: it is the share of scored ground-truth time that reached the matrix,
    and ``excluded_seconds`` says which non-scored label ate the rest
    (``Noise`` from the gate, ``Nothing``/``Indecisive`` from
    :func:`~src.live.gating.check_thresholds`).
    """
    # Only the TRUTH side is filtered here. Filtering predictions too would
    # delete gated and undecided time from the accounting instead of reporting
    # it - see the ``include_pred``/``include_true`` note in pair_segments.
    segments = pair_segments(ann_pred, ann_true,
                             include_true=set(labels), min_len=min_len)

    index = {label: k for k, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=float)
    total = 0.0
    excluded = {}
    for start, end, predicted, true in segments:
        if true not in index:
            continue
        if predicted in index:
            matrix[index[true], index[predicted]] += end - start
            total += end - start
        else:
            excluded[predicted] = excluded.get(predicted, 0.0) + (end - start)

    true_sums = matrix.sum(axis=1)
    pred_sums = matrix.sum(axis=0)
    hits = np.diag(matrix)

    accuracy = hits.sum() / (total + _EPS)
    recall = hits / (true_sums + _EPS)
    precision = hits / (pred_sums + _EPS)
    f1 = (2 * precision * recall) / (precision + recall + _EPS)

    # Cohen's kappa, on the same duration weighting: agreement corrected for
    # what the two label distributions would produce by chance alone.
    expected = float(((true_sums / (total + _EPS)) * (pred_sums / (total + _EPS))).sum())
    kappa = (accuracy - expected) / (1 - expected + _EPS)

    confusion = pd.DataFrame(matrix,
                             index=['true:%s' % label for label in labels],
                             columns=['pred:%s' % label for label in labels])
    row_norm = confusion.div(confusion.sum(axis=1).replace(0, np.nan), axis=0)
    col_norm = confusion.div(confusion.sum(axis=0).replace(0, np.nan), axis=1)

    excluded_total = float(sum(excluded.values()))

    metrics = {
        'total_seconds': float(total),
        'excluded_seconds': {label: float(seconds)
                             for label, seconds in sorted(
                                 excluded.items(), key=lambda kv: -kv[1])},
        'excluded_total_seconds': excluded_total,
        'covered_fraction': float(total / (total + excluded_total + _EPS)),
        'accuracy': float(accuracy),
        'kappa': float(kappa),
        'per_class': {
            label: {'precision': float(precision[i]),
                    'recall': float(recall[i]),
                    'f1': float(f1[i]),
                    'support_seconds': float(true_sums[i])}
            for i, label in enumerate(labels)
        },
        'macro': {'precision': float(np.mean(precision)),
                  'recall': float(np.mean(recall)),
                  'f1': float(np.mean(f1))},
        'weighted': {'precision': float(np.average(precision, weights=true_sums + _EPS)),
                     'recall': float(np.average(recall, weights=true_sums + _EPS)),
                     'f1': float(np.average(f1, weights=true_sums + _EPS))},
    }
    return confusion, row_norm, col_norm, metrics


def true_label_durations(ann_true, labels=None, min_len=0.0):
    """Total ground-truth seconds per label, and their sum.

    The confusion matrix only accounts for time where the two streams overlap.
    Comparing its support against these totals is what reveals a decoder that
    was simply silent for part of the session.

    Returns
    -------
    totals : dict, label -> seconds
    overall : float
    """
    onset = np.asarray(ann_true.onset, float)
    duration = np.asarray(ann_true.duration, float)
    description = np.asarray(ann_true.description, dtype=object)

    if labels is not None:
        keep = np.isin(description, list(labels))
        onset, duration, description = onset[keep], duration[keep], description[keep]

    keep = duration >= float(min_len)
    onset, duration, description = onset[keep], duration[keep], description[keep]

    wanted = labels if labels is not None else np.unique(description)
    totals = {str(label): float(duration[description == label].sum())
              for label in wanted}
    return totals, float(sum(totals.values()))


def window_annotations(ann, t_start, t_end):
    """Clip every annotation to ``[t_start, t_end]`` seconds after its own onset.

    Used to ask where within a trial the decoder was right - the first second
    after a cue is not comparable to the third, since the participant is still
    reacting.

    Annotations too short to reach ``t_start`` are dropped.
    """
    onsets, durations, descriptions = [], [], []
    for onset, duration, description in zip(ann.onset, ann.duration, ann.description):
        if duration <= t_start:
            continue
        clipped = min(duration - t_start, t_end - t_start)
        if clipped > 0:
            onsets.append(onset + t_start)
            durations.append(clipped)
            descriptions.append(description)
    return mne.Annotations(onset=onsets, duration=durations,
                           description=descriptions, orig_time=ann.orig_time)


def relabel_annotations(ann, mapping=None, regex_map=None, func=None, drop=None,
                        merge_adjacent=True, tol=1e-9):
    """Rename, drop and merge annotation labels, preserving timing.

    Prediction and ground-truth streams routinely disagree on spelling - older
    recordings say ``ClosePalm`` where newer ones say ``MiddleHand``. Scoring
    them against each other without canonicalising first produces an all-zero
    diagonal that looks like a broken decoder.

    Parameters
    ----------
    mapping : dict, optional
        Exact replacements, ``{'old': 'new'}``.
    regex_map : list of (pattern, repl), optional
        Applied in order via :func:`re.sub`, after ``mapping``.
    func : callable, optional
        ``func(label) -> new_label``, or ``None`` to drop the event. Applied last.
    drop : iterable of str, optional
        Labels to remove outright, before ``func``.
    merge_adjacent : bool
        Merge back-to-back intervals sharing a label. On by default: a decoder
        re-emitting the same label produces contiguous duplicates that would
        otherwise be counted as separate intervals.
    tol : float
        Gap tolerated when deciding two intervals are contiguous.
    """
    onset = np.asarray(ann.onset, float).copy()
    duration = np.asarray(ann.duration, float).copy()
    labels = list(ann.description)

    if mapping:
        labels = [mapping.get(label, label) for label in labels]

    if regex_map:
        compiled = [(re.compile(pattern), repl) for pattern, repl in regex_map]
        relabelled = []
        for label in labels:
            for pattern, repl in compiled:
                label = pattern.sub(repl, label)
            relabelled.append(label)
        labels = relabelled

    if drop:
        drop_set = set(drop)
        keep = [label not in drop_set for label in labels]
        onset, duration = onset[keep], duration[keep]
        labels = [label for label, k in zip(labels, keep) if k]

    if func:
        mapped, keep_idx = [], []
        for i, label in enumerate(labels):
            result = func(label)
            if result is not None:
                mapped.append(result)
                keep_idx.append(i)
        onset, duration = onset[keep_idx], duration[keep_idx]
        labels = mapped

    if not labels:
        return mne.Annotations([], [], [], orig_time=ann.orig_time)

    order = np.argsort(onset, kind='mergesort')
    onset, duration = onset[order], duration[order]
    labels = [labels[i] for i in order]

    if merge_adjacent and len(labels) > 1:
        merged_onset, merged_duration, merged_labels = [], [], []
        current_start, current_end, current_label = onset[0], onset[0] + duration[0], labels[0]
        for start, dur, label in zip(onset[1:], duration[1:], labels[1:]):
            end = start + dur
            if label == current_label and abs(start - current_end) <= tol:
                current_end = end
            else:
                merged_onset.append(current_start)
                merged_duration.append(current_end - current_start)
                merged_labels.append(current_label)
                current_start, current_end, current_label = start, end, label
        merged_onset.append(current_start)
        merged_duration.append(current_end - current_start)
        merged_labels.append(current_label)
        onset = np.array(merged_onset, float)
        duration = np.array(merged_duration, float)
        labels = merged_labels

    return mne.Annotations(onset, duration, labels, orig_time=ann.orig_time)
