"""Tests for duration-weighted scoring of a live session.

The functions under test used to live in the live notebook, where
``_to_intervals`` was defined three times and only one of the three sorted its
output. ``test_unsorted_input_matches_sorted`` is the regression test for that.

Labels here are the project's own, not placeholders, because these functions are
label-driven and the vocabulary is not uniform across the pipeline:

    MiddleHand / LeftHand / RightHand / FixatedRest   the scored MI classes
    Rest / Beep / ActiveRest / Rating / Long Break    what the paradigm records
    ClosePalm                                         legacy name for MiddleHand
    Noise / Nothing / Indecisive                      what the live path adds

Note that ``Rest`` is a real label meaning the inter-trial rest marker - it is
NOT the MI rest class, which is ``FixatedRest``. Tests that need "some label the
caller did not ask to score" use a real one for that reason.

    python -m pytest tests/ -q
"""

import mne
import numpy as np
import pytest

from src.live.session_eval import (duration_confusion_and_metrics,
                                   pair_segments, predictions_to_annotations,
                                   relabel_annotations, to_intervals,
                                   true_label_durations, window_annotations)

LABELS = ['FixatedRest', 'MiddleHand', 'LeftHand', 'RightHand']

# Markers the paradigm records that are not classes; what ReplaySource.ground_truth
# drops by default.
NON_CLASS_MARKERS = ['Beep', 'Rating', 'Long Break']


def ann(spans):
    """Build Annotations from ``[(onset, duration, label), ...]``."""
    onset = [s[0] for s in spans]
    duration = [s[1] for s in spans]
    description = [s[2] for s in spans]
    return mne.Annotations(onset=onset, duration=duration, description=description)


# --- to_intervals ----------------------------------------------------------

def test_intervals_are_sorted_by_onset():
    out = to_intervals(ann([(10, 1, 'LeftHand'), (0, 1, 'FixatedRest'),
                            (5, 1, 'RightHand')]))
    assert [start for start, _, _ in out] == [0.0, 5.0, 10.0]


def test_intervals_convert_duration_to_end_time():
    assert to_intervals(ann([(2.0, 3.0, 'FixatedRest')])) == [(2.0, 5.0, 'FixatedRest')]


def test_include_desc_filters():
    out = to_intervals(ann([(0, 1, 'FixatedRest'), (1, 1, 'LeftHand')]),
                       include_desc={'LeftHand'})
    assert [label for _, _, label in out] == ['LeftHand']


# --- the confusion matrix --------------------------------------------------

def test_perfect_agreement():
    stream = ann([(0, 2, 'FixatedRest'), (2, 2, 'LeftHand'), (4, 2, 'RightHand')])
    conf, _, _, metrics = duration_confusion_and_metrics(stream, stream, LABELS)
    assert metrics['accuracy'] == pytest.approx(1.0)
    assert metrics['kappa'] == pytest.approx(1.0)
    # all six seconds land on the diagonal; MiddleHand never occurs
    assert np.allclose(conf.values, np.diag([2.0, 0.0, 2.0, 2.0]))


def test_cells_hold_seconds_not_counts():
    """One long disagreement must outweigh several short ones."""
    truth = ann([(0, 10, 'FixatedRest')])
    pred = ann([(0, 9, 'LeftHand'), (9, 1, 'FixatedRest')])
    conf, _, _, metrics = duration_confusion_and_metrics(pred, truth, LABELS)
    assert conf.loc['true:FixatedRest', 'pred:LeftHand'] == pytest.approx(9.0)
    assert conf.loc['true:FixatedRest', 'pred:FixatedRest'] == pytest.approx(1.0)
    assert metrics['total_seconds'] == pytest.approx(10.0)
    assert metrics['accuracy'] == pytest.approx(0.1)


def test_constant_prediction_scores_well_on_accuracy_but_not_kappa():
    """Why kappa is reported at all.

    'FixatedRest' dominates the session, so always answering it looks decent by
    accuracy while carrying no information. Kappa corrects for exactly that.
    """
    truth = ann([(0, 9, 'FixatedRest'), (9, 1, 'LeftHand')])
    pred = ann([(0, 10, 'FixatedRest')])
    _, _, _, metrics = duration_confusion_and_metrics(pred, truth, LABELS)
    assert metrics['accuracy'] == pytest.approx(0.9)
    assert metrics['kappa'] == pytest.approx(0.0, abs=1e-6)


def test_partial_overlap_is_charged_to_the_right_cell():
    """A decoder that switches early pays for exactly the time it was wrong."""
    truth = ann([(0, 4, 'FixatedRest'), (4, 4, 'LeftHand')])
    pred = ann([(0, 3, 'FixatedRest'), (3, 5, 'LeftHand')])
    conf, _, _, _ = duration_confusion_and_metrics(pred, truth, LABELS)
    assert conf.loc['true:FixatedRest', 'pred:FixatedRest'] == pytest.approx(3.0)
    assert conf.loc['true:FixatedRest', 'pred:LeftHand'] == pytest.approx(1.0)
    assert conf.loc['true:LeftHand', 'pred:LeftHand'] == pytest.approx(4.0)


def test_unsorted_input_matches_sorted():
    """Regression: pair_segments is a two-pointer merge over sorted intervals.

    The notebook had three _to_intervals definitions and only one sorted, so
    the confusion matrix depended on which cell ran last. to_intervals now
    always sorts, and shuffled input must give the identical answer.
    """
    spans_true = [(0, 2, 'FixatedRest'), (2, 2, 'LeftHand'),
                  (4, 2, 'RightHand'), (6, 2, 'FixatedRest')]
    spans_pred = [(0, 2, 'FixatedRest'), (2, 2, 'RightHand'),
                  (4, 2, 'RightHand'), (6, 2, 'LeftHand')]

    ordered, _, _, ordered_metrics = duration_confusion_and_metrics(
        ann(spans_pred), ann(spans_true), LABELS)

    rng = np.random.default_rng(0)
    shuffled, _, _, shuffled_metrics = duration_confusion_and_metrics(
        ann([spans_pred[i] for i in rng.permutation(len(spans_pred))]),
        ann([spans_true[i] for i in rng.permutation(len(spans_true))]),
        LABELS)

    assert np.allclose(ordered.values, shuffled.values)
    assert ordered_metrics['accuracy'] == pytest.approx(shuffled_metrics['accuracy'])
    assert ordered_metrics['kappa'] == pytest.approx(shuffled_metrics['kappa'])


def test_min_len_drops_slivers():
    """A one-off flicker at a boundary should not reach the matrix."""
    truth = ann([(0, 10, 'FixatedRest')])
    pred = ann([(0, 5, 'FixatedRest'), (5, 0.01, 'LeftHand'),
                (5.01, 4.99, 'FixatedRest')])
    conf, _, _, _ = duration_confusion_and_metrics(pred, truth, LABELS, min_len=0.02)
    assert conf.loc['true:FixatedRest', 'pred:LeftHand'] == pytest.approx(0.0)


def test_never_predicted_class_gives_zero_row_not_nan():
    truth = ann([(0, 2, 'FixatedRest'), (2, 2, 'RightHand')])
    pred = ann([(0, 4, 'FixatedRest')])
    _, _, _, metrics = duration_confusion_and_metrics(pred, truth, LABELS)
    right = metrics['per_class']['RightHand']
    assert right['recall'] == pytest.approx(0.0)
    assert right['support_seconds'] == pytest.approx(2.0)
    assert not np.isnan(right['f1'])


def test_true_labels_outside_the_list_are_ignored():
    """Ground truth the caller did not ask to score contributes nothing.

    'Rest' is the inter-trial marker, not the MI class 'FixatedRest'. Time
    under it is simply not part of the question being asked.
    """
    truth = ann([(0, 2, 'FixatedRest'), (2, 2, 'Rest')])
    pred = ann([(0, 4, 'FixatedRest')])
    _, _, _, metrics = duration_confusion_and_metrics(pred, truth, LABELS)
    assert metrics['total_seconds'] == pytest.approx(2.0)
    assert metrics['excluded_total_seconds'] == pytest.approx(0.0)


def test_disjoint_streams_produce_no_segments():
    assert pair_segments(ann([(0, 1, 'FixatedRest')]),
                         ann([(5, 1, 'FixatedRest')])) == []


# --- gated and undecided time ----------------------------------------------

def test_gated_time_is_reported_not_silently_dropped():
    """The whole reason excluded_seconds exists.

    The artifact gate emits 'Noise' rather than going silent, so this is real
    ground-truth time that the decoder declined to classify. Counting it in the
    matrix would be wrong - it is not a misclassification - but dropping it
    without trace lets a decoder that gated out most of a session post a
    flattering accuracy on the remainder.
    """
    truth = ann([(0, 10, 'MiddleHand')])
    pred = ann([(0, 2, 'MiddleHand'), (2, 8, 'Noise')])
    conf, _, _, metrics = duration_confusion_and_metrics(pred, truth, LABELS)

    assert conf.values.sum() == pytest.approx(2.0)
    assert metrics['accuracy'] == pytest.approx(1.0)      # perfect, on 2 of 10 s
    assert metrics['excluded_seconds'] == {'Noise': pytest.approx(8.0)}
    assert metrics['excluded_total_seconds'] == pytest.approx(8.0)
    assert metrics['covered_fraction'] == pytest.approx(0.2)


def test_excluded_seconds_separates_noise_from_indecision():
    """check_thresholds' two abstentions mean different things downstream."""
    truth = ann([(0, 12, 'LeftHand')])
    pred = ann([(0, 4, 'LeftHand'), (4, 5, 'Noise'), (9, 3, 'Indecisive')])
    _, _, _, metrics = duration_confusion_and_metrics(pred, truth, LABELS)
    assert metrics['excluded_seconds']['Noise'] == pytest.approx(5.0)
    assert metrics['excluded_seconds']['Indecisive'] == pytest.approx(3.0)
    assert metrics['covered_fraction'] == pytest.approx(4.0 / 12.0)


def test_fully_covered_session_has_no_excluded_time():
    stream = ann([(0, 2, 'FixatedRest'), (2, 2, 'RightHand')])
    _, _, _, metrics = duration_confusion_and_metrics(stream, stream, LABELS)
    assert metrics['excluded_seconds'] == {}
    assert metrics['covered_fraction'] == pytest.approx(1.0)


def test_silent_decoder_is_caught_by_comparing_against_true_durations():
    """total_seconds vs true_label_durations, the check the docstring describes.

    A decoder that stops emitting entirely leaves no 'Noise' either, so
    excluded_seconds stays empty and covered_fraction stays 1.0 - the matrix
    simply covers less of the session. Only the ground-truth totals reveal it.
    """
    truth = ann([(0, 10, 'MiddleHand'), (10, 10, 'FixatedRest')])
    pred = ann([(0, 10, 'MiddleHand')])          # dead for the second half
    _, _, _, metrics = duration_confusion_and_metrics(pred, truth, LABELS)
    _, overall = true_label_durations(truth, labels=LABELS)

    assert metrics['accuracy'] == pytest.approx(1.0)
    assert metrics['covered_fraction'] == pytest.approx(1.0)
    assert metrics['total_seconds'] == pytest.approx(10.0)
    assert overall == pytest.approx(20.0)
    assert metrics['total_seconds'] / overall == pytest.approx(0.5)


# --- point markers vs spans ------------------------------------------------

def test_zero_duration_markers_score_nothing_until_expanded():
    """How the recordings actually arrive.

    Every marker in the paradigm has duration 0 - they are cue onsets. Fed
    straight in they produce zero-length intervals and an empty matrix, which
    is why ReplaySource.ground_truth runs them through
    preprocessing.expand_triggers_to_events first.
    """
    from src.preprocessing import expand_triggers_to_events

    cues = ann([(0, 0, 'FixatedRest'), (4, 0, 'MiddleHand'), (8, 0, 'FixatedRest')])
    pred = ann([(0, 12, 'FixatedRest')])

    _, _, _, raw_metrics = duration_confusion_and_metrics(pred, cues, LABELS)
    assert raw_metrics['total_seconds'] == pytest.approx(0.0)

    spans = expand_triggers_to_events(cues, recording_end=12.0,
                                      use_raw_timebase=False)
    conf, _, _, metrics = duration_confusion_and_metrics(pred, spans, LABELS)
    assert metrics['total_seconds'] == pytest.approx(12.0)
    assert conf.loc['true:MiddleHand', 'pred:FixatedRest'] == pytest.approx(4.0)


# --- predictions_to_annotations --------------------------------------------

def sink_events(pairs):
    """Mimic RecordingSink.events: ``[(onset_s, label), ...]``."""
    return [{'label': label, 'onset_s': onset, 'meta': {}}
            for onset, label in pairs]


def test_transitions_become_spans_reaching_the_session_end():
    """emit_on_change_only means a label holds until the next one replaces it."""
    out = predictions_to_annotations(
        sink_events([(0.0, 'FixatedRest'), (4.0, 'MiddleHand'), (7.0, 'Noise')]),
        session_end_s=10.0)
    assert list(out.description) == ['FixatedRest', 'MiddleHand', 'Noise']
    assert list(out.duration) == pytest.approx([4.0, 3.0, 3.0])


def test_label_lag_shifts_predictions_back_by_the_window():
    """The loop stamps a decision with the sample its WINDOW ENDED on.

    Left uncorrected, every label is charged as arriving one window late. Here
    a 2 s window means the decision stamped at t=6 describes [4, 6).
    """
    events = sink_events([(2.0, 'FixatedRest'), (6.0, 'MiddleHand')])
    out = predictions_to_annotations(events, session_end_s=10.0, label_lag_s=2.0)
    assert list(out.onset) == pytest.approx([0.0, 4.0])
    assert list(out.duration) == pytest.approx([4.0, 6.0])


def test_time_offset_realigns_a_partial_replay():
    """ReplaySource(start_s=...) restarts onset_s at zero; markers do not."""
    events = sink_events([(0.0, 'MiddleHand')])
    out = predictions_to_annotations(events, session_end_s=130.0, time_offset=100.0)
    assert out.onset[0] == pytest.approx(100.0)
    assert out.duration[0] == pytest.approx(30.0)


def test_predictions_are_sorted_and_zero_length_spans_dropped():
    out = predictions_to_annotations(
        sink_events([(5.0, 'MiddleHand'), (0.0, 'FixatedRest'), (5.0, 'LeftHand')]),
        session_end_s=8.0)
    assert list(out.onset) == pytest.approx([0.0, 5.0])
    assert list(out.description)[0] == 'FixatedRest'


def test_no_events_gives_empty_annotations():
    out = predictions_to_annotations([], session_end_s=10.0)
    assert isinstance(out, mne.Annotations)
    assert len(out) == 0


def test_scoring_a_recorded_session_end_to_end():
    """RecordingSink events + expanded cue markers -> a scored session.

    The path the --score flag takes, with the decoder right on the third-hand
    trial, wrong on the left-hand trial, and gated out during the last cue.
    """
    from src.preprocessing import expand_triggers_to_events

    cues = ann([(0, 0, 'FixatedRest'), (4, 0, 'MiddleHand'),
                (8, 0, 'LeftHand'), (12, 0, 'RightHand')])
    truth = expand_triggers_to_events(cues, recording_end=16.0,
                                      use_raw_timebase=False)
    pred = predictions_to_annotations(
        sink_events([(2.0, 'FixatedRest'), (6.0, 'MiddleHand'),
                     (10.0, 'RightHand'), (14.0, 'Noise')]),
        session_end_s=16.0, label_lag_s=2.0)

    conf, _, _, metrics = duration_confusion_and_metrics(pred, truth, LABELS)

    assert conf.loc['true:FixatedRest', 'pred:FixatedRest'] == pytest.approx(4.0)
    assert conf.loc['true:MiddleHand', 'pred:MiddleHand'] == pytest.approx(4.0)
    assert conf.loc['true:LeftHand', 'pred:RightHand'] == pytest.approx(4.0)
    assert metrics['total_seconds'] == pytest.approx(12.0)
    assert metrics['accuracy'] == pytest.approx(8.0 / 12.0)
    assert metrics['excluded_seconds'] == {'Noise': pytest.approx(4.0)}
    assert metrics['covered_fraction'] == pytest.approx(0.75)


# --- supporting helpers ----------------------------------------------------

def test_true_label_durations_sums_per_label():
    totals, overall = true_label_durations(
        ann([(0, 2, 'FixatedRest'), (2, 3, 'LeftHand'), (5, 1, 'FixatedRest')]),
        labels=LABELS)
    assert totals['FixatedRest'] == pytest.approx(3.0)
    assert totals['LeftHand'] == pytest.approx(3.0)
    assert totals['RightHand'] == pytest.approx(0.0)
    assert overall == pytest.approx(6.0)


def test_window_annotations_clips_within_each_trial():
    out = window_annotations(ann([(10, 5, 'LeftHand')]), 1.0, 3.0)
    assert out.onset[0] == pytest.approx(11.0)
    assert out.duration[0] == pytest.approx(2.0)


def test_window_annotations_drops_trials_that_end_too_early():
    assert len(window_annotations(ann([(10, 0.5, 'LeftHand')]), 1.0, 3.0)) == 0


def test_relabel_maps_and_merges():
    """Canonicalising two spellings makes the merged span contiguous.

    ClosePalm -> MiddleHand is the project's own alias (EVENT_LABEL_ALIASES),
    applied so a legacy recording scores against a current model instead of
    producing an empty diagonal.
    """
    out = relabel_annotations(ann([(0, 1, 'ClosePalm'), (1, 1, 'MiddleHand')]),
                              mapping={'ClosePalm': 'MiddleHand'})
    assert list(out.description) == ['MiddleHand']
    assert out.duration[0] == pytest.approx(2.0)


def test_relabel_uses_the_projects_real_alias_map():
    from src.preprocessing import EVENT_LABEL_ALIASES

    out = relabel_annotations(ann([(0, 1, 'ClosePalm')]),
                              mapping=EVENT_LABEL_ALIASES)
    assert list(out.description) == ['MiddleHand']


def test_relabel_drops_the_paradigms_non_class_markers():
    """Beep, Rating and Long Break are structure, not intent.

    Their time is removed rather than folded into rest: the participant is not
    performing the task, so neither crediting nor penalising the decoder there
    means anything.
    """
    spans = ann([(0, 1, 'FixatedRest'), (1, 1, 'Beep'), (2, 1, 'MiddleHand'),
                 (3, 1, 'Rating'), (4, 1, 'Long Break')])
    out = relabel_annotations(spans, drop=NON_CLASS_MARKERS)
    assert list(out.description) == ['FixatedRest', 'MiddleHand']
    assert list(out.onset) == pytest.approx([0.0, 2.0])


def test_relabel_empty_result_is_still_annotations():
    out = relabel_annotations(ann([(0, 1, 'Beep')]), drop=NON_CLASS_MARKERS)
    assert isinstance(out, mne.Annotations)
    assert len(out) == 0
