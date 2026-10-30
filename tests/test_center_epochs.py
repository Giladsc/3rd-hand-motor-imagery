"""
Tests for epoch centering in src/preprocessing.py.

What these pin down is the DIFFERENCE between the two recipes, because the whole
point of adding 'grand' is that it is not the old one:

  'class' zeroes each class mean. That is label-dependent - the class means it
          removes ARE the between-class differences - so it deletes exactly what a
          decoder would key on, and it cannot be applied to an unlabelled trial.
  'grand' zeroes the mean over all epochs and leaves every pairwise class-mean
          DIFFERENCE untouched. That invariant is the reason it is deployable in
          the live loop, and test_grand_preserves_class_differences is its tripwire.

Also pinned: 'class' is unchanged from the pre-CenterMode code (it is asserted
against an independent reimplementation, not against a stored blob), so no existing
cache, model or Analysis/ number moves.

Functions are lifted out of the module with ``ast`` rather than imported: importing
src.preprocessing runs ``%matplotlib qt`` at module level and so needs an IPython
kernel (see tests/test_baseline_whiten.py, same trick).

Run under BCIEnvironment (the conda env, not the `python` on PATH):
    python -m pytest tests/test_center_epochs.py -q
"""

import ast
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / 'src' / 'preprocessing.py'
WANTED = ('CENTER_MODES', 'center_epochs')

SFREQ = 100.0
CLASSES = {'LeftHand': 1, 'RightHand': 2}


def _lift():
    """exec just the centering definitions, with no src import."""
    tree = ast.parse(SRC.read_text(encoding='utf-8'))
    keep, found = [], set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in WANTED:
            keep.append(node)
            found.add(node.name)
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(n in WANTED for n in names):
                keep.append(node)
                found.update(n for n in names if n in WANTED)
    missing = set(WANTED) - found
    assert not missing, "not found in %s: %s" % (SRC.name, missing)
    ns = {'np': np, 'mne': mne}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SRC), 'exec'), ns)
    return ns


LIFTED = _lift()


def _epochs(n_per_class=6, n_ch=4, n_times=50, seed=0):
    """Two classes with a deliberate, known per-class DC offset on top of noise.

    The offsets differ per class AND their average is non-zero, so 'class' and
    'grand' cannot accidentally agree: only the former zeroes the class means, only
    the latter leaves their difference intact.
    """
    rng = np.random.default_rng(seed)
    n_trials = n_per_class * len(CLASSES)
    data = rng.normal(size=(n_trials, n_ch, n_times))
    codes = np.tile(np.array(sorted(CLASSES.values())), n_per_class)
    for offset, code in enumerate(sorted(CLASSES.values())):
        data[codes == code] += 10.0 * (offset + 1)

    info = mne.create_info(['C%d' % i for i in range(n_ch)], SFREQ, 'eeg')
    events = np.column_stack([np.arange(n_trials) * 1000 + 1000,
                              np.zeros(n_trials, int), codes])
    return mne.EpochsArray(data, info, events=events, event_id=dict(CLASSES),
                           tmin=-0.5, verbose='error')


def _class_means(epochs):
    data, codes = epochs.get_data(), epochs.events[:, 2]
    return {code: data[codes == code].mean(axis=0) for code in np.unique(codes)}


def test_class_zeroes_every_class_mean():
    out = LIFTED['center_epochs'](_epochs(), 'class', list(CLASSES))
    for mean in _class_means(out).values():
        assert np.abs(mean).max() < 1e-12


def test_class_matches_the_pre_centermode_behaviour():
    """An independent reimplementation of the old loop, asserted elementwise.

    This is the no-regression guarantee: every cached .fif, model and Analysis/
    number was produced by that loop.
    """
    epochs = _epochs()
    expected = epochs.get_data().copy()
    codes = epochs.events[:, 2]
    for code in np.unique(codes):
        expected[codes == code] -= expected[codes == code].mean(axis=0)

    out = LIFTED['center_epochs'](_epochs(), 'class', list(CLASSES))
    assert np.array_equal(out.events[:, 2], codes)      # order preserved
    np.testing.assert_allclose(out.get_data(), expected, rtol=0, atol=1e-12)


def test_grand_zeroes_the_grand_mean_only():
    epochs = _epochs()
    expected = epochs.get_data() - epochs.get_data().mean(axis=0)

    out = LIFTED['center_epochs'](_epochs(), 'grand', list(CLASSES))
    np.testing.assert_allclose(out.get_data(), expected, rtol=0, atol=1e-12)
    assert np.abs(out.get_data().mean(axis=0)).max() < 1e-12
    # The class means are emphatically NOT zero - that is the whole difference.
    for mean in _class_means(out).values():
        assert np.abs(mean).max() > 1.0


def test_grand_preserves_class_differences():
    """The deployability invariant: 'grand' removes nothing a decoder keys on."""
    before = _class_means(_epochs())
    after = _class_means(LIFTED['center_epochs'](_epochs(), 'grand', list(CLASSES)))
    first, second = sorted(before)
    np.testing.assert_allclose(after[first] - after[second],
                               before[first] - before[second], rtol=0, atol=1e-12)


def test_grand_needs_no_labels():
    """desired_events is unused by 'grand' - the point of the mode."""
    with_labels = LIFTED['center_epochs'](_epochs(), 'grand', list(CLASSES))
    without = LIFTED['center_epochs'](_epochs(), 'grand', None)
    np.testing.assert_array_equal(without.get_data(), with_labels.get_data())


def test_grand_keeps_epoch_count_and_metadata():
    """'class' rebuilds an EpochsArray and loses these; 'grand' must not."""
    epochs = _epochs()
    epochs.metadata = None
    out = LIFTED['center_epochs'](epochs, 'grand', list(CLASSES))
    assert len(out) == len(_epochs())
    assert out.ch_names == _epochs().ch_names
    assert out.tmin == _epochs().tmin
    np.testing.assert_array_equal(out.events, _epochs().events)


def test_grand_survives_a_missing_class():
    """The 'class' loop raises here; 'grand' does not need the class to exist."""
    epochs = _epochs()['LeftHand']
    out = LIFTED['center_epochs'](epochs, 'grand', list(CLASSES))
    assert np.abs(out.get_data().mean(axis=0)).max() < 1e-12


def test_none_is_untouched():
    out = LIFTED['center_epochs'](_epochs(), 'none', list(CLASSES))
    np.testing.assert_array_equal(out.get_data(), _epochs().get_data())


def test_unknown_mode_raises():
    """A typo must not fall through to 'no centering' under a params dict,
    cache meta and summary that all claim otherwise."""
    with pytest.raises(ValueError, match='CenterMode'):
        LIFTED['center_epochs'](_epochs(), 'gobal', list(CLASSES))


def test_center_modes_tuple():
    assert LIFTED['CENTER_MODES'] == ('class', 'grand', 'trial', 'none')


# ---------------------------------------------------------------------------
# 'trial' - a per-trial common average reference.
#
# It is NOT a centering in the 'class' sense and the tests say so explicitly:
# test_trial_preserves_class_differences pins that it removes no evoked response,
# and test_trial_is_a_re_reference pins what it does remove instead.
# ---------------------------------------------------------------------------

def test_trial_zeroes_the_channel_mean():
    """The defining property: every trial's mean over channels is zero."""
    out = LIFTED['center_epochs'](_epochs(), 'trial', list(CLASSES))
    assert np.abs(out.get_data().mean(axis=1)).max() < 1e-12


def test_trial_is_not_a_no_op():
    """Energy must actually leave.

    The leak tests below would all pass on an identity transform, so without this
    a silent degradation to a no-op would look perfectly healthy.
    """
    before = _epochs().get_data()
    after = LIFTED['center_epochs'](_epochs(), 'trial', list(CLASSES)).get_data()
    assert (after ** 2).sum() < 0.99 * (before ** 2).sum()


def test_trial_is_a_re_reference():
    """It subtracts the channel mean and nothing else."""
    data = _epochs().get_data()
    out = LIFTED['center_epochs'](_epochs(), 'trial', list(CLASSES))
    np.testing.assert_allclose(out.get_data(), data - data.mean(axis=1, keepdims=True),
                               rtol=0, atol=1e-12)


def test_trial_needs_no_labels():
    """No estimation set at all, so desired_events is irrelevant."""
    without = LIFTED['center_epochs'](_epochs(), 'trial', None)
    with_labels = LIFTED['center_epochs'](_epochs(), 'trial', list(CLASSES))
    np.testing.assert_array_equal(without.get_data(), with_labels.get_data())


def _corrupt_all_but(epochs, keep):
    data = epochs.get_data().copy()
    rng = np.random.default_rng(1)
    mask = np.ones(len(data), bool)
    mask[keep] = False
    data[mask] += 1e6 * rng.normal(size=data[mask].shape)
    return mne.EpochsArray(data, epochs.info, events=epochs.events,
                           event_id=epochs.event_id, tmin=epochs.tmin, verbose='error')


def test_trial_is_trial_local():
    """Corrupting every OTHER trial leaves this one byte-identical.

    This is the property CenterByClass does not have: its class means are
    estimated over every trial of a class in the file, test trials included.
    """
    keep = 3
    before = LIFTED['center_epochs'](_epochs(), 'trial', None).get_data()[keep]
    after = LIFTED['center_epochs'](_corrupt_all_but(_epochs(), keep), 'trial',
                                None).get_data()[keep]
    np.testing.assert_array_equal(before, after)


def test_trial_is_time_local():
    """Corrupting every other TIME SAMPLE leaves this column byte-identical.

    This is what makes the trial-wise and the pointwise forms the same operation,
    and so what distinguishes it from anything estimated over a window.
    """
    col = 7
    ep = _epochs()
    data = ep.get_data().copy()
    rng = np.random.default_rng(2)
    mask = np.ones(data.shape[2], bool)
    mask[col] = False
    data[:, :, mask] += 1e6 * rng.normal(size=data[:, :, mask].shape)
    corrupted = mne.EpochsArray(data, ep.info, events=ep.events,
                                event_id=ep.event_id, tmin=ep.tmin, verbose='error')
    before = LIFTED['center_epochs'](_epochs(), 'trial', None).get_data()[:, :, col]
    after = LIFTED['center_epochs'](corrupted, 'trial', None).get_data()[:, :, col]
    np.testing.assert_array_equal(before, after)


def test_trial_preserves_class_differences():
    """It removes no evoked response - it is orthogonal to 'class', not a
    leak-free substitute for it."""
    before = _class_means(_epochs())
    after = _class_means(LIFTED['center_epochs'](_epochs(), 'trial', list(CLASSES)))
    first, second = sorted(CLASSES.values())
    assert np.abs(after[first] - after[second]).max() > 1.0


def test_trial_keeps_epoch_count_and_metadata():
    """'class' rebuilds an EpochsArray and loses metadata; 'trial' must not -
    load_or_build_epochs rebuilds any cache with no 'recording' column."""
    ep = _epochs()
    ep.metadata = pd.DataFrame({'recording': ['r1'] * len(ep)})
    out = LIFTED['center_epochs'](ep, 'trial', list(CLASSES))
    assert len(out) == len(_epochs())
    assert out.ch_names == _epochs().ch_names
    assert out.tmin == _epochs().tmin
    np.testing.assert_array_equal(out.events, _epochs().events)
    assert out.metadata is not None and 'recording' in out.metadata


def test_trial_makes_covariance_rank_deficient():
    """One rank is the price, and it is why src/training.py refuses the
    unregularized CSP pipelines on this recipe."""
    out = LIFTED['center_epochs'](_epochs(), 'trial', list(CLASSES))
    n_ch = len(out.ch_names)
    assert np.linalg.matrix_rank(np.cov(out.get_data()[0])) == n_ch - 1


def test_trial_refuses_non_eeg_channels():
    ep = _epochs()
    ep.set_channel_types({ep.ch_names[0]: 'eog'}, verbose='error')
    with pytest.raises(ValueError, match='EEG channels only'):
        LIFTED['center_epochs'](ep, 'trial', list(CLASSES))


@pytest.mark.parametrize('mode', ['class', 'grand', 'none'])
def test_per_channel_recipes_commute_with_channel_selection(mode):
    """What licenses moving the center_epochs call across the bad-electrode drop.

    'class', 'grand' and 'none' subtract a PER-CHANNEL mean, so centering then
    dropping equals dropping then centering - bit for bit. No cached .fif moves.
    """
    subset = ['C0', 'C2']
    first = LIFTED['center_epochs'](_epochs(), mode, list(CLASSES)).pick(subset)
    second = LIFTED['center_epochs'](_epochs().pick(subset), mode, list(CLASSES))
    np.testing.assert_allclose(first.get_data(), second.get_data(), rtol=0, atol=1e-12)


def test_trial_does_not_commute_with_channel_selection():
    """The positive control for the test above, and the reason the call has to run
    AFTER the drop: this recipe's mean is over whichever channels are present."""
    subset = ['C0', 'C2']
    first = LIFTED['center_epochs'](_epochs(), 'trial', None).pick(subset)
    second = LIFTED['center_epochs'](_epochs().pick(subset), 'trial', None)
    assert np.abs(first.get_data() - second.get_data()).max() > 1e-6
