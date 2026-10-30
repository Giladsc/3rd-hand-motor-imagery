"""Tests for the live artifact gate and decision thresholding.

These are the two pieces of the live path that are pure functions of their
input, so they are the two that can be pinned down without an amplifier. Both
were previously unreachable: they lived in ``src/live_helpers.py`` and
referenced names that only existed in a notebook, so calling them raised
NameError.

    python -m pytest tests/ -q
"""

import numpy as np
import pytest

from src.live.config import UV2V, LiveConfig
from src.live.gating import check_thresholds, gate_chunk


@pytest.fixture
def config():
    return LiveConfig()


def clean_chunk(n_channels=32, n_samples=1000, amplitude_uv=20.0, seed=0):
    """Plausible EEG: noise well inside every gate threshold."""
    rng = np.random.default_rng(seed)
    return rng.normal(0, amplitude_uv * UV2V / 3, size=(n_channels, n_samples))


# --- gate_chunk ------------------------------------------------------------

def test_clean_chunk_is_accepted(config):
    accept, reason = gate_chunk(clean_chunk(), config)
    assert accept
    assert reason is None


def test_large_deflection_on_most_channels_is_rejected(config):
    data = clean_chunk()
    data[:, 500] = 500 * UV2V          # a pop across the whole montage
    accept, reason = gate_chunk(data, config)
    assert not accept
    assert 'amplitude' in reason


def test_flatlined_channels_are_rejected(config):
    data = clean_chunk()
    data[:20] = 0.0                    # 20/32 disconnected
    accept, reason = gate_chunk(data, config)
    assert not accept
    assert 'flatline' in reason


def test_emg_burst_is_rejected(config):
    """High variance within the amplitude cap still fails.

    A square wave at +/-60 uV stays under the 75 uV cap but has std 60 uV, over
    the 50 uV EMG limit - so this isolates the variance test. Gaussian noise
    wide enough to trip the EMG limit would also breach the amplitude cap, and
    would be caught for that reason instead.
    """
    data = clean_chunk()
    square = np.tile([60.0, -60.0], data.shape[1] // 2) * UV2V
    data[:20] = square
    accept, reason = gate_chunk(data, config)
    assert not accept
    assert 'emg' in reason


def test_a_few_bad_channels_survive(config):
    """The gate rejects on the FRACTION bad, not on any single channel.

    One noisy electrode is routine and the spatial filter absorbs it; failing
    the whole chunk for it would throw away most of a session.
    """
    data = clean_chunk(n_channels=32)
    data[:5] = 0.0                     # 5/32 = 16% < the 20% threshold
    accept, _ = gate_chunk(data, config)
    assert accept


def test_threshold_is_a_boundary_not_a_cliff(config):
    """Exactly at max_bad_frac still passes; above it does not."""
    data = clean_chunk(n_channels=100)
    data[:20] = 0.0                    # exactly 20%
    assert gate_chunk(data, config)[0]
    data[:21] = 0.0                    # 21%
    assert not gate_chunk(data, config)[0]


def test_empty_chunk_is_rejected_not_crashed(config):
    accept, reason = gate_chunk(np.empty((0, 0)), config)
    assert not accept
    assert 'empty' in reason


def test_thresholds_come_from_config(config):
    """A chunk that fails under default settings passes under looser ones."""
    data = clean_chunk()
    data[:, 100] = 100 * UV2V
    assert not gate_chunk(data, config)[0]
    lenient = LiveConfig(max_abs_uv=200.0)
    assert gate_chunk(data, lenient)[0]


# --- check_thresholds ------------------------------------------------------

# The project's MI classes, in the order a decoder's decision_function returns
# them. 'FixatedRest' is a class the model can decode; 'Nothing' and
# 'Indecisive' are not classes at all - they are what check_thresholds returns
# when no class, or more than one, clears its threshold.
LABELS = ['LeftHand', 'FixatedRest', 'RightHand']


def test_single_class_clearing_wins():
    values = np.array([[2.0, -1.0, -1.0]])
    assert check_thresholds(values, np.zeros(3), LABELS) == ['LeftHand']


def test_nothing_clearing_is_nothing():
    values = np.array([[-1.0, -1.0, -1.0]])
    assert check_thresholds(values, np.zeros(3), LABELS) == ['Nothing']


def test_rest_is_decoded_not_inferred_from_silence():
    """'FixatedRest' and 'Nothing' are different answers.

    Rest is a trained class: clearing its threshold means the model positively
    recognised rest. 'Nothing' means no class cleared - the model recognised
    nothing at all. Reading the second as the first would treat an unusable
    window as a confident instruction to hold still.
    """
    values = np.array([[-1.0, 2.0, -1.0]])
    assert check_thresholds(values, np.zeros(3), LABELS) == ['FixatedRest']


def test_several_clearing_is_indecisive():
    """'Indecisive' and 'Nothing' are deliberately distinct.

    'Nothing' means no class cleared its threshold; 'Indecisive' means several
    did and the decoder is genuinely torn. Both leave the effector alone, but
    they are different failures - one is an absent signal, the other an
    ambiguous one - and collapsing them would hide which is happening.
    """
    values = np.array([[2.0, -1.0, 2.0]])
    assert check_thresholds(values, np.zeros(3), LABELS) == ['Indecisive']


def test_per_class_thresholds_are_independent():
    values = np.array([[1.0, 1.0, 1.0]])
    result = check_thresholds(values, np.array([0.5, 2.0, 2.0]), LABELS)
    assert result == ['LeftHand']


def test_mismatched_threshold_count_raises():
    with pytest.raises(ValueError, match='thresholds'):
        check_thresholds(np.array([[1.0, 2.0, 3.0]]), np.zeros(2), LABELS)


def test_mismatched_label_count_raises():
    with pytest.raises(ValueError, match='labels'):
        check_thresholds(np.array([[1.0, 2.0, 3.0]]), np.zeros(3),
                         ['LeftHand', 'RightHand'])
