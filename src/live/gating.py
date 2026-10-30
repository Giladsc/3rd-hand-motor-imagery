"""Artifact gate and decision thresholding for the live loop.

Both functions used to live in ``src/live_helpers.py``, where ``gate_chunk``
referenced five module-level constants that were defined only in the notebook -
importing the module and calling it raised ``NameError``. The thresholds now
arrive through :class:`~src.live.config.LiveConfig`, so the function is
callable, testable, and configurable from one place.
"""

import numpy as np

from .config import UV2V


def gate_chunk(data_volts, config):
    """Decide whether a chunk is clean enough to classify.

    Three failure modes, checked per channel, because they need different
    tests: a large deflection (movement, electrode pop), a flatline
    (disconnected electrode), and a high-variance burst (EMG/clenching).

    Parameters
    ----------
    data_volts : ndarray, shape (n_channels, n_samples)
        Chunk in VOLTS, matching MNE's convention.
    config : LiveConfig
        Supplies ``max_abs_uv``, ``min_std_uv``, ``max_std_uv``,
        ``max_bad_frac``.

    Returns
    -------
    accept : bool
    reason : str or None
        Human-readable rejection reason, ``None`` when accepted.

    Notes
    -----
    The chunk is rejected on the FRACTION of bad channels, not on any single
    one. A single noisy electrode is common and survivable - the spatial filter
    can absorb it - whereas a fifth of the montage going bad at once means the
    participant moved, and the prediction would be meaningless.
    """
    data_volts = np.asarray(data_volts)
    if data_volts.ndim != 2 or data_volts.size == 0:
        return False, 'reject: empty or malformed chunk'

    abs_max = np.max(np.abs(data_volts), axis=1)
    stds = np.std(data_volts, axis=1, ddof=0)

    bad_amplitude = abs_max > (config.max_abs_uv * UV2V)
    bad_flat = stds < (config.min_std_uv * UV2V)
    bad_emg = stds > (config.max_std_uv * UV2V)
    bad = bad_amplitude | bad_flat | bad_emg

    bad_frac = float(bad.mean())
    if bad_frac > config.max_bad_frac:
        dominant = max(
            (('amplitude', int(bad_amplitude.sum())),
             ('flatline', int(bad_flat.sum())),
             ('emg', int(bad_emg.sum()))),
            key=lambda pair: pair[1])
        return False, ('reject: %.1f%% of channels bad (mostly %s)'
                       % (bad_frac * 100, dominant[0]))
    return True, None


def check_thresholds(decision_values, thresholds, labels):
    """Turn per-class decision-function values into one label.

    An alternative to ``argmax`` for the cases where "none of the above" is a
    legitimate answer: a class only wins if it clears its own threshold, so the
    effector can be left alone when no intention is confidently present.

    Returns ``'Nothing'`` when nothing clears, and ``'Indecisive'`` when several
    do. Both leave the effector where it is, but keeping them distinct matters:
    one says the evidence was absent, the other says it was contradictory, and
    they point at different problems. Neither is the same as decoding rest -
    ``'FixatedRest'`` is a trained class that has to clear its own threshold
    like any other, so an abstention must never be read as one.
    """
    decision_values = np.atleast_2d(np.asarray(decision_values))
    thresholds = np.asarray(thresholds)
    if decision_values.shape[1] != thresholds.shape[0]:
        raise ValueError(
            'decision_values has %d classes but %d thresholds were given'
            % (decision_values.shape[1], thresholds.shape[0]))
    if len(labels) != thresholds.shape[0]:
        raise ValueError(
            'labels has %d entries but %d thresholds were given'
            % (len(labels), thresholds.shape[0]))

    results = []
    for row in decision_values > thresholds:
        winners = [labels[i] for i, above in enumerate(row) if above]
        if not winners:
            results.append('Nothing')
        elif len(winners) == 1:
            results.append(winners[0])
        else:
            results.append('Indecisive')
    return results
