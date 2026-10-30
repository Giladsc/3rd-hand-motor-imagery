"""
Automatic bad-channel detection, cohort-wide.

WHY THIS EXISTS. ``preprocessing.get_subject_bad_electrodes`` is a hand-written dict and
only some subjects have an entry, so "no bad electrodes were defined" means *nobody looked*,
not "this recording is clean". A subject whose bads are unlisted keeps a loud electrode,
which after the average reference sits in every channel (see the ASR warning in
``preprocessing.apply_asr``); a subject whose bads ARE listed loses those channels entirely,
so the cohort enters the classifier with different channel counts. This module produces the
list; ``InterpolateBads`` is what stops the drop.

WHAT IT IS NOT. ASR is not a channel detector - it corrects transient artifacts, and a single
bad channel derails its calibration, so it plays no part here. ``PerformAsr`` is a separate,
orthogonal switch.

THREE METHODS, ONE OF WHICH DECIDES. Each records which criterion fired, because a bare list of
channel names cannot be reviewed. All three are published and parameterised, so a result can be
reproduced from this file plus the pinned versions - no hand curation anywhere in the chain:

  pyprep    NoisyChannels.find_all_bads() - deviation, correlation, predictability (RANSAC),
            SNR, high-frequency noise, dropout, flat/NaN. Bigdely-Shamlo et al. 2015, i.e. a
            published standard rather than our own assembly. THIS ONE DECIDES: 'bads' is its
            union over a subject's recordings.
  ransac    autoreject.Ransac over fixed-length epochs: predicts each channel from random
            subsets by spherical splines and flags the poorly predicted. Advisory, and the
            method closest to the question interpolation actually asks - can this channel be
            reconstructed from its neighbours?
  lof       mne.preprocessing.find_bad_channels_lof - Local Outlier Factor over the channel x
            channel distance matrix (Kumaravel et al. 2022). Advisory. Needs MNE >= 1.7.
  metrics   flat / amplitude / isolated, computed here. NOT a voting method (see METHOD_ORDER):
            its thresholds are ours rather than a paper's, and PREP implements the same three
            ideas per window. Kept as diagnostic columns only.

The advisory methods are kept because their DISAGREEMENTS are the reviewable signal: LOF
measures dissimilarity, RANSAC measures predictability. Measured over this cohort: pyprep and
RANSAC agree at Jaccard 0.43, while LOF agrees with either at 0.11-0.27 - the two families are
asking different questions, which is the point of keeping both.

TODO - PREP's full robust reference. ``NoisyChannels`` judges whatever reference it is handed,
and we hand it an ordinary average reference, which a bad channel pulls: every other channel
inherits a fraction of it, which shrinks the contrast that flags it. PREP's ``PrepPipeline``
instead iterates - detect, exclude, re-reference, re-detect - so the reference converges on the
good channels only, and it removes line noise first. That is the more faithful procedure and
would mainly change the marginal cases; it is deferred because it costs roughly 4 h for this
cohort against ~2 h here. Revisit if the marginal channels matter to a published result.

MNE VERSION. The analysis environment is pinned at MNE 1.6.1, which has no
find_bad_channels_lof, and every cached epoch file and published result was preprocessed with
it. So this module runs in a SEPARATE environment (which is also the only place pyprep is
installed) and writes a JSON; nothing it touches preprocesses training data. Read-only by
construction: it never calls load_or_build_epochs (see the epoch-cache overwrite hazard) and
never writes under Analysis/. Build that environment from requirements-scan.txt
(``python -m venv .venv-scan``, then ``pip install -r requirements-scan.txt``) and run
it as::

    .venv-scan/Scripts/python.exe -m IPython <script>

with the venv's own site-packages put ahead of the inherited ones on sys.path, because
``-m IPython`` inserts the base environment at index 1 and that shadows the newer MNE::

    import sys, sysconfig
    sys.path.insert(0, sysconfig.get_paths()['purelib'])
    sys.path.insert(0, r"<repo root>")

DETECTION RUNS ON AVERAGE-REFERENCED DATA. The amplifier references to FCz, so before
re-referencing a channel's amplitude partly measures its DISTANCE FROM FCz: on S08 the eight
quietest channels sat 4.2 cm from FCz against 11.0 cm for the montage (corr = 0.47), which
flagged FC1/FC2/Cz/C1/C2 - channels correlating 0.84-0.92 with their neighbours, i.e. healthy
ones. The average reference removes that geometry. See the TODO above for what it costs.
"""

import json
from datetime import date
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from .analysis_common import (ELECTRODE_GROUP_NAMES, ELECTRODE_GROUPS, list_subjects,
                              project_paths, subject_files)
from .preprocessing import (apply_montage_and_reference, fix_channel_names_for_subject,
                            get_subject_bad_electrodes, load_montage,
                            load_reviewed_bad_channels, read_raw_xdf,
                            standardize_event_labels)

#%%
# ============================================================
# Thresholds. Deliberately loose: this list is REVIEWED before anything uses it, so a false
# positive costs a glance while a false negative costs a contaminated cohort.
# ============================================================

MIN_MNE_VERSION = (1, 7)     # find_bad_channels_lof was added in 1.7
LOF_N_NEIGHBORS = 20         # MNE's default
# MNE's rule is |negative_outlier_factor| >= threshold, and its default of 1.5 flags about a
# THIRD of this 64-channel montage: the peripheral ring (Fp*, AF*, T*, TP*, PO*, Iz) is
# genuinely less similar to its neighbours than a central channel is, and LOF scores exactly
# that dissimilarity. 2.5 keeps the channels that stand out from the periphery itself. The
# scores are threshold-independent and stored per channel, so a review can re-threshold with
# lof_flags_at() instead of rescanning.
LOF_THRESHOLD = 2.5
LOF_SWEEP = (1.5, 2.0, 2.5, 3.0)
FLAT_ABS_STD_V = 1e-7        # 0.1 uV
FLAT_RATIO = 0.01            # ... or under 1% of the median channel
AMPLITUDE_Z = 4.0            # robust z of log(std), both tails
ISOLATED_CORR = 0.4          # best |corr| with any other channel
RANSAC_EPOCH_S = 2.0         # fixed-length epochs RANSAC is fitted on
RANSAC_DECIMATE = 2          # 500 -> 250 Hz; the data is already low-passed at 100 Hz, so
                             # this is alias-free and roughly halves the cost
RANSAC_MIN_CORR = 0.75       # autoreject's default
RANSAC_SEED = 42
RANSAC_QC_SEED = 42          # pass-2 QC epochs / NoisyChannels
MAX_BAD_FRACTION = 0.2       # above this, distrust the detector rather than the subject
DETECT_BAND = (1.0, 100.0)   # what the metrics see; the notch takes out line noise
NOTCH_HZ = 50.0
CONFIG_NAME = 'bad_channels.json'

# 'metrics' is deliberately NOT here: every criterion it implements has a published
# counterpart in PREP (flat -> bad_by_flat/dropout, amplitude -> bad_by_deviation, isolated ->
# bad_by_correlation), computed there per 1-second window instead of once over the whole
# recording, and with constants that come from the paper rather than from us. It stays
# importable, and its std / robust_z / best_corr columns still ride along in the metrics frame
# as the cheap explanation of WHY something was flagged - it just no longer votes.
METHOD_ORDER = ('pyprep', 'ransac', 'lof')
DECIDING_METHOD = 'pyprep'   # whose union becomes 'bads'; the rest advise

# The channels the classifier actually sees. Detection still runs on the WHOLE montage - LOF
# and RANSAC need it, and a bad channel anywhere contaminates the average reference and any
# interpolation - but a flag inside this group is the one that changes a decoding result, so
# the two are reported apart.
ANALYSIS_GROUP = tuple(elec for group in ELECTRODE_GROUP_NAMES.split('+')
                       for elec in ELECTRODE_GROUPS[group])


def _require_lof():
    """The newer-MNE import, with the actionable error instead of an ImportError."""
    try:
        from mne.preprocessing import find_bad_channels_lof
    except ImportError as err:
        raise RuntimeError(
            f"mne.preprocessing.find_bad_channels_lof needs MNE >= "
            f"{'.'.join(map(str, MIN_MNE_VERSION))}; this interpreter has {mne.__version__} "
            f"from {Path(mne.__file__).parent}. Run this in the scan environment "
            f"(requirements-scan.txt) with its site-packages first on sys.path "
            f"- see the module docstring.") from err
    return find_bad_channels_lof


def _require_pyprep():
    """Same, for pyprep - which is installed in the scan environment only."""
    try:
        from pyprep.find_noisy_channels import NoisyChannels
    except ImportError as err:
        raise RuntimeError(
            "pyprep is not installed in this interpreter. It lives in the scan environment "
            "only (requirements-scan.txt) so that the analysis environment stays "
            "pinned - see the module docstring.") from err
    return NoisyChannels


#%%
# ============================================================
# One recording, one method
# ============================================================

def prepare_raw_for_detection(xdf_file, subject, paths=None, average_reference=True):
    """
    A recording ready to be judged: montage set, average-referenced, 1-100 Hz + 50 Hz notch,
    NO channels dropped.

    Average-referenced on purpose - see the module docstring for the FCz-geometry measurement
    that forced it, and the TODO about PREP's robust reference.

    Reuses ``apply_montage_and_reference`` rather than repeating its load-bearing order, so
    the positions the metrics see are the ones the pipeline produces. ``bad_electrodes`` is
    emptied on purpose: a detector handed the answer cannot check it.
    """
    paths = paths or project_paths()
    raw = standardize_event_labels(
        fix_channel_names_for_subject(read_raw_xdf(xdf_file), subject))
    if 'ACC_X' in raw.ch_names:
        raw.drop_channels(['ACC_X', 'ACC_Y', 'ACC_Z'])
    raw, _ = apply_montage_and_reference(
        raw, load_montage(paths.root),
        {'AddRefChannel': False, 'PerformAvgRef': average_reference,
         'bad_electrodes': set()})
    raw.filter(*DETECT_BAND, verbose='error')
    raw.notch_filter(NOTCH_HZ, verbose='error')
    return raw


def detect_with_metrics(raw):
    """
    The three cheap robust criteria. Returns ``(reasons, metrics)``.

    ``metrics`` is a per-channel frame (std, robust z, best correlation), so a review can see
    how far past a line a channel actually was rather than only that it was.
    """
    picks = mne.pick_types(raw.info, eeg=True)
    names = [raw.ch_names[i] for i in picks]
    data = raw.get_data(picks=picks)

    std = data.std(axis=1)
    median_std = float(np.median(std))
    # log(std) so both tails are symmetric; MAD so one dead channel cannot set the scale
    with np.errstate(divide='ignore'):
        log_std = np.log(np.where(std > 0, std, np.nan))
    centre = np.nanmedian(log_std)
    mad = np.nanmedian(np.abs(log_std - centre))
    scale = 1.4826 * mad if mad > 0 else np.nan
    robust_z = ((log_std - centre) / scale if np.isfinite(scale)
                else np.full(len(names), np.nan))

    corr = np.corrcoef(data)
    np.fill_diagonal(corr, np.nan)
    best_corr = np.nanmax(np.abs(corr), axis=1)

    reasons = {}
    for i, name in enumerate(names):
        flags = []
        if std[i] < FLAT_ABS_STD_V or std[i] < FLAT_RATIO * median_std:
            flags.append('flat')
        if np.isfinite(robust_z[i]) and abs(robust_z[i]) > AMPLITUDE_Z:
            flags.append('amplitude')
        if np.isfinite(best_corr[i]) and best_corr[i] < ISOLATED_CORR:
            flags.append('isolated')
        if flags:
            reasons[name] = flags

    metrics = pd.DataFrame({
        'channel': names,
        'std_uv': std * 1e6,
        'std_ratio': std / median_std if median_std else np.nan,
        'robust_z': robust_z,
        'best_corr': best_corr,
    }).set_index('channel')
    return reasons, metrics


def detect_with_lof(raw, threshold=LOF_THRESHOLD):
    """LOF. Returns ``(reasons, scores)``; scores are |negative outlier factor| per channel."""
    find_bad_channels_lof = _require_lof()
    picks = mne.pick_types(raw.info, eeg=True)
    names = [raw.ch_names[i] for i in picks]
    bads, scores = find_bad_channels_lof(
        raw, n_neighbors=LOF_N_NEIGHBORS, picks=picks, threshold=threshold,
        return_scores=True, verbose='error')
    # |score|, which is the quantity MNE thresholds; higher = more of an outlier
    scores = pd.Series(np.abs(np.asarray(scores, dtype=float)), index=names, name='lof_score')
    return {ch: ['lof'] for ch in bads}, scores


def detect_with_ransac(raw, epoch_s=RANSAC_EPOCH_S, decimate=RANSAC_DECIMATE,
                       min_corr=RANSAC_MIN_CORR, seed=RANSAC_SEED):
    """
    autoreject's RANSAC over fixed-length epochs.

    FIXED-LENGTH, not task epochs: a channel is bad for wall-clock reasons, and the breaks
    between trials are as much a part of the recording as the trials. Decimated rather than
    resampled - the data is already low-passed at 100 Hz, so dropping every other sample is
    alias-free and halves the cost of the spline fits.
    """
    from autoreject import Ransac
    epochs = mne.make_fixed_length_epochs(raw, duration=epoch_s, preload=True, verbose='error')
    epochs.pick('eeg', verbose='error')
    if decimate and decimate > 1:
        epochs.decimate(decimate, verbose='error')
    ransac = Ransac(min_corr=min_corr, random_state=seed, n_jobs=1, verbose=False)
    ransac.fit(epochs)
    return {ch: ['ransac'] for ch in ransac.bad_chs_}


def detect_with_pyprep(raw, seed=RANSAC_SEED, ransac=True):
    """
    PREP's NoisyChannels - the method that decides.

    ``find_all_bads`` runs every PREP criterion including its own RANSAC. ``get_bads`` is read
    as a dict so each channel keeps the criteria that flagged it (``pyprep:deviation`` and so
    on) rather than collapsing to a name.
    """
    NoisyChannels = _require_pyprep()
    # NoisyChannels mutates info['bads']; work on a copy so the caller's raw is untouched
    nd = NoisyChannels(raw.copy().pick('eeg', verbose='error'), random_state=seed,
                       do_detrend=False)
    nd.find_all_bads(ransac=ransac)
    reasons = {}
    for criterion, channels in (nd.get_bads(as_dict=True) or {}).items():
        if criterion == 'bad_all':
            continue
        for ch in channels or []:
            reasons.setdefault(ch, []).append(
                f"pyprep:{str(criterion).replace('bad_by_', '')}")
    return reasons


def detect_bad_channels(raw, methods=METHOD_ORDER, lof_threshold=LOF_THRESHOLD):
    """
    Run the selected methods over one recording.

    Returns ``{'by_method': {method: {channel: [reason, ...]}}, 'metrics': DataFrame}``. The
    metrics frame always carries the cheap columns and the LOF score when LOF ran, so a review
    can re-threshold either without touching the EEG again.
    """
    by_method, metrics, lof_scores = {}, None, None
    for method in methods:
        if method == 'metrics':
            by_method['metrics'], metrics = detect_with_metrics(raw)
        elif method == 'lof':
            by_method['lof'], lof_scores = detect_with_lof(raw, lof_threshold)
        elif method == 'ransac':
            by_method['ransac'] = detect_with_ransac(raw)
        elif method == 'pyprep':
            by_method['pyprep'] = detect_with_pyprep(raw, seed=RANSAC_SEED)
        else:
            raise ValueError(f"unknown method {method!r}; known: {METHOD_ORDER}")
    if metrics is None:
        _, metrics = detect_with_metrics(raw)
    # joined LAST, not inside the loop: 'metrics' runs after 'lof' in METHOD_ORDER and
    # rebuilds the frame, which silently dropped the lof_score column (and emptied the
    # stored sweep) when the join happened early.
    if lof_scores is not None:
        metrics = metrics.join(lof_scores)
    return {'by_method': by_method, 'metrics': metrics}


def lof_flags_at(metrics, threshold):
    """
    Channels a given LOF threshold would flag, from stored scores - no rescan.

    Same rule as MNE (``|negative_outlier_factor| >= threshold``), applied to the
    ``lof_score`` column, which already holds the absolute value.
    """
    if 'lof_score' not in metrics:
        return []
    return sorted(metrics.index[metrics['lof_score'] >= threshold])


#%%
# ============================================================
# Evidence -> verdict. What the TFR pipeline acts on.
# ============================================================

# Channels whose abnormality is usually OCULAR rather than electrical. A confirmed bad here,
# reached only through the eye-driven `lof + noise` rule, becomes provisional rather than
# permanent: blinks are what make these channels outliers, and dropping them before ICA would
# remove the very signal ICA needs to isolate the eye components.
FRONTAL_EYE_CHANNELS = ('Fp1', 'Fp2', 'Fpz', 'AF3', 'AF4', 'AF7', 'AF8', 'AFz')

# pyprep criteria that are evidence of NOISE as opposed to unpredictability. 'SNR' is itself
# correlation ∩ hf_noise, so it is a conjunction already.
NOISE_CRITERIA = ('deviation', 'hf_noise', 'psd', 'correlation')
# Evidence of an ELECTRICAL problem rather than of ocular activity. A blink raises a frontal
# channel's amplitude (deviation), reshapes its spectrum (psd), makes it an outlier (lof) and
# decorrelates it from its neighbours (correlation) - none of which means the electrode failed.
# These do.
ELECTRICAL_FAILURE_CRITERIA = ('nan', 'flat', 'dropout', 'hf_noise', 'SNR', 'ransac')
HARD_FAILURE_CRITERIA = ('nan', 'flat', 'dropout')

# Bumped whenever the rules below change, and recorded in the cache meta and the config, so a
# channel set can be traced to the rule version that produced it.
BAD_CHANNEL_POLICY = 'evidence-rules-v1'


def classify_channel(criteria, lof=False, ransac_pair=False, amplitude_persistent=False):
    """
    Turn one channel's evidence into a verdict. Returns ``(verdict, rules)``.

    ``verdict`` is 'bad', 'strong_suspect', 'suspect' or 'good'; ``rules`` names every rule that
    fired, so a decision can be read back rather than re-derived.

    Parameters
    ----------
    criteria : iterable of str
        pyprep criteria WITHOUT the 'pyprep:' prefix - 'deviation', 'correlation', 'hf_noise',
        'psd', 'SNR', 'ransac', 'dropout', 'flat', 'nan'.
    lof : bool
        mne's Local Outlier Factor flagged it.
    ransac_pair : bool
        pyprep's ``bad_by_ransac`` AND ``autoreject.Ransac`` both flagged it. NOT sufficient on
        its own: autoreject's RANSAC implements PREP's, so the two are one method twice, and
        agreement can just mean both dislike the montage geometry - FT9 is RANSAC-bad in 17 of
        20 subjects here. It needs a non-RANSAC criterion to become bad.
    amplitude_persistent : bool
        ``annotate_amplitude`` returned this channel in its ``bads`` rather than as annotations,
        i.e. it breached the amplitude criterion for more than ``bad_percent`` of the recording.
    """
    criteria = set(criteria)
    noise = criteria.intersection(NOISE_CRITERIA)
    rules = []

    if criteria.intersection(HARD_FAILURE_CRITERIA):
        rules.append('hard-failure')
    # 'another independent criterion' - anything that is not deviation itself
    if 'deviation' in criteria and (criteria - {'deviation'} or lof or ransac_pair
                                    or amplitude_persistent):
        rules.append('deviation+other')
    if 'SNR' in criteria:
        rules.append('snr(hf+corr)')
    if ransac_pair and noise:
        rules.append('ransac-pair+noise')
    if lof and noise:
        rules.append('lof+noise')
    if amplitude_persistent and (noise or lof or ransac_pair):
        rules.append('amplitude-persistent+other')
    if rules:
        return 'bad', rules

    if ransac_pair:
        return 'strong_suspect', ['ransac-pair-alone']
    single = sorted(criteria) + (['lof'] if lof else []) + (
        ['amplitude-persistent'] if amplitude_persistent else [])
    if single:
        return 'suspect', [f'{name}-alone' for name in single]
    return 'good', []


def channel_states(entry, frontal=FRONTAL_EYE_CHANNELS):
    """
    One subject's channels split into the three states the TFR pipeline needs.

    Only ``permanent_bad_preica`` reaches ``raw.info['bads']``. MNE drops those from the average
    reference and from ``ICA.fit``, so a channel kept for the decomposition must NOT be marked
    bad - which is exactly why the eye-provisional channels are a separate state rather than a
    comment on the bad list.

    Returns ``{'permanent_bad_preica': [...], 'provisional_eye_bad': [...],
    'strong_suspect': [...], 'suspect': [...], 'verdicts': {channel: (verdict, rules)}}``.

    ``entry`` is one subject's block of ``configs/bad_channels.json``.
    """
    by_method = entry.get('by_method') or {}
    pyprep_ransac = {ch for ch, flags in (entry.get('reasons') or {}).items()
                     if 'pyprep:ransac' in flags}
    ar_ransac = set(by_method.get('ransac') or ())
    lof_flagged = set(by_method.get('lof') or ())
    persistent = set(entry.get('amplitude_persistent') or ())

    states = {'permanent_bad_preica': [], 'provisional_eye_bad': [],
              'strong_suspect': [], 'suspect': [], 'verdicts': {}}
    channels = set(entry.get('reasons') or ()) | lof_flagged | ar_ransac | persistent
    for channel in sorted(channels):
        criteria = {flag.split(':', 1)[1]
                    for flag in (entry.get('reasons') or {}).get(channel, [])
                    if flag.startswith('pyprep:')}
        verdict, rules = classify_channel(
            criteria,
            lof=channel in lof_flagged,
            ransac_pair=channel in pyprep_ransac and channel in ar_ransac,
            amplitude_persistent=channel in persistent)
        states['verdicts'][channel] = (verdict, rules)
        if verdict == 'bad':
            # A frontal channel with NO electrical-failure evidence is provisional, not
            # permanent. Every criterion behind such a flag - deviation, psd, lof, correlation -
            # is something a BLINK produces at an Fp/AF site, and dropping the channel before ICA
            # would remove the very signal the decomposition needs to isolate the eye components.
            # Measured on this cohort: 7 of 20 subjects had a frontal channel dropped pre-ICA and
            # 11 of those 12 channels had no electrical evidence at all. Hard failure or an
            # electrical criterion still drops it - S17's AF4 (ransac-pair) is the one that stays.
            electrical = criteria.intersection(ELECTRICAL_FAILURE_CRITERIA)
            if channel in frontal and not electrical:
                states['provisional_eye_bad'].append(channel)
            else:
                states['permanent_bad_preica'].append(channel)
        elif verdict == 'strong_suspect':
            states['strong_suspect'].append(channel)
        elif verdict == 'suspect':
            states['suspect'].append(channel)
    return states


#%%
# ============================================================
# Pass 2: adjudicating the suspects, on ICA-cleaned data
# ============================================================

QC_EPOCH_S = 5.0        # temporary fixed-length epochs, for autoreject.Ransac only


def adjudicate_suspects(raw_clean, states, params_dict=None, seed=RANSAC_QC_SEED,
                        epoch_s=QC_EPOCH_S):
    """
    Re-examine ONLY the suspects (and the eye-provisional channels) on ICA-cleaned data.

    NOT a second full detection. Pass-1 BADs stay bad: they are already out of the average
    reference and out of the decomposition, and re-running the whole classifier here would
    compare two things measured on different data. What pass 2 answers is the one question pass
    1 cannot: a frontal channel that looked abnormal because of blinks should look ordinary once
    the eye components are gone, whereas a failing electrode still fails.

    READ IT AS ONE-DIRECTIONAL EVIDENCE. Removing components lowers the rank, so every channel
    gets easier to predict from its neighbours - pass 2 is systematically more lenient than pass
    1 by construction. "Still bad here" therefore means something; "clean here" is weak evidence
    on its own, which is why a suspect is promoted only WITH supporting evidence and never
    demoted below its hard-failure criteria.

    ``ransac_qc_epochs`` are temporary 5 s fixed-length epochs, built because
    ``autoreject.Ransac.fit`` takes Epochs, restricted to the candidate channels so a
    permanently broken sensor cannot take part in the spatial prediction, and discarded
    immediately - the experimental epochs are still made once, later.

    Returns ``(verdicts, detail)``: ``verdicts`` maps channel -> 'bad' | 'good', ``detail``
    carries the pass-2 evidence per channel.
    """
    from autoreject import Ransac
    from pyprep.find_noisy_channels import NoisyChannels

    candidates = sorted(set(states['suspect']) | set(states['strong_suspect'])
                        | set(states['provisional_eye_bad']))
    if not candidates:
        return {}, {'candidates': [], 'note': 'nothing to adjudicate'}

    permanent = list(states['permanent_bad_preica'])
    # pyprep excludes info['bads'] itself, which is what we want for the permanent failures;
    # reject_by_annotation goes on the CONSTRUCTOR - passing it to find_all_bads() is ignored
    # (pyprep's own source: "applied in __init__").
    probe = raw_clean.copy()
    probe.info['bads'] = permanent
    noisy = NoisyChannels(probe, random_state=seed, do_detrend=False,
                          reject_by_annotation='omit')
    noisy.find_all_bads(ransac=True)
    pyprep_flags = {}
    for criterion, channels in (noisy.get_bads(as_dict=True) or {}).items():
        if criterion == 'bad_all':
            continue
        for channel in channels or []:
            pyprep_flags.setdefault(channel, []).append(str(criterion).replace('bad_by_', ''))

    # RANSAC needs epochs, and must not lean on channels already known to be broken
    qc = mne.make_fixed_length_epochs(raw_clean, duration=epoch_s, preload=True, verbose='error')
    qc.pick([ch for ch in qc.ch_names if ch not in permanent], verbose='error')
    qc.drop_bad(verbose='error')
    ransac = Ransac(min_corr=RANSAC_MIN_CORR, random_state=seed, n_jobs=1, verbose=False)
    ransac.fit(qc)
    ar_ransac = set(ransac.bad_chs_)
    del qc

    verdicts, detail = {}, {}
    for channel in candidates:
        criteria = set(pyprep_flags.get(channel, ()))
        verdict, rules = classify_channel(
            criteria, lof=False,                      # LOF needs MNE >= 1.7; pass 1 only
            ransac_pair='ransac' in criteria and channel in ar_ransac)
        # only a 'bad' verdict promotes; 'suspect' or 'strong_suspect' here means the pass-1
        # abnormality did not survive with support, so the channel is kept
        verdicts[channel] = 'bad' if verdict == 'bad' else 'good'
        detail[channel] = {'pass2_criteria': sorted(criteria),
                           'pass2_ar_ransac': channel in ar_ransac,
                           'pass2_verdict': verdict, 'rules': rules,
                           'was': ('provisional_eye_bad' if channel in states['provisional_eye_bad']
                                   else 'strong_suspect' if channel in states['strong_suspect']
                                   else 'suspect')}
    return verdicts, {'candidates': candidates, 'per_channel': detail,
                      'n_promoted': sum(v == 'bad' for v in verdicts.values())}


#%%
# ============================================================
# One subject, then the cohort
# ============================================================

def scan_subject(subject, paths=None, methods=METHOD_ORDER, lof_threshold=LOF_THRESHOLD,
                 verbose=True):
    """
    Scan every recording of one subject and UNION each method's flags across them.

    Union, because the analyses concatenate a subject's files into one epochs object: a
    channel that is bad in one recording cannot be kept for the others. Which recording
    flagged what stays in ``per_recording``, so a review can tell one bad run from a bad
    electrode. Returns ``(result, metrics_by_file)``.
    """
    paths = paths or project_paths()
    files = subject_files(subject, paths)
    per_recording, metrics_by_file = {}, {}
    union = {method: {} for method in methods}
    worst_lof, sweep = {}, {thr: set() for thr in LOF_SWEEP}
    n_eeg = 0

    for xdf_file in files:
        raw = prepare_raw_for_detection(xdf_file, subject, paths)
        found = detect_bad_channels(raw, methods, lof_threshold)
        by_method, metrics = found['by_method'], found['metrics']
        n_eeg = len(mne.pick_types(raw.info, eeg=True))
        del raw

        per_recording[xdf_file.name] = {
            method: {ch: sorted(flags) for ch, flags in sorted(reasons.items())}
            for method, reasons in by_method.items()}
        metrics_by_file[xdf_file.name] = metrics
        for method, reasons in by_method.items():
            for ch, flags in reasons.items():
                union[method].setdefault(ch, set()).update(flags)
        # the worst score each channel reached, so a review can re-threshold offline
        for ch, score in metrics.get('lof_score', pd.Series(dtype=float)).items():
            worst_lof[ch] = max(worst_lof.get(ch, 0.0), float(score))
        for thr in LOF_SWEEP:
            sweep[thr].update(lof_flags_at(metrics, thr))
        if verbose:
            for method in methods:
                listed = ', '.join(
                    f"{ch}({'+'.join(sorted(f))})"
                    for ch, f in sorted(by_method.get(method, {}).items())) or '-'
                print(f"  [{subject}] {xdf_file.name} {method:>7}: {listed}")

    deciding = sorted(union.get(DECIDING_METHOD, {}))
    all_flagged = sorted({ch for reasons in union.values() for ch in reasons})
    votes = {ch: sum(1 for reasons in union.values() if ch in reasons) for ch in all_flagged}
    reasons_merged = {ch: sorted({flag for reasons in union.values()
                                  for flag in reasons.get(ch, ())})
                      for ch in all_flagged}
    fraction = len(deciding) / n_eeg if n_eeg else 0.0

    result = {
        # 'bads' is what the pipeline would read once reviewed - pyprep's list alone
        'bads': deciding,
        'bads_in_group': [ch for ch in deciding if ch in ANALYSIS_GROUP],
        'deciding_method': DECIDING_METHOD,
        'by_method': {method: sorted(reasons) for method, reasons in union.items()},
        'reasons': reasons_merged,
        'votes': dict(sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))),
        # flagged by an advisory method but NOT by the decider: the disagreements to review
        'advisory_only': [ch for ch in all_flagged if ch not in set(deciding)],
        'per_recording': per_recording,
        'n_recordings': len(files),
        'n_eeg_channels': n_eeg,
        'fraction_flagged': round(fraction, 3),
        'suspect_detector': bool(fraction > MAX_BAD_FRACTION),
        'lof_threshold': lof_threshold,
        'lof_sweep': {str(thr): sorted(chans) for thr, chans in sweep.items()},
        'worst_lof_score': {ch: round(score, 2) for ch, score in
                            sorted(worst_lof.items(), key=lambda kv: -kv[1])},
        'manual': sorted(get_subject_bad_electrodes(subject) or []),
        'detected': date.today().isoformat(),
        'mne_version': mne.__version__,
        'reviewed': False,
        'note': '',
    }
    if result['suspect_detector'] and verbose:
        print(f"  !! [{subject}] {len(deciding)}/{n_eeg} channels flagged "
              f"({100 * fraction:.0f}%) - review the detector, not just the subject")
    return result, metrics_by_file


def _agreement_matrix(results, methods=METHOD_ORDER):
    """
    Jaccard overlap between every pair of methods, pooled over the cohort.

    Pooled over (subject, channel) pairs rather than averaged per subject, so a subject with
    no flags at all cannot count as perfect agreement.
    """
    sets = {method: {(s, ch) for s, r in results.items()
                     for ch in (r.get('by_method', {}).get(method) or [])}
            for method in methods}
    frame = pd.DataFrame(index=list(methods), columns=list(methods), dtype=float)
    for a in methods:
        for b in methods:
            union = sets[a] | sets[b]
            frame.loc[a, b] = len(sets[a] & sets[b]) / len(union) if union else np.nan
    return frame


def scan_cohort(subjects=None, paths=None, methods=METHOD_ORDER, lof_threshold=LOF_THRESHOLD,
                write=True, out_path=None):
    """
    Scan the cohort, print the per-method table, the agreement matrix and the diff against the
    hand-written list, and write ``configs/bad_channels.json``.

    Written with ``reviewed: False``, and ``load_reviewed_bad_channels`` skips unreviewed
    entries - so this call cannot change a run on its own. Returns ``(results, summary_df)``.
    """
    paths = paths or project_paths()
    subjects = (list_subjects(paths) if subjects is None
                else [subjects] if isinstance(subjects, str) else list(subjects))
    out_path = Path(out_path) if out_path else Path(paths.root) / 'configs' / CONFIG_NAME

    results, rows = {}, []
    for i, subject in enumerate(subjects, 1):
        print(f"\n[{i}/{len(subjects)}] {subject}", flush=True)
        try:
            result, _ = scan_subject(subject, paths, methods, lof_threshold)
        except Exception as err:            # one unreadable recording is not fatal
            print(f"  !! [{subject}] scan failed: {type(err).__name__}: {err}")
            results[subject] = {'error': f'{type(err).__name__}: {err}', 'bads': [],
                                'reviewed': False}
            continue
        results[subject] = result
        decided, manual = set(result['bads']), set(result['manual'])
        row = {'subject': subject, 'n_files': result['n_recordings'],
               'decided': '|'.join(sorted(decided)),
               'in_group': '|'.join(result['bads_in_group'])}
        for method in methods:
            row[method] = '|'.join(result['by_method'].get(method, []))
        row.update({'advisory_only': '|'.join(result['advisory_only']),
                    'manual': '|'.join(sorted(manual)),
                    'agree': '|'.join(sorted(decided & manual)),
                    'missed_by_detector': '|'.join(sorted(manual - decided)),
                    'suspect': result['suspect_detector']})
        rows.append(row)

    summary = pd.DataFrame(rows)
    if len(summary):
        print(f"\n{'=' * 78}\nPer method, and what {DECIDING_METHOD} decided\n{'=' * 78}")
        with pd.option_context('display.width', 260, 'display.max_colwidth', 55):
            print(summary.to_string(index=False))

        print(f"\n{'=' * 78}\nPairwise agreement (Jaccard over subject x channel flags)\n{'=' * 78}")
        print(_agreement_matrix(results, methods).round(2).to_string())

        every = [ch for r in results.values() for ch in r.get('bads', [])]
        print(f"\nmost often decided bad:",
              ', '.join(f'{ch} x{n}' for ch, n in
                        pd.Series(every).value_counts().head(10).items()) or '-')
        agreed = [ch for r in results.values()
                  for ch, n in (r.get('votes') or {}).items() if n == len(methods)]
        print(f"flagged by ALL {len(methods)} methods:",
              ', '.join(f'{ch} x{n}' for ch, n in
                        pd.Series(agreed).value_counts().head(10).items()) or '-')

        print("\nchannels per subject at each LOF threshold "
              f"(the run used {lof_threshold}):")
        for thr in LOF_SWEEP:
            counts = [len(r.get('lof_sweep', {}).get(str(thr), []))
                      for r in results.values() if 'error' not in r]
            if counts:
                print(f"  {thr:>4}: median {int(np.median(counts))}, "
                      f"range {min(counts)}-{max(counts)} of "
                      f"{max(r.get('n_eeg_channels', 0) for r in results.values())} channels")

        missed = summary[summary.missed_by_detector != '']
        if len(missed):
            print(f"\n  !! {DECIDING_METHOD} did not flag {len(missed)} hand-listed channel "
                  f"set(s):")
            for _, row in missed.iterrows():
                print(f"     {row.subject}: {row.missed_by_detector}")
            print("     The manual list is not ground truth, but each of these is worth a look.")

    if write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=1))
        print(f"\n  saved {out_path}")
        print("  Nothing reads it until 'reviewed' is set to true for a subject.")
    return results, summary


def reviewed_bad_channels(config_path=None):
    """
    What the PIPELINE will actually use from this file, for checking a review took.

    Thin wrapper over ``preprocessing.load_reviewed_bad_channels`` - the same reader
    ``get_subject_bad_electrodes`` calls - rather than a second implementation that could
    disagree with it about what 'reviewed' means.
    """
    return load_reviewed_bad_channels(config_path)
