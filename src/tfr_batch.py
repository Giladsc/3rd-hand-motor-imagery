#%%
"""
Batch per-subject TFR / ERD-ERS pipeline.

Choosing which ICA components to remove is the only step that needs a human, so the
pipeline is split into three stages and the manual decision is written to disk once:

    Stage 1  prepare_subject('S01')            interactive, once per subject
             -> Cache/S01_pre_ica_epochs.fif, Cache/S01_ica.fif, Cache/S01_iclabel.json
             -> Figures/S01/ICA/{components.png, iclabel.png}
             -> shows the component topographies, the sources browser and the
                ICLabel summary so the components can be picked

    Stage 2  record_exclusions('S01', [0, 4, 7], note='blinks + left temporal EMG')
             -> configs/ica_exclusions.json

    Stage 3  run_tfr_batch()                   unattended, all reviewed subjects
             -> TFRs/<subject>_<event>_tfr.h5
             -> Figures/<subject>/TFR/*.png, Figures/<subject>/Contrasts/*.png

Stage 3 reads the cached epochs, so the recorded component indices always refer to
exactly the data ICA was fitted on. Deleting Cache/ is safe; stage 1 rebuilds it.

Driven from notebooks/TFR_Analysis.ipynb.

NOTE: under IPython, importing this module (through ``src.preprocessing``) switches
matplotlib to the Qt backend for interactive figures; a plain interpreter is fine too.
"""

import hashlib
import itertools
import json
import subprocess
import time
import warnings
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mne
from mne.preprocessing import ICA, read_ica
from mne.time_frequency import tfr_multitaper

# NOT imported at module level: src.bad_channels imports src.analysis_common, which imports
# this module, so a top-level import here is circular. The two functions below are needed only
# inside prepare_subject_continuous, by which time every module is built.
from . import params_spec
from . import subject_ids
from .preprocessing import (
    REF_CHANNEL_NAME,
    read_raw_xdf,
    fix_channel_names_for_subject,
    standardize_event_labels,
    EEG_Preprocessing,
    remap_epoch_events_to_standard,
    standard_event_id,
    epochs_to_continuous_raw,
    make_figure_scrollable,
    iclabel_suggested_exclusions,
    plot_iclabel_summary,
    apply_ica_to_epochs,
    annotate_long_breaks,
    annotate_gross_transients,
    assert_breaks_clear_of_epochs,
    filter_edge_seconds,
    load_montage,
    apply_montage_and_reference,
)

#%%
# ============================================================
# Configuration — single source of truth for the TFR pipeline
# ============================================================

ELECTRODE_GROUPS = {
    'FP': ['Fp1', 'Fp2'],
    'AF': ['AF7', 'AF3', 'AFz', 'AF4', 'AF8'],
    'F':  ['F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F8'],
    'FC': ['FT9','FT7','FC5', 'FC3', 'FC1', 'FC2', 'FC4', 'FC6','FT8', 'FT10'],
    'C':  ['T7','C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6','T8'],
    'CP': ['TP9','TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6','TP8', 'TP10'],
    'P':  ['P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8'],
    'PO': ['PO7', 'PO3', 'POz', 'PO4', 'PO8'],
    'O':  ['Oz', 'O2', 'O1', 'Iz']
}

# Every group, i.e. the full 64-channel montage
ELECTRODE_GROUP_NAMES = 'F+AF+FP+PO+O+FC+C+CP+P'

DESIRED_EVENTS = ['MiddleHand', 'RightHand', 'LeftHand', 'FixatedRest']


def default_tfr_params():
    """
    Everything about the TFR itself, as one dict a notebook can edit.

    Split from ``default_params`` (the PREPROCESSING dict) because the two invalidate
    different things: a preprocessing change rebuilds the epoch cache and voids the
    recorded ICA components, while a change in here only recomputes ``TFRs/*.h5`` and
    the figures. Keeping them apart is what lets ``compute_subject_tfrs`` tell a
    harmless re-run from one that needs a fresh ICA review.

    Pure layout (figsizes, fontsizes, colorbar padding, the plot_joint timefreqs) stays
    as module constants below: it changes nothing about the numbers or how they read.
    """
    return {
        # --- spectral estimation ---
        # Frequency resolution in MNE's multitaper TFR is set by the analysis window
        # length in SECONDS:  T = n_cycles / freq,  full bandwidth = time_bandwidth / T.
        #
        # n_cycles = freqs holds T fixed at 1.0 s, so every frequency gets the same
        # +/-2 Hz smoothing: 10 Hz bin -> 8-12 Hz, 20 Hz bin -> 18-22 Hz. Mu and beta
        # stay separable. The old linspace(2.6, 8.4) let T collapse 1.30 s -> 0.25 s,
        # which smeared the 20 Hz bin across 13.2-26.8 Hz and pushed the 34 Hz bin past
        # the 40 Hz low-pass -- i.e. "Alpha" and "Beta" were not separable bands at all.
        'freqs': np.arange(4, 35),      # 4-34 Hz; below ~4 Hz is 1 Hz high-pass roll-off
        'n_cycles': None,               # None -> = freqs, i.e. T = 1.0 s at every freq
        'time_bandwidth': 4.0,          # MNE's default, stated rather than implied
        'decim': 10,                    # 500 -> 50 Hz (20 ms); T=1 s still ~50x oversampled
        'n_jobs': -1,
        'lowpass': 40,                  # applied to the epochs before the TFR

        # --- baseline and windows ---
        # Trial timing: Rest (2-5 s) -> fixation (2.5 s + 0.5-1.5 s jitter) -> cue at
        # t=0. So t in [-3.0, 0) is fixation on EVERY trial. The baseline sits fully
        # inside it with >= 0.5 s (= T/2) of guard at each end, so no wavelet reaches
        # past t=0 (which would pull post-cue power into the reference) or back into Rest.
        'mode': 'logratio',             # log10(power / baseline mean)
        'baseline': (-2, -0.5),
        'active_window': (0.5, 2.5),    # motor-imagery window used for every topomap
        'bands': {'Mu': (8, 13), 'Beta': (13, 30)},

        # --- figures ---
        # Colour limits for 'logratio': a 50% ERD is log10(0.5) = -0.30 and a 2x ERS is
        # +0.30. The old +/-1.5 was carried over from mode='percent' and means +/-31x on
        # a log10 scale, so every panel rendered as flat mid-colour.
        # Measured on the 20-subject rehaul cohort: |logratio| is 0.05 at the median, 0.23 at
        # p95 and 0.31 at p98, so (-0.5, 0.5) sat at the 99.8th percentile - nothing ever
        # saturated and every panel rendered mid-colour. These limits let the top ~2% clip so
        # the structure below it is visible.
        'vlim': (-0.3, 0.3),
        # Percentile of |value| the two AUTOSCALED figures (the subject grid and the
        # grand-average panel) scale to; 'vlim' does not reach either of them. 100 is the
        # max, i.e. nothing clips and no panel's peak can be hidden. Lower it to pull the
        # limits in when a handful of edge channels are setting a scale that leaves every
        # other cell mid-colour.
        # 98, not 100: at 100 a handful of edge cells set the scale for the whole grid, which
        # is the same washing-out in autoscaled form.
        'autoscale_pct': 98,
        'cmap': 'RdBu_r',
        'figure_dpi': 150,

        # --- time-binned topomap grid (stage 4b) ---
        # The binned grid trades the single active_window topomap for a time COURSE:
        # rows = conditions, columns = consecutive short bins. Two things about it are
        # not obvious.
        #
        # It is drawn on a true PERCENT scale - (10**logratio - 1) * 100 - because a
        # colorbar reading '%' has to mean percent. That is a different scale from every
        # other figure here, so 'vlim' deliberately does not reach it; it autoscales
        # through 'autoscale_pct' like the other two group figures.
        #
        # And the bins are NOT independent. The analysis window is T = n_cycles / freq,
        # which resolve_n_cycles holds at 1.0 s at every frequency, so 0.2 s bins share
        # ~80% of the data that produced them. The grid is a smoothed time course sampled
        # every 0.2 s, not five independent samples per second. check_tfr_params prints
        # this with the real numbers whenever the step is shorter than T.
        'time_grid_window': (0.0, 5.0),
        'time_grid_step': 0.2,
        # Time-bin artefacts get their OWN percentile, below autoscale_pct. Their scale pools
        # both bin schemes AND the per-subject grids, whose tails are much wider than the group
        # mean's, so at p98 the group Mu grid rendered at +/-50% when its own p95 is 23% - the
        # lateralised blobs were there but pale. At 95 the top few percent clip and the
        # structure reads. Measured on the 20-subject rehaul cohort: Mu |ERD%| p50 7.1,
        # p90 18.5, p95 23.4, p98 29.1, max 45.1.
        'time_grid_pct': 95,
        # Fixed magnitudes for the GROUP time-bin figures and animations, in ERD%. Set by eye
        # against the rendered grids rather than by percentile: the lateralised Mu blobs read
        # well at 30 and the Beta ones at 25, and a fixed number also keeps a band comparable
        # across re-runs, which a data-derived percentile does not. A band absent from this
        # dict falls back to time_grid_pct. Per-subject grids ignore it - their values are far
        # wider than a 20-subject mean's, and they share their own scale.
        'time_grid_vlim': {'Mu': 30, 'Beta': 25},
        'time_grid_cols': 10,           # per block; 25 bins -> 0-2 s, 2-4 s, 4-5 s. The
                                        # last block is half width: block edges are kept on
                                        # whole seconds rather than made equal.
        'time_grid_per_subject': True,

        # The same data as a playable animation: one topomap per condition, stepped through
        # the window, written as a self-contained .html with play / pause / scrub controls.
        # 'time_anim_step' is PLAYBACK SMOOTHNESS, not resolution - it is well under the
        # 1.0 s analysis window either way, so a finer step interpolates a smoother sweep
        # over the same underlying estimates rather than resolving anything new.
        'time_anim_enabled': True,
        'time_anim_step': 0.1,          # -> 50 frames over 0-5 s
        'time_anim_fps': 5,             # 10 s to play the whole window
        'time_anim_dpi': 110,           # below figure_dpi: every frame is embedded in the
                                        # html as a base64 PNG, so dpi drives the file size

        # --- dPCA (stage 4c) ---
        # dPCA needs TRIAL-RESOLVED power, which no other stage produces: every
        # tfr_multitaper call above is average=True. compute_subject_trial_power adds a
        # second, narrower pass whose output is cached as (n_trials, n_ch, n_bands,
        # n_times) - the full per-trial TFR is 1.4 GB a subject and is never persisted.
        #
        # 'dpca_window' is what gets cached, so widening it means recomputing every
        # subject. It excludes most of the pre-cue fixation on purpose: the baseline
        # sits there, and including the samples a component is defined relative to
        # inflates the condition-independent marginal with the baseline's own noise.
        'dpca_window': (-1.0, 5.0),
        'dpca_bands': None,             # None -> 'bands', so Mu and Beta stay one
                                        # definition and cannot drift from stage 4b
        'dpca_n_components': 5,         # kept PER marginalization, not in total
        'dpca_regularizer': 'auto',     # 'auto' cross-validates over trials; or a float
        'dpca_n_lambdas': 8,
        'dpca_n_splits': 3,
        'dpca_n_shuffles': 100,         # 0 skips the significance test entirely
        'dpca_alpha': 0.05,
        # The shuffle test holds every trial in memory at once, and pooled over ~18
        # subjects that is ~800 trials x 64 ch x 4 conditions x 301 samples. Decimating
        # the TIME axis for that test alone costs nothing real: T = n_cycles/freq is 1.0
        # s, so 20 ms samples share ~98% of their data and 5x fewer of them resolve the
        # same time course. It does not touch the decomposition itself.
        'dpca_sig_decim': 5,
        'dpca_per_subject': True,       # also fit each subject alone, as a stability
                                        # check on the pooled components

        # --- ICA (stage 1) ---
        'ica_n_components': None,       # None -> len(ch_names) - 1, the rank after avg ref
        'ica_decim': 3,
        'ica_random_state': 97,
        'ica_method': 'fastica',
        # ICLabel classes treated as artifactual when SUGGESTING exclusions. Only ever a
        # suggestion - the decision recorded by record_exclusions is what stage 3 applies.
        'iclabel_exclude_labels': ['eye blink', 'eye movement', 'muscle artifact'],
        # The CONTINUOUS pipeline's automatic rule (prepare_subject_continuous): an
        # artifact-class component is removed when its winning ICLabel probability is at
        # least this. Changing it changes the cleaned data, so run it with its own
        # cache_label (project_paths) or it overwrites the cache every other tree reads.
        'iclabel_auto_threshold': 0.80,
    }


TFR_PARAM_GROUPS = {
    'spectral': ('freqs', 'n_cycles', 'time_bandwidth', 'decim', 'lowpass', 'n_jobs'),
    'baseline': ('mode', 'baseline', 'active_window', 'bands'),
    'figures': ('vlim', 'autoscale_pct', 'cmap', 'figure_dpi'),
    'time_grid': ('time_grid_window', 'time_grid_step', 'time_grid_pct', 'time_grid_vlim',
                  'time_grid_cols', 'time_grid_per_subject', 'time_anim_enabled',
                  'time_anim_step', 'time_anim_fps', 'time_anim_dpi'),
    'dpca': ('dpca_window', 'dpca_bands', 'dpca_n_components', 'dpca_regularizer',
             'dpca_n_lambdas', 'dpca_n_splits', 'dpca_n_shuffles', 'dpca_alpha',
             'dpca_sig_decim', 'dpca_per_subject'),
    'ica': ('ica_n_components', 'ica_decim', 'ica_random_state', 'ica_method',
            'iclabel_exclude_labels', 'iclabel_auto_threshold'),
}

TFR_PARAM_DOCS = {
    'freqs': 'frequencies to estimate, Hz',
    'n_cycles': 'cycles per frequency; None -> = freqs (T = 1 s at every freq)',
    'time_bandwidth': 'multitaper product; full smoothing bandwidth = this / T',
    'decim': 'temporal decimation applied to the TFR',
    'lowpass': 'low-pass applied to the epochs before the TFR, Hz',
    'n_jobs': 'parallel jobs for tfr_multitaper (-1 = all cores)',
    'mode': "baseline correction ('logratio', 'percent', 'zscore', ...)",
    'baseline': 'baseline window, s relative to cue; must end at or before 0',
    'active_window': 'window every topomap and band map averages over, s',
    'bands': 'named frequency bands for the band maps, Hz',
    'vlim': 'colour limits for the fixed-scale figures',
    'autoscale_pct': 'percentile of |value| the autoscaled group figures scale to '
                     '(100 = max, nothing clips)',
    'cmap': 'colormap for the group band maps',
    'figure_dpi': 'resolution every figure is saved at',
    'time_grid_window': 'span the binned topomap grid covers, s',
    'time_grid_step': 'width of one bin (one column) in the binned grid, s',
    'time_grid_pct': 'percentile of |value| the time-bin figures autoscale to',
    'time_grid_vlim': 'fixed ERD% limits per band for the GROUP time-bin figures',
    'time_grid_cols': 'columns per stacked block; the grid wraps after this many bins',
    'time_grid_per_subject': 'also write one binned grid per subject, not just the group',
    'time_anim_enabled': 'also write the playable .html animation of the same window',
    'time_anim_step': 'width of one animation FRAME, s (playback smoothness, not resolution)',
    'time_anim_fps': 'animation playback rate, frames per second',
    'time_anim_dpi': 'resolution each embedded animation frame is rendered at',
    'dpca_window': 'span of per-trial power cached and decomposed, s (changing it '
                   'invalidates every cached trial-power file)',
    'dpca_bands': 'bands dPCA runs over; None -> the same dict as "bands"',
    'dpca_n_components': 'components kept per marginalization',
    'dpca_regularizer': "ridge lambda; 'auto' cross-validates it over trials",
    'dpca_n_lambdas': "lambdas tried when dpca_regularizer='auto'",
    'dpca_n_splits': "trial splits averaged per lambda when dpca_regularizer='auto'",
    'dpca_n_shuffles': 'condition shuffles for the significance test (0 skips it)',
    'dpca_alpha': 'significance level for that shuffle test',
    'dpca_sig_decim': 'time decimation applied for the shuffle test only',
    'dpca_per_subject': 'also fit dPCA per subject, as a stability check',
    'ica_n_components': 'None -> len(ch_names) - 1 (one rank lost to the average ref)',
    'ica_decim': 'decimation while FITTING ICA',
    'ica_random_state': 'ICA seed; changing it reorders components',
    'ica_method': "ICA algorithm ('fastica', 'infomax', 'picard')",
    'iclabel_exclude_labels': 'ICLabel classes offered as suggested exclusions',
    'iclabel_auto_threshold': 'continuous pipeline: remove an artifact-class component when '
                              'its ICLabel probability is >= this (use its own cache_label)',
}

# What each apply_baseline mode is called on a colorbar, so a figure states the mode it
# was actually made in rather than a hard-coded one. Note 'percent' is MNE's name for a
# FRACTION - (power - baseline) / baseline, so a 50% ERD is -0.5 - which is why it is not
# labelled '%': that would misread every axis by 100x. Keep these short; they go into the
# per-row colorbar label in tfr_group.save_grand_average_panel, which is only as tall as
# one band row and clips a label much longer than these.
BASELINE_MODE_LABELS = {
    'logratio': 'log ratio',
    'percent': 'fractional change',
    'ratio': 'ratio to baseline',
    'zscore': 'z-score',
    'zlogratio': 'z-scored log ratio',
    'mean': 'power change',
}


def mode_label(tfr_params):
    """The baseline correction's name, for figure labels."""
    return BASELINE_MODE_LABELS.get(tfr_params['mode'], tfr_params['mode'])


KNOWN_TFR_KEYS = frozenset(k for group in TFR_PARAM_GROUPS.values() for k in group)

_TFR_GROUP_TITLES = {
    'spectral': 'TFR - SPECTRAL ESTIMATION',
    'baseline': 'TFR - BASELINE AND WINDOWS',
    'figures': 'TFR - FIGURES',
    'time_grid': 'TFR - TIME GRID AND ANIMATION (stage 4b)',
    'dpca': 'TFR - DEMIXED PCA (stage 4c)',
    'ica': 'TFR - ICA (stage 1; changing these needs a fresh review)',
}

_TFR_SUMMARIZE = {'freqs': 'Hz', 'n_cycles': 'values'}

# Backwards-compatible aliases. Nothing in this package reads these any more - every
# consumer takes the dict - but they keep an outside importer or an old notebook working.
_DEFAULT_TFR = default_tfr_params()
TFR_FREQS = _DEFAULT_TFR['freqs']
TFR_N_CYCLES = TFR_FREQS.astype(float)
TFR_DECIM = _DEFAULT_TFR['decim']
TFR_MODE = _DEFAULT_TFR['mode']
TFR_LOWPASS = _DEFAULT_TFR['lowpass']
TFR_BASELINE = _DEFAULT_TFR['baseline']
ACTIVE_WINDOW = _DEFAULT_TFR['active_window']
BANDS = _DEFAULT_TFR['bands']
TFR_VLIM = _DEFAULT_TFR['vlim']
ICLABEL_EXCLUDE_LABELS = _DEFAULT_TFR['iclabel_exclude_labels']
FIGURE_DPI = _DEFAULT_TFR['figure_dpi']


def resolve_dpca_bands(tfr_params):
    """``dpca_bands`` with the ``None`` sentinel expanded to ``bands``."""
    bands = tfr_params.get('dpca_bands')
    return dict(tfr_params['bands'] if bands is None else bands)


def resolve_n_cycles(tfr_params):
    """``n_cycles`` with the ``None`` sentinel expanded to ``freqs`` (T = 1 s)."""
    freqs = np.asarray(tfr_params['freqs'], dtype=float)
    return freqs if tfr_params.get('n_cycles') is None else np.asarray(
        tfr_params['n_cycles'], dtype=float)


# The preprocessing keys the TFR path actually consumes. The rest of default_params is
# inherited from the classifier stack and reaches nothing here - said out loud in the
# readback, because a cell that carefully sets classifier_window_s is setting nothing.
_TFR_LIVE_PREPROCESSING = ('desired_events', 'Electorde_Group', 'PerformAvgRef',
                           'InterpolateBads', 'IcaMethod', 'BadChannelPolicy',
                           'TransientPeakV', 'TransientMuscleZ', 'AutoRejectNInterpolate',
                           'InducedScope',
                           'AddRefChannel', 'CenterByClass', 'CenterMode', 'PerformCsd',
                           'PerformAsr', 'asr_backend', 'asr_cutoff',
                           'asr_max_bad_chans', 'asr_method', 'asr_estimator',
                           'filter_method', 'LowPass', 'HighPass',
                           'epoch_tmin', 'epoch_tmax', 'bad_electrodes')


def describe_tfr_params(params_dict=None, tfr_params=None):
    """Print both dicts, grouped, with a ``*`` where a value departs from the default."""
    params_dict = params_dict if params_dict is not None else default_params()
    tfr_params = tfr_params if tfr_params is not None else default_tfr_params()

    live = tuple(k for k in _TFR_LIVE_PREPROCESSING if k in params_dict)
    inert = tuple(k for k in params_dict if k not in _TFR_LIVE_PREPROCESSING)
    params_spec.describe(
        params_dict,
        {'live': live, 'inert': inert},
        PREPROCESSING_DOCS,
        defaults=default_params(),
        titles={'live': 'PREPROCESSING - rebuilds the epoch cache AND voids the ICA review',
                'inert': 'PREPROCESSING - inherited from the classifier stack, unused here'},
        known=set(params_dict), summarize={'Electorde_Group': 'ch'})
    params_spec.describe(
        tfr_params, TFR_PARAM_GROUPS, TFR_PARAM_DOCS,
        defaults=default_tfr_params(), titles=_TFR_GROUP_TITLES,
        known=KNOWN_TFR_KEYS, summarize=_TFR_SUMMARIZE)
    n_cycles = resolve_n_cycles(tfr_params)
    freqs = np.asarray(tfr_params['freqs'], dtype=float)
    windows = n_cycles / freqs
    print(f"  -> analysis window T = {windows.min():.2f}-{windows.max():.2f} s, "
          f"smoothing +/-{(tfr_params['time_bandwidth'] / windows.max() / 2):.1f} "
          f"to +/-{(tfr_params['time_bandwidth'] / windows.min() / 2):.1f} Hz")
    print("  ('*' = differs from the default)")


PREPROCESSING_DOCS = {
    'desired_events': 'conditions to compute a TFR for',
    'Electorde_Group': 'channels kept; all 9 groups keeps every subject stackable',
    'PerformAvgRef': 'average re-reference',
    'AddRefChannel': 'reconstruct FCz, the online reference, as a 65th channel; on here, '
                     'so the average reference is over 65 and FCz is a real sensor',
    'CenterByClass': 'mean removal on/off - this is what makes the TFRs INDUCED power',
    'CenterMode': "WHICH mean: 'class' (the default, per-class and so induced power),"
                  " 'grand' (the recording's, label-free) or 'trial' (a re-reference)",
    'PerformCsd': 'CSD inside EEG_Preprocessing; off, CSD is applied after ICA instead',
    'PerformAsr': 'run ASR on the continuous data before ICA is fitted',
    'asr_cutoff': 'ASR rejection threshold, SD of the clean calibration data',
    'asr_max_bad_chans': 'max bad-channel fraction a calibration window may have',
    'asr_backend': "'asrpy' or 'meegkit'; riemann needs meegkit",
    'asr_method': "'euclid' or 'riemann' (Blum et al.; meegkit backend only)",
    'asr_estimator': "meegkit covariance estimator; riemann needs 'lwf' here",
    'filter_method': "MNE filter method ('iir' / 'fir')",
    'LowPass': 'high-pass edge, Hz (1 Hz, as ICA needs)',
    'HighPass': 'low-pass edge, Hz; None = none here, the TFR lowpass does it',
    'epoch_tmin': 'epoch crop start, s relative to cue',
    'epoch_tmax': 'epoch crop end, s',
    'bad_electrodes': 'superseded by configs/bad_channels.json: the continuous pipeline'
                      ' derives its own per-subject states from the detector evidence and'
                      ' INTERPOLATES them, which keeps the montage stackable',
    'InterpolateBads': 'interpolate the confirmed bad channels after ICA rather than dropping'
                       ' them, so every subject keeps the full montage for group stacking',
    'IcaMethod': "extended infomax - what ICLabel's network was trained on",
    'BadChannelPolicy': 'version of the evidence rules in src/bad_channels.py that decided the'
                        ' channel states',
    'TransientPeakV': 'annotate_amplitude peak-to-peak criterion for gross transients, V',
    'TransientMuscleZ': 'robust z on the 110-140 Hz envelope above which EMG is annotated',
    'AutoRejectNInterpolate': 'candidate interpolation counts AutoReject may choose from;'
                              ' capped so a trial cannot survive by reconstructing half the cap',
    'InducedScope': ("how the induced transform is taken: recording common mode first, then"
                     " the class evoked pooled over the subject's recordings"),
}


def check_tfr_params(params_dict, tfr_params, label=None, paths=None):
    """
    Validate a TFR parameters cell and return the pair, so the call can be chained.

    Deliberately separate from ``analysis_common.check_params``: the rules are not the
    same pipeline's. That one requires ``HighPass > LowPass``; this path runs
    ``LowPass=1, HighPass=None`` and would raise comparing None to a number.
    """
    unknown = params_spec.unknown_keys(tfr_params, KNOWN_TFR_KEYS)
    if unknown:
        raise ValueError(f"TFR keys read by nothing: {', '.join(unknown)}. "
                         f"A misspelled key is silently ignored, so this is an error.")

    freqs = np.asarray(tfr_params['freqs'], dtype=float)
    if freqs.size == 0:
        raise ValueError("freqs is empty: there is nothing to estimate.")
    if tfr_params.get('n_cycles') is not None and \
            len(np.atleast_1d(tfr_params['n_cycles'])) not in (1, freqs.size):
        raise ValueError(
            f"n_cycles has {len(np.atleast_1d(tfr_params['n_cycles']))} entries but there "
            f"are {freqs.size} freqs; it must be a scalar, None, or one per frequency.")
    if tfr_params['decim'] < 1:
        raise ValueError(f"decim must be >= 1, got {tfr_params['decim']}.")
    if not tfr_params['bands']:
        raise ValueError("bands is empty: no band maps would be produced.")
    # Caught here rather than by MNE, which only sees it at apply_baseline - i.e. after
    # a subject's full ICA + epoching. run_tfr_batch swallows per-subject exceptions, so
    # a typo'd mode would otherwise burn the whole cohort one FAILED subject at a time.
    if tfr_params['mode'] not in BASELINE_MODE_LABELS:
        raise ValueError(f"mode {tfr_params['mode']!r} is not an apply_baseline mode; "
                         f"expected one of {sorted(BASELINE_MODE_LABELS)}.")
    if not 0 < tfr_params['autoscale_pct'] <= 100:
        raise ValueError(f"autoscale_pct = {tfr_params['autoscale_pct']} is not a "
                         f"percentile in (0, 100].")

    if not resolve_dpca_bands(tfr_params):
        raise ValueError("dpca_bands resolves to nothing: set it, or leave it None so "
                         "it follows 'bands'.")
    freq_lo, freq_hi = float(freqs.min()), float(freqs.max())
    for band_name, (fmin, fmax) in resolve_dpca_bands(tfr_params).items():
        if fmin >= fmax:
            raise ValueError(f"dpca band {band_name!r} = ({fmin}, {fmax}) does not run "
                             f"forwards.")
        # A band outside the estimated frequencies averages over an empty slice, which
        # numpy reports as an all-NaN mean rather than as an error - and a NaN reaches
        # DPCA.fit as "some condition has no trials", which is a confusing way to learn
        # that a band was misconfigured.
        if fmax < freq_lo or fmin > freq_hi:
            raise ValueError(
                f"dpca band {band_name!r} = ({fmin}, {fmax}) Hz lies outside the "
                f"estimated freqs [{freq_lo}, {freq_hi}] Hz; it would average over no "
                f"frequencies at all.")
    if tfr_params['dpca_n_components'] < 1:
        raise ValueError(f"dpca_n_components must be >= 1, got "
                         f"{tfr_params['dpca_n_components']}.")
    regularizer = tfr_params['dpca_regularizer']
    if isinstance(regularizer, str) and regularizer != 'auto':
        raise ValueError(f"dpca_regularizer must be a number or 'auto', got "
                         f"{regularizer!r}.")
    if not 0 < tfr_params['dpca_alpha'] < 1:
        raise ValueError(f"dpca_alpha = {tfr_params['dpca_alpha']} is not a level in "
                         f"(0, 1).")

    tmin, tmax = params_dict['epoch_tmin'], params_dict['epoch_tmax']
    for name in ('baseline', 'active_window', 'time_grid_window', 'dpca_window'):
        start, end = tfr_params[name]
        if start >= end:
            raise ValueError(f"{name} = {tfr_params[name]} does not run forwards.")
        if start < tmin or end > tmax:
            raise ValueError(f"{name} = {tfr_params[name]} falls outside the epoch "
                             f"[{tmin}, {tmax}].")
    if tfr_params['baseline'][1] > 0:
        raise ValueError(
            f"baseline = {tfr_params['baseline']} extends past the cue at t=0, which "
            f"pulls task power into the reference every TFR is divided by.")

    # The binned grid's columns have to tile its window exactly. A step that leaves a
    # remainder would silently drop or half-draw the last bin, which reads as a missing
    # column rather than as a settings error.
    grid_start, grid_end = tfr_params['time_grid_window']
    step = tfr_params['time_grid_step']
    if step <= 0:
        raise ValueError(f"time_grid_step must be > 0, got {step}.")
    n_bins = (grid_end - grid_start) / step
    if abs(n_bins - round(n_bins)) > 1e-9:
        raise ValueError(
            f"time_grid_window = {tfr_params['time_grid_window']} is not a whole number "
            f"of {step} s bins ({n_bins:.4f} of them); the last column would be partial.")
    if tfr_params['time_grid_cols'] < 1:
        raise ValueError(f"time_grid_cols must be >= 1, got "
                         f"{tfr_params['time_grid_cols']}.")
    # Same rule for the animation's frames: a remainder would leave a final frame narrower
    # than the rest, which on a playing animation reads as a stutter at the end rather than
    # as a settings error.
    anim_step = tfr_params['time_anim_step']
    if anim_step <= 0:
        raise ValueError(f"time_anim_step must be > 0, got {anim_step}.")
    n_frames = (grid_end - grid_start) / anim_step
    if abs(n_frames - round(n_frames)) > 1e-9:
        raise ValueError(
            f"time_grid_window = {tfr_params['time_grid_window']} is not a whole number "
            f"of {anim_step} s animation frames ({n_frames:.4f} of them); the last frame "
            f"would be short.")
    if tfr_params['time_anim_fps'] <= 0:
        raise ValueError(f"time_anim_fps must be > 0, got {tfr_params['time_anim_fps']}.")
    if tfr_params['time_anim_dpi'] <= 0:
        raise ValueError(f"time_anim_dpi must be > 0, got {tfr_params['time_anim_dpi']}.")
    for band, (fmin, fmax) in tfr_params['bands'].items():
        if fmin < freqs.min() or fmax > freqs.max():
            raise ValueError(f"band {band!r} = ({fmin}, {fmax}) Hz falls outside the "
                             f"estimated range {freqs.min():g}-{freqs.max():g} Hz.")

    # --- warnings: defensible choices, but ones worth seeing stated -------------
    if freqs.max() >= tfr_params['lowpass']:
        print(f"  !! freqs reach {freqs.max():g} Hz but the epochs are low-passed at "
              f"{tfr_params['lowpass']} Hz; the top bins sit in the filter roll-off.")
    longest = (resolve_n_cycles(tfr_params) / freqs).max()
    guard = -tfr_params['baseline'][1]
    if guard < longest / 2:
        print(f"  !! only {guard:g} s between the baseline and the cue, but the longest "
              f"analysis window is {longest:.2f} s: wavelets at the baseline edge reach "
              f"past t=0. Allow >= {longest / 2:.2f} s.")
    # Not an error: overlapping bins are the normal way to read a time course off a TFR.
    # But a grid of 20 columns invites being read as 20 measurements, so state the overlap
    # with the real numbers rather than leaving it to be inferred from n_cycles.
    if step < longest:
        overlap = 100 * (1 - step / longest)
        print(f"  !! time_grid_step = {step:g} s is shorter than the {longest:.2f} s "
              f"analysis window, so adjacent columns of the binned grid share ~"
              f"{overlap:.0f}% of their data. It is a smoothed time course sampled every "
              f"{step:g} s, not {1 / step:.0f} independent samples per second.")

    if label is None and paths is not None:
        run_path = paths.tfrs / 'tfr_run.json'
        if run_path.exists():
            try:
                recorded = (json.loads(run_path.read_text()).get('tfr_params') or {})
            except (OSError, ValueError):
                recorded = {}
            changed = params_spec.changed_against(
                jsonable(tfr_params), recorded, sorted(KNOWN_TFR_KEYS))
            if changed:
                print(f"  !! {paths.tfrs.name}/ was written with different TFR params: "
                      f"{changed}.\n"
                      f"     Re-running overwrites those TFRs in place. Set TFR_LABEL to "
                      f"keep both.")
    return params_dict, tfr_params

#%%
# ============================================================
# Paths and subject discovery
# ============================================================


def project_paths(root=None, label=None, cache_label=None):
    """
    Resolve the project's directories, creating the output ones if needed.

    The root is derived from this file's location rather than the working directory,
    so it is identical whether the caller runs from ``notebooks/`` or the repo root.

    ``label`` nests the two OUTPUT trees so a run cannot overwrite a previous one -
    ``tfr.save`` and every figure write are unconditional overwrites, so a second
    run under different TFR settings needs its own label to survive::

        label=None      TFRs/                Figures/<subject>/       Figures/Group/
        label='morlet'  TFRs/morlet/         Figures/morlet/<subject>/  Figures/morlet/Group/

    ``cache`` and ``configs`` stay at the root either way. The ICA review is per
    subject, not per TFR setting: nesting them would mean re-reviewing every subject
    for each parameter sweep, and the fingerprint check in ``compute_subject_tfrs``
    already catches the case where a review really has been invalidated.

    ``cache_label`` is the exception, for a run whose STAGE 1 differs (e.g. a different
    ``iclabel_auto_threshold``): it nests the cache as ``Cache/<cache_label>/`` and gives
    the automatic ICLabel record its own file, ``configs/ica_exclusions_auto_<cache_label>.json``,
    so the run cannot overwrite the cleaned epochs, ICA fits, per-trial power or exclusions
    every other tree was built from. None keeps today's layout exactly.
    """
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    figures = root / 'Figures' / label if label else root / 'Figures'
    tfrs = root / 'TFRs' / label if label else root / 'TFRs'
    paths = SimpleNamespace(
        root=root,
        label=label,
        cache_label=cache_label,
        recordings=root / 'Recordings',
        figures=figures,
        tfrs=tfrs,
        cache=root / 'Cache' / cache_label if cache_label else root / 'Cache',
        configs=root / 'configs',
    )
    for out_dir in (paths.figures, paths.tfrs, paths.cache, paths.configs):
        out_dir.mkdir(parents=True, exist_ok=True)
    return paths


def subject_figure_dir(subject, kind, paths=None):
    """``Figures/<subject>/<kind>/``, created on demand. kind: 'ICA'|'TFR'|'Contrasts'|'TimeBins'."""
    paths = paths or project_paths()
    out_dir = paths.figures / subject / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def list_subjects(paths=None):
    """
    Study participants with recordings on disk, as pseudonyms, sorted.

    Recordings are named by the registry's ``source_id`` (``<source_id>_MI2.xdf``);
    each is mapped back to its pseudonym via :mod:`src.subject_ids`, so no caller
    outside the local registry ever handles a real identifier.
    """
    paths = paths or project_paths()
    found, unknown = set(), set()
    for xdf_file in paths.recordings.glob('*.xdf'):
        source_id = xdf_file.name.split('_')[0]
        try:
            found.add(subject_ids.pseudonym(source_id))
        except KeyError:
            unknown.add(source_id)
    if unknown:
        warnings.warn(
            "Recordings present for %s, which are not in configs/subjects.local.json "
            "and are therefore skipped. Add them to the registry to include them."
            % ', '.join(sorted(unknown)))
    return sorted(found)


def subject_files(subject, paths=None):
    """
    This subject's recordings, sorted by name.

    ``subject`` is a pseudonym; it is resolved to the recording prefix through the
    local registry. Matches that prefix exactly rather than as a substring, so
    participants whose ids are prefixes of one another cannot pull in each other's
    files the way ``subject in f.name`` could.
    """
    paths = paths or project_paths()
    source_id = subject_ids.resolve(subject)
    files = [f for f in paths.recordings.glob('*.xdf')
             if f.name.split('_')[0] == source_id]
    if not files:
        raise FileNotFoundError(
            f"No recordings for subject '{subject}' in {paths.recordings}. "
            f"Available subjects: {list_subjects(paths)}")
    return sorted(files)


def default_params(electrode_group_names=ELECTRODE_GROUP_NAMES,
                   desired_events=None):
    """
    The preprocessing parameters used for every subject's TFR.

    ``bad_electrodes`` is deliberately empty: keeping the full montage for every subject is
    what makes the per-subject TFRs stackable for group analysis (dropping each subject's own
    bads gives every subject a different channel set). Noisy channels are handled downstream
    by ICA / ICLabel instead, which is why ``get_subject_bad_electrodes`` is not consulted
    here.

    ``AddRefChannel`` rebuilds FCz, the amplifier's online reference, giving 65 channels. It
    is not cosmetic: after average referencing over the 65, ``FCz = v_FCz - mean_65(v)`` -
    the same quantity every other channel carries - whereas referencing the 64 recorded
    channels alone PROJECTS THAT DIMENSION AWAY (rank 63 against 64). The other channels move
    only by one spatially uniform term, ``mean(r)/65``, measured at 0.17% of signal RMS and
    1e-5 in reported logratio against effects of -0.03 to -0.13.
    """
    params_dict = {}
    params_dict['AddRefChannel'] = True          # rebuild FCz, the online reference
    params_dict['PerformCsd'] = False           # CSD is applied after ICA, not here
    params_dict['PerformAvgRef'] = True
    params_dict['PerformAsr'] = False           # ASR before ICA; see
                                                # preprocessing.apply_asr
    params_dict['asr_backend'] = 'asrpy'        # 'meegkit' for riemannian ASR
    params_dict['asr_cutoff'] = 20
    params_dict['asr_max_bad_chans'] = 0.1
    params_dict['asr_method'] = 'euclid'
    params_dict['asr_estimator'] = 'lwf'        # meegkit only; riemann needs it
    params_dict['CenterByClass'] = True         # per-class mean removal; this is what
                                                # makes the TFRs induced power

    params_dict['Electorde_Group'] = [
        elec for group in electrode_group_names.split('+')
        for elec in ELECTRODE_GROUPS[group]
    ]
    if params_dict['AddRefChannel']:
        # FCz is not in ELECTRODE_GROUPS above (this module keeps its own, wider montage than
        # analysis_common, whose 'FC' group does list it). It has to go in, because the group is
        # the PICK LIST for the TFR stage - _prepare_tfr_epochs keeps only names found here, so
        # a reconstructed FCz absent from it would be rebuilt and then silently discarded. It is
        # added conditionally rather than permanently so that len(Electorde_Group) stays the
        # exact expected channel count in both modes, which is what prepare_subject_continuous
        # asserts after interpolation.
        params_dict['Electorde_Group'].insert(
            params_dict['Electorde_Group'].index('FC1') + 1, REF_CHANNEL_NAME)
    params_dict['bad_electrodes'] = {}
    # --- the rehauled continuous pipeline. All cache-invalidating: each changes the epochs
    # or the decomposition, and a component index only means anything for the ICA it came from.
    params_dict['InterpolateBads'] = True        # bads are interpolated, never dropped
    params_dict['IcaMethod'] = 'infomax-extended'
    params_dict['BadChannelPolicy'] = 'evidence-rules-v1'
    params_dict['TransientPeakV'] = TRANSIENT_PEAK_V
    params_dict['TransientMuscleZ'] = TRANSIENT_MUSCLE_Z
    params_dict['AutoRejectNInterpolate'] = list(AUTOREJECT_N_INTERPOLATE)
    params_dict['InducedScope'] = 'recording-common-mode+pooled-class'
    params_dict['filter_method'] = 'iir'
    params_dict['epoch_tmins_and_maxes_grid'] = [-5, 6]
    params_dict['epoch_tmin'] = -5
    params_dict['epoch_tmax'] = 6
    params_dict['n_components'] = 8
    params_dict['LowPass'] = 1
    params_dict['HighPass'] = None
    params_dict['filters_bands'] = [[7, 12], [12, 20], [20, 28], [28, 35]]
    params_dict['augmentation_params'] = {'win_len': 0, 'win_step': 0.25}
    params_dict['classifier_window_s'] = 1
    params_dict['classifier_window_e'] = 4
    params_dict['windowed_prediction_params'] = {'win_len': 2, 'win_step': 0.25}
    params_dict['pipeline_name'] = 'ts+FGDA'
    params_dict['n_components_fbcsp'] = 8
    params_dict['desired_events'] = list(desired_events or DESIRED_EVENTS)
    return params_dict


#%%
# ============================================================
# Cache
# ============================================================
# Preprocessing 3-5 xdf files per subject is the slow part, and the recorded component
# indices are only meaningful for the exact epochs ICA saw, so both are cached.

def _cache_paths(subject, paths=None):
    paths = paths or project_paths()
    # The .fif names follow MNE's -epo/-ica conventions so save/read don't warn
    return SimpleNamespace(
        epochs=paths.cache / f'{subject}_pre_ica-epo.fif',
        # Written by prepare_subject_continuous. EVERY name here differs from the stage-1
        # names above: the two pipelines produce different objects from different
        # preprocessing, and the first run of this one overwrote the old S03-ica.fif,
        # S03_iclabel.json and S03_meta.json before these separate names existed.
        induced=paths.cache / f'{subject}_induced-epo.fif',
        channels=paths.cache / f'{subject}_channels.json',
        continuous_ica=paths.cache / f'{subject}_continuous-ica.fif',
        continuous_iclabel=paths.cache / f'{subject}_continuous_iclabel.json',
        continuous_meta=paths.cache / f'{subject}_continuous_meta.json',
        ica=paths.cache / f'{subject}-ica.fif',
        iclabel=paths.cache / f'{subject}_iclabel.json',
        meta=paths.cache / f'{subject}_meta.json',
    )


# Parameters that change the epochs, and so invalidate a cache. Electorde_Group and
# bad_electrodes are in here because they change the CHANNEL SET, and ICA is fitted per
# channel set - so they change which component is which, which is the whole point of
# the fingerprint below. Adding them cannot disturb existing caches: _check_meta only
# compares keys a meta actually recorded.
#
# CenterByClass alone is not enough now that it is only the on/off switch: with
# CenterMode absent from this tuple, a run at CenterMode='trial' or 'grand' would
# silently reuse a cache built with per-class means, since both spell
# CenterByClass=True.
_META_PARAM_KEYS = ('PerformCsd', 'PerformAvgRef', 'CenterByClass', 'CenterMode',
                    'filter_method', 'epoch_tmin', 'epoch_tmax', 'LowPass', 'HighPass', 'desired_events',
                    'Electorde_Group', 'bad_electrodes', 'AddRefChannel',
                    'PerformAsr', 'asr_backend', 'asr_cutoff', 'asr_max_bad_chans',
                    'asr_method', 'asr_estimator',
                    'InterpolateBads', 'IcaMethod', 'BadChannelPolicy',
                    'TransientPeakV', 'TransientMuscleZ', 'AutoRejectNInterpolate',
                    'InducedScope')


def _meta_params(params_dict):
    """The cache-relevant params, JSON-safe. ``.get`` so an incomplete cell diffs."""
    out = {}
    for key in _META_PARAM_KEYS:
        value = params_dict.get(key)
        out[key] = sorted(value) if isinstance(value, (set, frozenset)) else value
    return out


def _params_fingerprint(meta_params):
    """
    Short stable digest of the cache-relevant params.

    Stamped into a recorded ICA decision so stage 3 can tell whether the components a
    human picked still refer to the ICA those params produce. Sorted, separator-fixed
    JSON so the digest depends on the values and not on dict ordering.
    """
    blob = json.dumps(meta_params, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _build_meta(subject, files, epochs, params_dict):
    meta_params = _meta_params(params_dict)
    return {
        'subject': subject,
        'files': [{'name': f.name, 'size': f.stat().st_size} for f in files],
        'n_epochs': len(epochs),
        'ch_names': epochs.ch_names,
        'event_id': {k: int(v) for k, v in epochs.event_id.items()},
        'params': meta_params,
        'params_fingerprint': _params_fingerprint(meta_params),
        'built': date.today().isoformat(),
    }


def _cached_fingerprint(subject, paths=None):
    """This subject's cache fingerprint, or None when there is no cache to speak of."""
    cache = _cache_paths(subject, paths)
    if not cache.meta.exists():
        return None
    meta = json.loads(cache.meta.read_text())
    # Metas written before the fingerprint existed still carry the params it is
    # computed from, so derive it rather than treating them as unknowable.
    return meta.get('params_fingerprint') or (
        _params_fingerprint(meta['params']) if meta.get('params') else None)


def _check_meta(subject, meta, files, params_dict):
    """Warn when a cache no longer matches the recordings or parameters that made it."""
    current_files = [{'name': f.name, 'size': f.stat().st_size} for f in files]
    if meta.get('files') != current_files:
        print(f"  !! WARNING: {subject}'s recordings changed since the cache was built "
              f"({meta.get('built')}). Any recorded ICA components may no longer refer "
              f"to the same data — rerun prepare_subject('{subject}', force=True).")
    cached_params = meta.get('params', {})
    current_params = _meta_params(params_dict)
    # Only keys the cache actually recorded are comparable: a meta written before a
    # key joined _META_PARAM_KEYS simply has nothing to say about it, and treating
    # that silence as a difference would tell every existing cache to rebuild.
    differing = [key for key in _META_PARAM_KEYS
                 if key in cached_params and cached_params[key] != current_params[key]]
    if differing:
        print(f"  !! WARNING: {subject}'s cache was built with different preprocessing "
              f"parameters ({', '.join(differing)}). "
              f"Rerun prepare_subject('{subject}', force=True).")


#%%
# ============================================================
# Stage 1 — preprocess, fit ICA, show the plots to review
# ============================================================


def build_subject_epochs(subject, params_dict=None, paths=None):
    """
    Load, preprocess and concatenate every recording of one subject.

    Returns the pre-ICA epochs: montage set, average-referenced, 1-100 Hz + 50 Hz
    notch, epoched -5 to 6 s around each cue, restricted to the desired events and
    recoded to ``standard_event_id``.

    Note that ``EEG_Preprocessing`` subtracts each class's mean across epochs, so the
    class-average evoked response is gone and the TFRs downstream are induced power.
    """
    paths = paths or project_paths()
    params_dict = params_dict or default_params()
    files = subject_files(subject, paths)
    print(f"[{subject}] preprocessing {len(files)} recording(s): "
          f"{', '.join(f.name for f in files)}")

    epochs_list = []
    for xdf_file in files:
        print(f"\n--- {xdf_file.name} ---")
        raw = read_raw_xdf(xdf_file)
        raw = fix_channel_names_for_subject(raw, subject)
        raw = standardize_event_labels(raw)
        _, epoch, _, _, _ = EEG_Preprocessing(paths.root, raw, params_dict,
                                              pick_channels=True)
        epoch = remap_epoch_events_to_standard(epoch, standard_event_id,
                                               params_dict['desired_events'])
        if len(epoch) == 0:
            raise RuntimeError(
                f"{xdf_file.name} contributed no epochs for any of "
                f"{params_dict['desired_events']} — check its event labels.")
        # Record which recording every epoch came from. This is what makes
        # leave-one-recording-out possible downstream (see src/session_batch.py);
        # file boundaries are NOT recoverable from the concatenated epochs
        # afterwards, because event gaps reflect within-run block breaks, not files.
        #
        # Attached HERE, last, on purpose: EEG_Preprocessing's centering step
        # rebuilds an EpochsArray and re-sorts by onset, which would scramble a
        # per-trial column set earlier. Every epoch in this object came from this
        # one file, so a uniform assignment after the fact is correct regardless.
        epoch.metadata = pd.DataFrame({'recording': [xdf_file.name] * len(epoch)})
        epochs_list.append(epoch)

    print(f"\n[{subject}] concatenating {len(epochs_list)} file(s) of epochs...")
    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='warn')

    expected = params_dict['Electorde_Group']
    if len(epochs.ch_names) != len(expected):
        print(f"  !! WARNING: expected {len(expected)} channels, got "
              f"{len(epochs.ch_names)}. Missing: "
              f"{sorted(set(expected) - set(epochs.ch_names))}. TFRs for this subject "
              f"will not stack with the others for group analysis.")
    print(f"[{subject}] {len(epochs)} epochs, {len(epochs.ch_names)} channels, "
          f"counts: { {ev: len(epochs[ev]) for ev in epochs.event_id} }")
    return epochs



#%%
# ============================================================
# ICA on continuous data, and automatic ICLabel exclusion
# ============================================================

# ICLabel classes that may be removed automatically. 'brain' and 'other' are NEVER here:
# 'other' is ICLabel's catch-all for components it could not classify, so removing it on a
# probability threshold discards exactly the components nothing is known about - the
# mne-icalabel tutorial keeps both. 'eye movement' is NOT an ICLabel class (the classes are in
# preprocessing.ICLABEL_CLASSES); listing it, as this module used to, matched nothing.
ICLABEL_ARTIFACT_CLASSES = ('eye blink', 'muscle artifact', 'heart beat', 'line noise',
                            'channel noise')
ICLABEL_AUTO_THRESHOLD = 0.80      # >= this on an artifact class -> excluded
ICLABEL_REVIEW_THRESHOLD = 0.50    # between the two -> logged for inspection, kept


def ica_rank(raw_ica, n_good=None, tol=1e-6):
    """
    How many components the data can actually support, agreed by three routes.

    ``len(ch_names) - 1`` is the usual shorthand for "one rank lost to the average reference",
    and it is right only when the reference was computed over exactly these channels. Measured
    here: 64 average-referenced channels give rank 63, but dropping 3 of them AFTERWARDS gives
    61, not 60 - the remainder no longer sums to zero. Since the order of drop and reference is
    easy to get wrong, all three numbers are computed and disagreement is fatal rather than
    silently handing ICA more components than the data supports.
    """
    reported = mne.compute_rank(raw_ica, rank=None, verbose='error').get('eeg')
    data = raw_ica.get_data(picks='eeg')
    singular = np.linalg.svd(data - data.mean(axis=1, keepdims=True), compute_uv=False)
    svd_rank = int((singular / singular[0] > tol).sum())
    expected = (n_good if n_good is not None else len(raw_ica.copy().pick('eeg').ch_names)) - 1
    if not (reported == svd_rank == expected):
        raise RuntimeError(
            f"rank disagreement: compute_rank={reported}, svd={svd_rank}, n_good-1={expected}. "
            f"Check the order of channel drops and the average reference before fitting ICA.")
    return int(reported)


def fit_ica_continuous(raw_ica, tfr_params=None, n_components=None,
                       require_eye_component=True):
    """
    Extended-infomax ICA on continuous data, skipping annotated spans, then ICLabel.

    Extended infomax rather than FastICA because ICLabel's network was trained on extended-
    infomax components - that is a methodological requirement, not a preference for whichever
    algorithm yields more confident labels.

    ``reject_by_annotation=True`` keeps BAD_break and BAD_transient out of the fit: the breaks
    alone are 21-36% of a recording here and are where the subject moves.

    Returns ``(ica, label_dict)``.
    """
    from mne_icalabel import label_components

    tfr_params = tfr_params or default_tfr_params()
    n_components = n_components or ica_rank(raw_ica)
    print(f"Fitting ICA ({n_components} components, extended infomax, "
          f"seed {tfr_params['ica_random_state']}) on "
          f"{raw_ica.times[-1]:.0f} s, annotated spans excluded...")
    ica = ICA(n_components=n_components, method='infomax', fit_params=dict(extended=True),
              random_state=tfr_params['ica_random_state'])
    ica.fit(raw_ica, decim=tfr_params['ica_decim'], reject_by_annotation=True)
    print(f"ICA fitted ({ica.n_components_} components). Running ICLabel...")
    label_dict = label_components(raw_ica, ica, method='iclabel')
    # universal sanity check - see assert_eye_blink_component
    eye = assert_eye_blink_component(ica, label_dict, raise_on_missing=require_eye_component)
    print(f"  eye components: " + (', '.join(f'#{i} p={p:.2f} @{ch}' for i, p, ch in eye) or 'NONE'))
    return ica, label_dict


def winning_probabilities(label_dict):
    """
    Per-component probability of the class named in ``label_dict['labels']``.

    mne-icalabel 0.7 documents ``y_pred_proba`` as shape (n_components,) - the winning class's
    probability - but this repo has also seen the full (n_components, 7) distribution, so both
    are accepted rather than assumed. Taking the row max for the 2-D form is the same quantity,
    since 'labels' is the argmax of that row.
    """
    probabilities = np.asarray(label_dict['y_pred_proba'], dtype=float)
    if probabilities.ndim == 2 and probabilities.shape[1] > 1:
        return probabilities.max(axis=1)
    return probabilities.ravel()


def iclabel_auto_exclusions(label_dict, artifact_classes=ICLABEL_ARTIFACT_CLASSES,
                            auto_threshold=ICLABEL_AUTO_THRESHOLD,
                            review_threshold=ICLABEL_REVIEW_THRESHOLD):
    """
    Which components to remove, and which to look at. Returns ``(exclude, review)``.

    A component is excluded when its winning class is an artifact class AND its probability is
    at least ``auto_threshold``. Between ``review_threshold`` and ``auto_threshold`` it is
    reported but KEPT: those are the ones worth a human's time, not a rule's.

    'brain' and 'other' are never excluded whatever their probability.

    ``review`` entries are ``(index, label, probability)``; both lists are sorted by index.
    """
    labels = list(label_dict['labels'])
    probabilities = winning_probabilities(label_dict)
    exclude, review = [], []
    for index, (label, probability) in enumerate(zip(labels, probabilities)):
        if label not in artifact_classes:
            continue
        if probability >= auto_threshold:
            exclude.append(index)
        elif probability >= review_threshold:
            review.append((index, label, float(probability)))
    return exclude, review


# Where a blink component's topography must peak. Blinks are a frontal dipole; if the strongest
# eye component peaks posteriorly, the frontal channels that carry the blink are missing or
# broken, whatever the label says.
FRONTAL_TOPO_CHANNELS = ('Fp1', 'Fp2', 'Fpz', 'AF7', 'AF8', 'AF3', 'AF4', 'AFz',
                         'F7', 'F8', 'F5', 'F6', 'F3', 'F4', 'F1', 'F2', 'Fz')


def assert_eye_blink_component(ica, label_dict, min_probability=ICLABEL_REVIEW_THRESHOLD,
                               frontal=FRONTAL_TOPO_CHANNELS, raise_on_missing=True):
    """
    Every subject blinks. If ICLabel found no eye component, the decomposition is wrong.

    This is the cheap catch for the failure mode that is otherwise invisible: dropping Fp1/Fp2
    (or any frontal channel) BEFORE the fit removes the signal ICA needs to isolate the blink,
    and the run then proceeds happily with the ocular artifact still in the data. A subject with
    no eye-blink component at all has either lost those channels or has an ICA that did not
    converge - neither should pass silently into a TFR.

    Two checks, because the label alone is not enough: at least one component labelled
    'eye blink' above ``min_probability``, and the strongest of them must peak on a frontal
    channel. A blink component whose topography peaks at Pz is not a blink component.

    Returns ``[(index, probability, peak_channel), ...]`` sorted by probability, descending.
    """
    labels = list(label_dict['labels'])
    probabilities = winning_probabilities(label_dict)
    mixing, names = ica.get_components(), ica.ch_names
    found = []
    for index, (label, probability) in enumerate(zip(labels, probabilities)):
        if label == 'eye blink' and probability >= min_probability:
            weights = np.abs(mixing[:, index])
            found.append((index, float(probability), names[int(np.argmax(weights))]))
    found.sort(key=lambda item: -item[1])

    if not found:
        message = (f"no 'eye blink' component at p >= {min_probability} among {len(labels)} "
                   f"components. Blinks are universal, so this means the fit lost them: check "
                   f"that no frontal channel was dropped before the ICA (the eye-provisional "
                   f"rule exists for exactly this), and that the fit converged. Labels found: "
                   f"{dict(Counter(labels))}")
        if raise_on_missing:
            raise RuntimeError(message)
        print(f"  !! {message}")
        return found

    if found[0][2] not in frontal:
        print(f"  !! the strongest eye component (#{found[0][0]}, p={found[0][1]:.2f}) peaks at "
              f"{found[0][2]}, not a frontal channel - the blink topography looks wrong, so "
              f"check the frontal channels before trusting this decomposition.")
    return found


def summarize_iclabel(label_dict, exclude, review):
    """A per-class count of what was removed and what was left, for the run log and the report."""
    labels = list(label_dict['labels'])
    probabilities = winning_probabilities(label_dict)
    removed = Counter(labels[i] for i in exclude)
    kept = Counter(label for index, label in enumerate(labels) if index not in set(exclude))
    lines = [f"  ICLabel: {len(exclude)} of {len(labels)} components removed"]
    for name, count in sorted(removed.items()):
        worst = min(probabilities[i] for i in exclude if labels[i] == name)
        lines.append(f"    - {name:16} {count:2} removed (lowest p {worst:.2f})")
    for name, count in sorted(kept.items()):
        lines.append(f"    + {name:16} {count:2} kept")
    if review:
        lines.append(f"    ? {len(review)} borderline, KEPT - inspect: " +
                     ', '.join(f'#{i} {lab} {p:.2f}' for i, lab, p in review))
    return '\n'.join(lines)



#%%
# ============================================================
# From cleaned continuous data to induced epochs
# ============================================================

AUTOREJECT_N_INTERPOLATE = (1, 2, 4, 8)   # NOT autoreject's wider default - see apply_autoreject
AUTOREJECT_SEED = 11


def build_experimental_epochs(raw_clean, params_dict, recording_bounds=None,
                              desired_events=None):
    """
    The experimental epochs - made ONCE, after every continuous cleaning step.

    ``reject_by_annotation=False`` DELIBERATELY. MNE's default would drop any epoch touching a
    BAD annotation, and the muscle annotations are not class-neutral: a movement condition
    generates more EMG than rest, so annotation-based dropping would remove MI trials
    preferentially and bias the very contrast being measured. AutoReject decides instead, with
    thresholds learned per sensor. What annotations WOULD have cost is counted and reported, so
    the choice stays visible rather than implicit.

    ``recording_bounds`` is ``[(name, t_start, t_stop), ...]`` in the concatenated timeline; it
    becomes the ``recording`` metadata column that the induced transform and leave-one-recording
    -out both need - file boundaries are not recoverable from concatenated epochs afterwards.
    """
    desired_events = desired_events or params_dict['desired_events']
    events, event_id = mne.events_from_annotations(raw_clean, verbose='error')
    wanted = {name: code for name, code in event_id.items() if name in desired_events}
    if not wanted:
        raise RuntimeError(f"none of {desired_events} present; found {sorted(event_id)}")

    epochs = mne.Epochs(raw_clean, events, event_id=wanted,
                        tmin=params_dict['epoch_tmin'], tmax=params_dict['epoch_tmax'],
                        baseline=None, detrend=0, preload=True,
                        reject_by_annotation=False, verbose='error')
    onsets = epochs.events[:, 0] / raw_clean.info['sfreq'] - raw_clean.first_time
    if recording_bounds:
        names = []
        for onset in onsets:
            match = [name for name, start, stop in recording_bounds if start <= onset < stop]
            names.append(match[0] if match else 'unknown')
    else:
        names = ['single'] * len(onsets)
    epochs.metadata = pd.DataFrame({'recording': names, 'onset_s': onsets})

    # what a reject_by_annotation=True run WOULD have dropped, for the accounting
    spans = [(o, o + d) for o, d, desc in zip(raw_clean.annotations.onset,
                                              raw_clean.annotations.duration,
                                              raw_clean.annotations.description)
             if str(desc).upper().startswith('BAD')]
    touched = [any(start < onset + params_dict['epoch_tmax'] and
                   onset + params_dict['epoch_tmin'] < stop for start, stop in spans)
               for onset in onsets]
    epochs.metadata['annotation_touched'] = touched
    return epochs


def _epoch_class_names(epochs):
    """Class name per epoch, in order."""
    inverse = {code: name for name, code in epochs.event_id.items()}
    return [inverse[code] for code in epochs.events[:, 2]]


def _rebuild(epochs, data):
    """An EpochsArray carrying the same events, metadata and time base as ``epochs``."""
    return mne.EpochsArray(data, epochs.info.copy(), events=epochs.events,
                           event_id=epochs.event_id, tmin=epochs.tmin,
                           metadata=epochs.metadata, verbose='error')


def apply_autoreject(epochs, n_interpolate=AUTOREJECT_N_INTERPOLATE, seed=AUTOREJECT_SEED,
                     n_jobs=1):
    """
    AutoReject as the final epoch-level pass. Returns ``(clean_epochs, report)``.

    ONE model for the subject, fitted on every condition together, so the cleaning rule cannot
    itself become condition-specific - a per-condition fit would learn different thresholds for
    MI and for rest and quietly build a contrast out of the cleaning.

    ``n_interpolate`` is capped rather than left at autoreject's wider default: "one electrode
    was transiently contaminated in this trial" and "twenty electrodes were reconstructed and the
    trial kept" are different claims, and the second is not acceptable when the result is a
    spatial ERD map. ``random_state`` is fixed and reported because the fit cross-validates.
    """
    from autoreject import AutoReject

    before = Counter(_epoch_class_names(epochs))
    autoreject = AutoReject(n_interpolate=list(n_interpolate), random_state=seed,
                            picks=mne.pick_types(epochs.info, eeg=True), n_jobs=n_jobs,
                            verbose=False)
    clean, log = autoreject.fit_transform(epochs, return_log=True)
    after = Counter(_epoch_class_names(clean))
    interpolated = None
    if getattr(log, 'labels', None) is not None:
        kept = ~log.bad_epochs
        # label 2 is 'interpolated' in autoreject's reject log
        interpolated = float(np.nanmean((log.labels[kept] == 2).sum(axis=1))) if kept.any() else 0.0
    report = {
        'n_interpolate': list(n_interpolate), 'random_state': seed,
        'before': dict(before), 'after': dict(after),
        'dropped': {name: before[name] - after.get(name, 0) for name in before},
        'dropped_fraction': {name: (before[name] - after.get(name, 0)) / before[name]
                             for name in before},
        'annotation_touched': (int(epochs.metadata['annotation_touched'].sum())
                               if epochs.metadata is not None
                               and 'annotation_touched' in epochs.metadata else None),
        'mean_channels_interpolated_per_kept_epoch': interpolated,
    }
    return clean, report


def remove_recording_common_mode(epochs, column='recording'):
    """
    Subtract each recording's own mean epoch waveform.

    A recording FIXED EFFECT, not session drift - the 1 Hz high-pass already handles temporal
    drift. What this removes is whatever is time-locked and common to all conditions within one
    recording. It uses no labels, so inside a recording it cannot change a class contrast: every
    epoch loses the same waveform. It can only matter where recordings differ in surviving class
    composition, which is what the verification checks.
    """
    if epochs.metadata is None or column not in epochs.metadata:
        raise RuntimeError(f"epochs carry no '{column}' metadata; the recording effect cannot be "
                           f"estimated (file boundaries are lost after concatenation)")
    data = epochs.get_data(copy=True)
    removed = {}
    for name in epochs.metadata[column].unique():
        mask = (epochs.metadata[column] == name).to_numpy()
        mean_waveform = data[mask].mean(axis=0, keepdims=True)
        data[mask] -= mean_waveform
        removed[str(name)] = float(np.abs(mean_waveform).mean())
    return _rebuild(epochs, data), removed


def subtract_pooled_evoked(epochs):
    """
    Subtract each class's evoked, POOLED over all of the subject's recordings. Induced power.

    Pooled rather than per recording: subtracting a class mean scales that class by (1 - 1/n)
    (the identity full_epoch_batch documents), so with 15 MI against 10 rest trials per recording
    the classes get different gains - 3.7% in power. Pooled (45 vs 30) it is 1.15%, and the mean
    is estimated from 3-4x the trials, so less of its own noise lands in every epoch. The
    residual is removed after the TFR by the n/(n-1) correction, where it belongs: there is no
    induced POWER until the TFR exists.

    Returns ``(epochs, counts)``, ``counts`` being the per-class n the correction needs.
    """
    data = epochs.get_data(copy=True)
    names = np.array(_epoch_class_names(epochs))
    counts = {}
    for name in np.unique(names):
        mask = names == name
        data[mask] -= data[mask].mean(axis=0, keepdims=True)
        counts[str(name)] = int(mask.sum())
    return _rebuild(epochs, data), counts


def induced_power_correction(counts):
    """
    The per-class factor ``n/(n-1)`` that debiases induced power. Applied AFTER the TFR.

    Subtracting an estimated evoked leaves ``E[(x_i - xbar)^2] = (1 - 1/n) sigma^2``, so induced
    power is biased low by ``(n-1)/n``, and unequally so when classes have unequal n. This is the
    ordinary Bessel correction.

    IT CANCELS under logratio and percent baseline normalisation - ``log10(cP / cP_base) =
    log10(P / P_base)`` - so for the ERD maps and their cluster statistics it is a no-op. Apply it
    only where ABSOLUTE induced power is compared across conditions with different trial counts,
    and record it either way, with the post-AutoReject counts it came from.
    """
    return {name: (n / (n - 1) if n > 1 else float('nan')) for name, n in counts.items()}



#%%
# ============================================================
# QC: did we remove a component that belongs to the dependent signal?
# ============================================================

# The CORE sensorimotor sites - where a mu/beta source actually peaks. Deliberately excludes
# C5, C6, FC3 and FC4: those sit at the lateral edge of the central row, next to T7/T8, so
# temporalis EMG peaks there routinely. Reviewed across this cohort (15 removed components
# peaking at C5/C6/FC3/FC4): every one was a focal blob on the lateral rim, i.e. muscle or
# electrode noise, and not one peaked on a core site. Watching the lateral row as well produced
# only false alarms.
CORE_SENSORIMOTOR = ('C3', 'C1', 'Cz', 'C2', 'C4', 'FC1', 'FC2', 'FCz',
                     'CP1', 'CP2', 'CP3', 'CP4', 'CPz')
EMG_HF_RATIO = 1.0        # mean power 30-100 Hz over 8-30 Hz; EMG sits above this
MU_PEAK_RATIO = 1.3       # 8-13 Hz peak over the local 1/f trend; a rhythm sits above this


def component_spectral_profile(sources, index, sfreq):
    """
    ``(hf_ratio, mu_peak)`` for one component's source time course.

    The label is not the evidence; the spectrum is. EMG is broadband and RISES into 30-100 Hz,
    so ``hf_ratio > 1``. A sensorimotor rhythm instead has a peak in 8-13 Hz over its own 1/f
    trend, so ``mu_peak > 1``. A component that is low on the first and high on the second is
    the one worth a human's attention, whatever ICLabel called it.
    """
    from scipy.signal import welch

    freqs, psd = welch(sources[index], fs=sfreq, nperseg=int(4 * sfreq))
    band = lambda lo, hi: psd[(freqs >= lo) & (freqs < hi)].mean()
    mu_mask = (freqs >= 8) & (freqs <= 13)
    trend = np.interp(freqs[mu_mask], [7, 14], [band(6, 8), band(13, 15)])
    return float(band(30, 100) / band(8, 30)), float((psd[mu_mask] / trend).max())


def flag_sensorimotor_removals(ica, label_dict, exclude, raw_ica,
                               core=CORE_SENSORIMOTOR):
    """
    Removed components whose topography peaks on a CORE sensorimotor channel.

    This is the standing check on the one risk automatic removal carries here: mu and beta over
    the sensorimotor strip ARE the dependent signal, so a component of that origin must not
    leave silently on an ICLabel probability. Each flagged component is reported with the
    spectral profile that decides what it really is.

    Returns ``[{component, label, probability, peak, hf_ratio, mu_peak, verdict}, ...]`` - empty
    when nothing peaks on a core site, which is the expected case.
    """
    if not len(exclude):
        return []
    mixing, names = ica.get_components(), ica.ch_names
    labels = list(label_dict['labels'])
    probabilities = winning_probabilities(label_dict)
    sources = ica.get_sources(raw_ica).get_data()
    sfreq = raw_ica.info['sfreq']

    flagged = []
    for index in exclude:
        peak = names[int(np.argmax(np.abs(mixing[:, index])))]
        if peak not in core:
            continue
        hf_ratio, mu_peak = component_spectral_profile(sources, index, sfreq)
        verdict = ('emg' if hf_ratio > EMG_HF_RATIO
                   else 'rhythm?' if mu_peak > MU_PEAK_RATIO else 'unclear')
        flagged.append({'component': int(index), 'label': labels[index],
                        'probability': float(probabilities[index]), 'peak': peak,
                        'hf_ratio': hf_ratio, 'mu_peak': mu_peak, 'verdict': verdict})
    if flagged:
        print(f"  !! {len(flagged)} removed component(s) peak on a CORE sensorimotor channel:")
        for item in flagged:
            print(f"     #{item['component']} {item['label']} p={item['probability']:.2f} "
                  f"@{item['peak']} hf={item['hf_ratio']:.2f} mu={item['mu_peak']:.2f} "
                  f"-> {item['verdict']}")
        print("     Check the saved QC figure before trusting this subject's TFRs.")
    return flagged


def save_sensorimotor_qc_figure(ica, raw_ica, flagged, out_path, subject=''):
    """Topography + source PSD for each core-peaking removal, so the flag can be adjudicated."""
    if not flagged:
        return None
    from scipy.signal import welch

    sources = ica.get_sources(raw_ica).get_data()
    mixing = ica.get_components()
    info = mne.pick_info(raw_ica.info, mne.pick_types(raw_ica.info, eeg=True))
    n = len(flagged)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.4), squeeze=False)
    for column, item in enumerate(flagged):
        index = item['component']
        mne.viz.plot_topomap(mixing[:, index], info, axes=axes[0][column], show=False,
                             contours=0, cmap='RdBu_r')
        axes[0][column].set_title(
            f"#{index} {item['label']}\n{item['peak']} p={item['probability']:.2f}\n"
            f"{item['verdict']}", fontsize=9,
            color='crimson' if item['verdict'] != 'emg' else 'black')
        freqs, psd = welch(sources[index], fs=raw_ica.info['sfreq'],
                           nperseg=int(4 * raw_ica.info['sfreq']))
        axes[1][column].loglog(freqs[1:], psd[1:], lw=1)
        axes[1][column].axvspan(8, 13, color='orange', alpha=.25)
        axes[1][column].axvspan(30, 100, color='steelblue', alpha=.15)
        axes[1][column].set_xlim(1, 120)
        axes[1][column].grid(alpha=.3, which='both')
        axes[1][column].set_title(f"hf {item['hf_ratio']:.2f} | mu {item['mu_peak']:.2f}",
                                  fontsize=9)
    fig.suptitle(f"{subject}: removed components peaking on a core sensorimotor channel "
                 f"(orange = mu band, blue = 30-100 Hz)", fontsize=11)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {Path(out_path).name}")
    return out_path


#%%
# ============================================================
# Stage 1, rebuilt: one subject, continuous, end to end
# ============================================================

TRANSIENT_PEAK_V = 300e-6     # annotate_amplitude peak-to-peak criterion
TRANSIENT_MUSCLE_Z = 6.0      # robust z on the 110-140 Hz envelope
ICA_LOW_PASS_HZ = 100.0       # the ICA copy only; ICLabel expects 1-100 Hz


def _build_raw_base(subject, params_dict, paths, montage):
    """
    Every recording of one subject, annotated and filtered but NOT re-referenced, concatenated.

    Pre-reference on purpose. ``set_eeg_reference`` excludes whatever sits in ``info['bads']``
    AT THE TIME IT RUNS and rewrites the data, so a channel promoted later by pass 2 has already
    leaked into every other channel at -1/N. Rebuilding the final decomposition therefore needs
    an object that was never referenced - this one - rather than a patched copy of the working
    data.

    Returns ``(raw_base, bounds, per_recording)`` with ``bounds`` the (name, start, stop) spans
    that become the ``recording`` metadata column.
    """
    raws, bounds, per_recording, offset = [], [], {}, 0.0
    for xdf_file in subject_files(subject, paths):
        raw = standardize_event_labels(
            fix_channel_names_for_subject(read_raw_xdf(xdf_file), subject))
        if 'ACC_X' in raw.ch_names:
            raw.drop_channels(['ACC_X', 'ACC_Y', 'ACC_Z'])
        # AddRefChannel comes from params_dict: hardcoding it False here is what kept FCz,
        # the amplifier's online reference, out of the TFRs entirely. defer_avg_ref=True
        # because this object must stay un-referenced until _reference_and_split (see the
        # docstring above); the reconstructed channel is all-zeros until then.
        raw, _ = apply_montage_and_reference(
            raw, montage, {'AddRefChannel': params_dict.get('AddRefChannel', False),
                           'PerformAvgRef': False, 'bad_electrodes': set()},
            defer_avg_ref=True)
        # the ANALYSIS filtering; the ICA copy adds its low-pass on top of this, so both share a
        # high-pass and ica.apply sees consistent filter provenance
        raw.filter(params_dict['LowPass'], None, verbose='error')
        raw.notch_filter(50., skip_by_annotation=('edge', 'bad_acq_skip'), verbose='error')

        edge = filter_edge_seconds(raw, params_dict['LowPass'], ICA_LOW_PASS_HZ)
        breaks, n_breaks = annotate_long_breaks(
            raw, params_dict['epoch_tmin'], params_dict['epoch_tmax'], edge)
        raw.set_annotations(raw.annotations + breaks)
        transients, persistent, _ = annotate_gross_transients(
            raw, peak=TRANSIENT_PEAK_V, muscle_threshold=TRANSIENT_MUSCLE_Z)
        raw.set_annotations(raw.annotations + transients)

        duration = float(raw.times[-1])
        bounds.append((xdf_file.name, offset, offset + duration))
        per_recording[xdf_file.name] = {
            'seconds': duration, 'n_breaks': n_breaks,
            'break_s': float(breaks.duration.sum()),
            'transient_s': float(transients.duration.sum()),
            'annotated_fraction': float((breaks.duration.sum() + transients.duration.sum())
                                        / duration),
            'amplitude_persistent': persistent,
            'filter_edge_s': round(edge, 3)}
        offset += duration
        raws.append(raw)
    raw_base = mne.concatenate_raws(raws, verbose='error') if len(raws) > 1 else raws[0]
    return raw_base, bounds, per_recording


def _reference_and_split(raw_base, bad_channels, params_dict):
    """
    ``(raw_work, raw_ica)`` from a pre-reference object and a bad set.

    Both derive from the SAME reference, computed over the good channels only, so the ICA
    solution and the data it is applied to share a channel space - only the filtering differs.
    The ICA copy drops the bads outright (rather than leaving them in ``info['bads']``) and is
    asserted clean, because ``ICA.fit`` silently skips ``info['bads']`` and a channel left there
    would never reach the decomposition.
    """
    raw_work = raw_base.copy()
    raw_work.info['bads'] = list(bad_channels)
    raw_work.set_eeg_reference('average', verbose='error')

    raw_ica = raw_work.copy()
    if bad_channels:
        raw_ica.drop_channels(list(bad_channels))
    raw_ica.filter(None, ICA_LOW_PASS_HZ, verbose='error')
    assert raw_ica.info['bads'] == [], (
        f"raw_ica still marks {raw_ica.info['bads']} bad; ICA.fit would skip those channels")
    return raw_work, raw_ica


def prepare_subject_continuous(subject, params_dict=None, tfr_params=None, paths=None,
                               force=False, save=True):
    """
    Stage 1, rebuilt around continuous Raw. Returns the induced epochs and a provenance dict.

    The order is the whole point, so it is spelled out::

        raw_base (annotated, filtered, NOT referenced)
          -> raw_work (bads marked, average reference)  -> raw_ica (bads dropped, + low-pass)
          -> extended infomax + ICLabel -> auto-exclusions -> apply to raw_work
          -> pass-2 adjudication of suspects only
          -> if the bad set grew: rebuild from raw_base and refit ICA ONCE
          -> interpolate -> average reference -> epochs (made once)
          -> AutoReject -> average reference -> recording common mode -> pooled evoked
          -> induced epochs, plus the n/(n-1) factors for whoever needs absolute power

    Nothing here computes a TFR: that is the next stage, which reads the cache this writes.
    """
    paths = paths or project_paths()
    params_dict = params_dict or default_params()
    tfr_params = tfr_params or default_tfr_params()
    cache = _cache_paths(subject, paths)
    if cache.induced.exists() and not force:
        print(f"[{subject}] cache hit: {cache.induced.name}")
        return mne.read_epochs(cache.induced, preload=True, verbose='error'), json.loads(
            cache.meta.read_text()) if cache.meta.exists() else {}

    from .bad_channels import (BAD_CHANNEL_POLICY, CONFIG_NAME as CHANNEL_CONFIG_NAME,
                               adjudicate_suspects, channel_states)

    started = time.time()
    states = channel_states(load_channel_evidence(paths, CHANNEL_CONFIG_NAME)[subject])
    print(f"[{subject}] permanent {states['permanent_bad_preica'] or '-'} | eye-provisional "
          f"{states['provisional_eye_bad'] or '-'} | {len(states['suspect'])} suspect, "
          f"{len(states['strong_suspect'])} strong")

    montage = load_montage(paths.root)
    raw_base, bounds, per_recording = _build_raw_base(subject, params_dict, paths, montage)
    raw_work, raw_ica = _reference_and_split(raw_base, states['permanent_bad_preica'], params_dict)

    auto_threshold = tfr_params.get('iclabel_auto_threshold', ICLABEL_AUTO_THRESHOLD)
    rank = ica_rank(raw_ica, n_good=len(raw_ica.copy().pick('eeg', verbose='error').ch_names))
    ica, label_dict = fit_ica_continuous(raw_ica, tfr_params, n_components=rank)
    exclude, review = iclabel_auto_exclusions(label_dict, auto_threshold=auto_threshold)
    print(summarize_iclabel(label_dict, exclude, review))
    raw_qc = raw_ica          # the ICA's own input, for the sensorimotor QC below
    del raw_ica

    ica.exclude = list(exclude)
    raw_clean = ica.apply(raw_work.copy(), verbose='error')

    verdicts, pass2 = adjudicate_suspects(raw_clean, states)
    promoted = sorted(channel for channel, verdict in verdicts.items() if verdict == 'bad')
    final_bads = sorted(set(states['permanent_bad_preica']) | set(promoted))
    refitted = bool(set(final_bads) != set(states['permanent_bad_preica']))
    print(f"[{subject}] pass 2 promoted {promoted or 'nothing'} -> final bads "
          f"{final_bads or 'none'}")

    if refitted:
        # From raw_base, NEVER from raw_clean: refitting on ICA-cleaned data would estimate the
        # 'final' decomposition on data the provisional one had already altered. And the
        # reference must be recomputed, since the promoted channel contributed to the old one.
        print(f"[{subject}] bad set grew -> one refit from the pre-reference data")
        del raw_clean
        raw_work, raw_ica = _reference_and_split(raw_base, final_bads, params_dict)
        rank = ica_rank(raw_ica, n_good=len(raw_ica.copy().pick('eeg', verbose='error').ch_names))
        ica, label_dict = fit_ica_continuous(raw_ica, tfr_params, n_components=rank)
        exclude, review = iclabel_auto_exclusions(label_dict, auto_threshold=auto_threshold)
        print(summarize_iclabel(label_dict, exclude, review))
        del raw_qc
        raw_qc = raw_ica
        del raw_ica
        ica.exclude = list(exclude)
        raw_clean = ica.apply(raw_work.copy(), verbose='error')
    del raw_base, raw_work

    sensorimotor_flags = flag_sensorimotor_removals(ica, label_dict, exclude, raw_qc)
    if sensorimotor_flags:
        save_sensorimotor_qc_figure(
            ica, raw_qc, sensorimotor_flags,
            subject_figure_dir(subject, 'ICA', paths) / 'sensorimotor_removals.png',
            subject)
    del raw_qc

    if final_bads:
        raw_clean.info['bads'] = list(final_bads)
        raw_clean.interpolate_bads(reset_bads=True, mode='accurate', verbose='error')
    n_eeg = len(raw_clean.copy().pick('eeg', verbose='error').ch_names)
    assert raw_clean.info['bads'] == [], f"bads survived interpolation: {raw_clean.info['bads']}"
    assert n_eeg == len(params_dict['Electorde_Group']), (
        f"{n_eeg} EEG channels after interpolation, expected "
        f"{len(params_dict['Electorde_Group'])} - group stacking needs them all back")
    raw_clean.set_eeg_reference('average', verbose='error')

    epochs = build_experimental_epochs(raw_clean, params_dict, recording_bounds=bounds)
    assert_breaks_clear_of_epochs(raw_clean, epochs.events, params_dict['epoch_tmin'],
                                  params_dict['epoch_tmax'])
    epochs = remap_epoch_events_to_standard(epochs, standard_event_id,
                                            params_dict['desired_events'])
    del raw_clean

    clean, autoreject_report = apply_autoreject(epochs)
    clean.set_eeg_reference('average', verbose='error')   # AutoReject interpolated per epoch
    clean, recording_effect = remove_recording_common_mode(clean)
    induced, counts = subtract_pooled_evoked(clean)
    correction = induced_power_correction(counts)
    print(f"[{subject}] trials {autoreject_report['before']} -> {autoreject_report['after']}; "
          f"n/(n-1) {({k: round(v, 4) for k, v in correction.items()})}")

    meta = {
        'subject': subject,
        'built': date.today().isoformat(),
        'files': [{'name': f.name, 'size': f.stat().st_size}
                  for f in subject_files(subject, paths)],
        'params': _meta_params(params_dict),
        'params_fingerprint': _params_fingerprint(_meta_params(params_dict)),
        'bad_channel_policy': BAD_CHANNEL_POLICY,
        'channels': {'pass1_permanent': states['permanent_bad_preica'],
                     'eye_provisional': states['provisional_eye_bad'],
                     'suspect': states['suspect'], 'strong_suspect': states['strong_suspect'],
                     'pass2_promoted': promoted, 'final_bads': final_bads,
                     'pass2_detail': pass2.get('per_channel', {})},
        'ica': {'method': 'infomax-extended', 'n_components': int(rank),
                'refitted_after_pass2': refitted,
                'exclude': [int(index) for index in exclude],
                'labels': list(label_dict['labels']),
                'probabilities': [float(p) for p in winning_probabilities(label_dict)],
                'borderline': [[int(i), lab, float(p)] for i, lab, p in review],
                'sensorimotor_flags': sensorimotor_flags,
                'auto_threshold': auto_threshold,
                'review_threshold': ICLABEL_REVIEW_THRESHOLD,
                'source': 'iclabel-auto'},
        'autoreject': autoreject_report,
        'induced': {'recording_common_mode': recording_effect, 'counts': counts,
                    'power_correction': correction,
                    'note': 'n/(n-1) applies to ABSOLUTE power only; it cancels under logratio'},
        'per_recording': per_recording,
        'runtime_min': round((time.time() - started) / 60, 1),
    }
    if save:
        paths.cache.mkdir(parents=True, exist_ok=True)
        induced.save(cache.induced, overwrite=True, verbose='error')
        ica.save(cache.continuous_ica, overwrite=True, verbose='error')
        cache.continuous_iclabel.write_text(json.dumps(meta['ica'], indent=1))
        cache.channels.write_text(json.dumps(meta['channels'], indent=1))
        # NOT configs/ica_exclusions.json: that file holds the HUMAN decisions for the stage-1
        # pipeline, and writing automatic entries into it destroys them (it did, once, for S03).
        record_auto_exclusions(subject, exclude, meta, paths)
        cache.continuous_meta.write_text(json.dumps(meta, indent=1))
        print(f"[{subject}] saved {cache.induced.name}, {cache.ica.name} "
              f"({meta['runtime_min']} min)")
    return induced, meta


def load_channel_evidence(paths=None, config_name=None):
    """The bad-channel scan, as written by ``src/bad_channels.scan_cohort``."""
    paths = paths or project_paths()
    if config_name is None:
        from .bad_channels import CONFIG_NAME as config_name
    path = Path(paths.root) / 'configs' / config_name
    if not path.exists():
        raise RuntimeError(f"{path} is missing: run the bad-channel scan (src/bad_channels.py) "
                           f"before preparing subjects - the TFR pipeline decides its channel "
                           f"states from it.")
    return {subject: entry for subject, entry in json.loads(path.read_text()).items()
            if not subject.startswith('_')}


def fit_subject_ica(epochs, tfr_params=None):
    """
    Fit ICA on the epoch data and classify the components with ICLabel.

    The epochs are flattened into a continuous Raw (annotated with one class-labelled
    span per epoch plus a cue marker, so trials stay visible in the sources browser),
    which is also what ICLabel needs as its ``inst``.

    Takes its hyperparameters from the ``ica_*`` keys of the TFR params dict. They used
    to be keyword arguments here, which no caller ever passed - so they were settings
    in name only.

    Returns
    -------
    ica : mne.preprocessing.ICA
    label_dict : dict
        ``mne_icalabel.label_components`` output; also populates ``ica.labels_scores_``.
    raw_from_epochs : mne.io.RawArray
        Keep it: ``ica.plot_sources`` and ``plot_properties`` need the same instance.
    """
    from mne_icalabel import label_components

    tfr_params = tfr_params or default_tfr_params()
    raw_from_epochs = epochs_to_continuous_raw(epochs)
    # One rank is lost to the average reference, so that is the ceiling by default.
    n_components = tfr_params.get('ica_n_components') or len(epochs.ch_names) - 1

    # PerformAsr does NOT need a lower count than that. The worry would be that ASR,
    # which rebuilds its rejected subspaces by projection, leaves the data below full
    # rank and so hands FastICA more components than there is rank to support. It does
    # not: measured on S03_MI1, the smallest relative singular value moves from 1e-12
    # (the average reference's own null space) to 3e-8 with ASR on, i.e. the rank is
    # 63 either way - different windows lose different subspaces, so globally the data
    # still spans everything. Nothing to cap. (mne.compute_rank is no help here in any
    # case: it reports 64 on both, missing even the average reference's lost rank.)

    print(f"Fitting ICA ({n_components} components, {tfr_params['ica_method']}, "
          f"seed {tfr_params['ica_random_state']}) on "
          f"{raw_from_epochs.n_times / raw_from_epochs.info['sfreq']:.0f} s of epoch data...")
    ica = ICA(n_components=n_components, method=tfr_params['ica_method'],
              random_state=tfr_params['ica_random_state'])
    ica.fit(raw_from_epochs, decim=tfr_params['ica_decim'])
    print(f"ICA fitted ({ica.n_components_} components).")

    print("Running ICLabel classification...")
    label_dict = label_components(raw_from_epochs, ica, method='iclabel')
    return ica, label_dict, raw_from_epochs


def prepare_subject(subject, force=False, show=True, params_dict=None, tfr_params=None,
                    paths=None):
    """
    Stage 1: get this subject's epochs and fitted ICA (from cache or from scratch),
    save the ICA diagnostic figures, and show the plots needed to pick components.

    Parameters
    ----------
    subject : str
        Subject code, as returned by `list_subjects`.
    force : bool
        Ignore any cached epochs/ICA and rebuild them.
    show : bool
        Open the interactive component, sources and ICLabel plots. Needs a Qt backend
        (``%matplotlib qt``); the figures are saved either way.

    Returns
    -------
    dict with keys ``epochs``, ``ica``, ``label_dict``, ``raw_from_epochs``, ``suggested``.
    """
    paths = paths or project_paths()
    params_dict = params_dict or default_params()
    tfr_params = tfr_params or default_tfr_params()
    cache = _cache_paths(subject, paths)
    files = subject_files(subject, paths)

    cached = (not force and cache.epochs.exists() and cache.ica.exists()
              and cache.iclabel.exists())
    if cached:
        print(f"[{subject}] loading cached epochs and ICA from {paths.cache.name}/ "
              f"(pass force=True to rebuild)")
        epochs = mne.read_epochs(cache.epochs, preload=True)
        ica = read_ica(cache.ica)
        stored = json.loads(cache.iclabel.read_text())
        label_dict = {'labels': stored['labels'],
                      'y_pred_proba': np.asarray(stored['y_pred_proba'])}
        # read_ica does not restore the ICLabel probability matrix that
        # plot_iclabel_summary reads off the ICA object
        ica.labels_scores_ = np.asarray(stored['scores'])
        raw_from_epochs = epochs_to_continuous_raw(epochs)
        if cache.meta.exists():
            _check_meta(subject, json.loads(cache.meta.read_text()), files, params_dict)
    else:
        epochs = build_subject_epochs(subject, params_dict, paths)
        ica, label_dict, raw_from_epochs = fit_subject_ica(epochs, tfr_params)

        print(f"[{subject}] caching epochs and ICA to {paths.cache.name}/ ...")
        epochs.save(cache.epochs, overwrite=True)
        ica.save(cache.ica, overwrite=True)
        cache.iclabel.write_text(json.dumps({
            'labels': list(label_dict['labels']),
            'y_pred_proba': np.asarray(label_dict['y_pred_proba']).tolist(),
            'scores': np.asarray(ica.labels_scores_).tolist(),
        }, indent=1))
        cache.meta.write_text(json.dumps(
            _build_meta(subject, files, epochs, params_dict), indent=1))

    if params_dict.get('PerformAsr'):
        print(f"[{subject}] note: ASR ran before this ICA "
              f"(cutoff {params_dict.get('asr_cutoff')} SD), so the components below "
              f"were fitted on ASR-cleaned data.")

    suggested = iclabel_suggested_exclusions(label_dict['labels'],
                                             tfr_params['iclabel_exclude_labels'])
    ica_dir = subject_figure_dir(subject, 'ICA', paths)

    # Component topographies: render once, save, then (optionally) re-host the same
    # figure in a scroll area for review — plot_components would otherwise split 59
    # components across separate windows.
    fig = ica.plot_components(picks=range(ica.n_components_), inst=raw_from_epochs,
                              show=False)
    _savefig(fig, ica_dir / 'components.png', paths, tfr_params)
    if show:
        make_figure_scrollable(fig)
    else:
        plt.close(fig)

    fig = plot_iclabel_summary(ica, label_dict, suggest=suggested, show=False,
                               title=f'ICLabel — {subject}')
    _savefig(fig, ica_dir / 'iclabel.png', paths, tfr_params)
    if not show:
        plt.close(fig)

    if show:
        ica.plot_sources(raw_from_epochs, start=0, stop=64)
        plt.show()

    recorded = load_ica_exclusions(paths).get(subject)
    print(f"\n[{subject}] ICLabel suggests excluding: {suggested}")
    if recorded is not None:
        print(f"[{subject}] already recorded: {recorded['exclude']}  "
              f"({recorded.get('note') or 'no note'}, reviewed {recorded.get('reviewed')})")
    print("\nReview the plots, then record your decision with e.g.:\n"
          f"    record_exclusions('{subject}', {suggested}, note='')")

    return {'epochs': epochs, 'ica': ica, 'label_dict': label_dict,
            'raw_from_epochs': raw_from_epochs, 'suggested': suggested}


#%%
# ============================================================
# Stage 2 — the manual decision, recorded to configs/ica_exclusions.json
# ============================================================


def _exclusions_path(paths=None):
    paths = paths or project_paths()
    return paths.configs / 'ica_exclusions.json'


def load_ica_exclusions(paths=None):
    """The recorded per-subject ICA exclusions, ``{subject: {exclude, note, reviewed}}``."""
    path = _exclusions_path(paths)
    if not path.exists():
        return {}
    return json.loads(path.read_text())



AUTO_EXCLUSIONS_NAME = 'ica_exclusions_auto.json'


def auto_exclusions_path(paths=None):
    """``configs/ica_exclusions_auto.json``, or ``..._<cache_label>.json`` for a labelled cache."""
    paths = paths or project_paths()
    label = getattr(paths, 'cache_label', None)
    name = (AUTO_EXCLUSIONS_NAME if not label
            else AUTO_EXCLUSIONS_NAME.replace('.json', f'_{label}.json'))
    return paths.configs / name


def record_auto_exclusions(subject, exclude, meta, paths=None):
    """
    Write the AUTOMATIC ICLabel exclusions, to their own file.

    Separate from ``configs/ica_exclusions.json`` on purpose. That file is the record of
    somebody sitting down and looking at every component for the stage-1 pipeline; these are a
    rule's output for a different pipeline, fitted on different data with a different algorithm,
    so the indices are not even comparable. Merging the two would silently destroy the reviewed
    decisions - which is exactly what happened to S03 before this existed.
    """
    paths = paths or project_paths()
    path = auto_exclusions_path(paths)
    registry = json.loads(path.read_text()) if path.exists() else {}
    registry[subject] = {
        'exclude': sorted(int(index) for index in exclude),
        'labels': meta['ica']['labels'],
        'probabilities': meta['ica']['probabilities'],
        'borderline': meta['ica']['borderline'],
        'sensorimotor_flags': meta['ica']['sensorimotor_flags'],
        'refitted_after_pass2': meta['ica']['refitted_after_pass2'],
        'auto_threshold': meta['ica']['auto_threshold'],
        'bad_channel_policy': meta['bad_channel_policy'],
        'params_fingerprint': meta['params_fingerprint'],
        'source': 'iclabel-auto',
        'written': date.today().isoformat(),
    }
    path.write_text(json.dumps(dict(sorted(registry.items())), indent=1))
    return registry[subject]


def record_exclusions(subject, exclude, note='', paths=None):
    """
    Record which ICA components to remove for one subject (stage 2).

    Merges into ``configs/ica_exclusions.json`` and stamps today's date. Call it again
    to revise a subject; stage 3 always reads the file, never a notebook variable.

    Also stamps the fingerprint of the params the reviewed cache was built with. A
    component index only means anything for the ICA it was picked from: change a
    preprocessing param, rebuild, and ICA refits with a different component order, so
    the recorded indices would silently point at different sources. ``compute_subject_tfrs``
    compares the two and refuses rather than applying them.
    """
    exclude = sorted({int(i) for i in exclude})
    path = _exclusions_path(paths)
    registry = load_ica_exclusions(paths)
    previous = registry.get(subject)
    entry = {'exclude': exclude, 'note': note, 'reviewed': date.today().isoformat()}
    fingerprint = _cached_fingerprint(subject, paths)
    if fingerprint is not None:
        entry['params_fingerprint'] = fingerprint
    registry[subject] = entry
    path.write_text(json.dumps(dict(sorted(registry.items())), indent=1))

    if previous is not None and previous['exclude'] != exclude:
        print(f"[{subject}] exclusions changed {previous['exclude']} -> {exclude}; "
              f"rerun run_tfr_batch(['{subject}']) to refresh its TFRs and figures.")
    print(f"[{subject}] recorded {len(exclude)} component(s) to remove: {exclude}"
          f"{f'  ({note})' if note else ''}")
    return registry[subject]


def existing_tfr_files(subject, paths=None, events=None):
    """
    This pipeline's TFR files for one subject.

    Matched per event name rather than by wildcard, so the legacy files in ``TFRs/``
    (older subjects, ``ClosePalm`` labels, the finer ``decim=2`` grid) are not counted
    as if this pipeline had produced them.
    """
    paths = paths or project_paths()
    events = events or DESIRED_EVENTS
    return [path for path in (paths.tfrs / f'{subject}_{event}_tfr.h5'
                              for event in events) if path.exists()]


def review_status(paths=None, verbose=True):
    """
    Per-subject table of pipeline progress: cached epochs/ICA, recorded exclusions,
    and how many TFR files exist. Use it to see what still needs stage 1 or stage 2.
    """
    paths = paths or project_paths()
    registry = load_ica_exclusions(paths)
    rows = []
    for subject in list_subjects(paths):
        cache = _cache_paths(subject, paths)
        entry = registry.get(subject)
        reviewed_fp = (entry or {}).get('params_fingerprint')
        current_fp = _cached_fingerprint(subject, paths)
        rows.append({
            'subject': subject,
            'n_files': len(subject_files(subject, paths)),
            'cached': ((cache.epochs.exists() and cache.ica.exists())
                       or cache.induced.exists()),
            'reviewed': entry is not None,
            'n_excluded': len((entry or {}).get('exclude') or []) if entry else None,
            # None = nothing to compare (an old entry, or no cache); True = the review
            # was made against params the cache no longer holds, so stage 3 will refuse.
            'stale_review': (None if entry is None or reviewed_fp is None
                             or current_fp is None else reviewed_fp != current_fp),
            'n_tfrs': len(existing_tfr_files(subject, paths)),
            'note': (entry or {}).get('note', ''),
        })

    if verbose:
        if paths.label:
            print(f"TFR label: {paths.label!r}  ->  {paths.tfrs.relative_to(paths.root)}")
        print(f"{'subject':<9}{'files':>6}{'cached':>8}{'reviewed':>10}"
              f"{'removed':>9}{'stale':>7}{'tfrs':>6}   note")
        for row in rows:
            stale = {None: '?', True: 'YES', False: '-'}[row['stale_review']]
            print(f"{row['subject']:<9}{row['n_files']:>6}"
                  f"{'yes' if row['cached'] else '-':>8}"
                  f"{'yes' if row['reviewed'] else '-':>10}"
                  f"{'-' if row['n_excluded'] is None else row['n_excluded']:>9}"
                  f"{stale:>7}{row['n_tfrs']:>6}   {row['note']}")
        todo_stage1 = [r['subject'] for r in rows if not r['cached']]
        todo_stage2 = [r['subject'] for r in rows if r['cached'] and not r['reviewed']]
        stale = [r['subject'] for r in rows if r['stale_review']]
        if todo_stage1:
            print(f"\nneed prepare_subject(): {todo_stage1}")
        if todo_stage2:
            print(f"need record_exclusions(): {todo_stage2}")
        if stale:
            print(f"!! reviewed against different params, stage 3 will refuse: {stale}")
        if not todo_stage1 and not todo_stage2 and not stale:
            print(f"\nall {len(rows)} subject(s) reviewed — run_tfr_batch() is ready")
    return rows


#%%
# ============================================================
# Stage 3 — apply ICA, compute the TFRs, save figures
# ============================================================


def _savefig(fig, path, paths=None, tfr_params=None, attempts=4, pause_s=1.5):
    """
    Save one figure, keeping its own background (plot_topo sets its own facecolor).

    RETRIED, because this is Windows. A freshly created PNG is occasionally held for a moment
    by something outside this process - an indexer, a virus scanner, an open image viewer - and
    ``savefig`` then fails with ``OSError: [Errno 22] Invalid argument``. It happened twice in
    one session, on different files, and cost a 19-subject batch its last subject. The write is
    idempotent, so retrying costs nothing and turns a fatal error back into a pause.
    """
    dpi = (tfr_params or default_tfr_params())['figure_dpi']
    for attempt in range(1, attempts + 1):
        try:
            fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
            break
        except OSError as err:
            if attempt == attempts:
                raise
            print(f"  !! could not write {Path(path).name} ({err}); retry {attempt}/{attempts - 1}"
                  f" in {pause_s}s")
            time.sleep(pause_s)
    paths = paths or project_paths()
    print(f"  saved {path.relative_to(paths.root)}")
    return path


# Where the joint plots drop their topomaps. Layout, not a result: it picks which
# slices are drawn beside the time-frequency image, not what the image contains.
JOINT_TIMEFREQS = [(1.0, 10), (1.0, 20)]


def save_event_figures(tfr, subject, event, out_dir, paths=None, tfr_params=None):
    """
    The three per-condition views of one baselined TFR: the all-channel topographic
    TFR, the joint time-frequency + topomap plot, and one topomap per band averaged
    over the active window. Shared colour limits keep bands and conditions comparable.
    """
    tfr_params = tfr_params or default_tfr_params()
    vlim, bands = tfr_params['vlim'], tfr_params['bands']
    active = tfr_params['active_window']

    fig = tfr.plot_topo(
        baseline=None,      # already applied
        mode=None,
        title=f'TFR of All Channels ({subject} — {event})',
        vmin=vlim[0], vmax=vlim[1],
        fig_facecolor='w',
        font_color='k',
        show=False,
    )
    _savefig(fig, out_dir / f'{event}_topo.png', paths, tfr_params)
    plt.close(fig)

    fig = tfr.plot_joint(
        baseline=None,
        mode=None,
        title=f'Joint TFR ({subject} — {event})',
        timefreqs=JOINT_TIMEFREQS,
        topomap_args=dict(contours=0),
        show=False,
    )
    _savefig(fig, out_dir / f'{event}_joint.png', paths, tfr_params)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(bands), figsize=(6 * len(bands), 4))
    for ax, (band_name, (fmin, fmax)) in zip(np.atleast_1d(axes), bands.items()):
        tfr.plot_topomap(
            tmin=active[0], tmax=active[1],
            fmin=fmin, fmax=fmax,
            baseline=None,
            mode=None,
            vlim=tuple(vlim),
            axes=ax,
            show=False,
        )
        ax.set_title(f'{band_name} ({fmin}-{fmax} Hz) - {event}')
    fig.tight_layout()
    _savefig(fig, out_dir / f'{event}_bands.png', paths, tfr_params)
    plt.close(fig)


def save_contrast_figures(tfrs, subject, out_dir, paths=None, tfr_params=None):
    """
    Joint plot of every pairwise condition difference.

    Both TFRs are baselined against the same WINDOW - which is not the same as against
    the same VALUE. apply_baseline runs inside the per-event loop in
    compute_subject_tfrs, so each condition is divided by its OWN baseline mean, and
    under 'logratio'

        log(P1/B1) - log(P2/B2) = log(P1/P2) - log(B1/B2)

    leaves a residual log(B1/B2) that is CONSTANT IN TIME across the whole epoch. A
    baseline-period difference between the conditions therefore reappears as a flat
    offset in every contrast drawn from this tree, and in every group test built on it.
    compute_subject_trial_power pools the baseline across conditions for exactly this
    reason - see its docstring, third paragraph.

    The difference still needs no further correction - it is the same subtraction the
    group contrasts use. How to READ it depends on ``mode``: under 'logratio' the difference is
    the log ratio between the conditions, up to that log(B1/B2) offset; under 'percent'
    it is the difference of two fractional changes, still expressed relative to that
    baseline.
    """
    tfr_params = tfr_params or default_tfr_params()
    vlim = tfr_params['vlim']
    for cond1, cond2 in itertools.combinations(list(tfrs), 2):
        diff = tfrs[cond1].copy()
        diff.data = tfrs[cond1].data - tfrs[cond2].data
        fig = diff.plot_joint(
            baseline=None,
            mode=None,
            title=f'{subject}: {cond1} - {cond2}',
            timefreqs=JOINT_TIMEFREQS,
            vmin=vlim[0], vmax=vlim[1],
            topomap_args=dict(contours=0),
            show=False,
        )
        _savefig(fig, out_dir / f'{cond1}_minus_{cond2}_joint.png', paths, tfr_params)
        plt.close(fig)


def _assert_review_current(subject, entry, paths):
    """
    Refuse to apply ICA components picked against a different set of params.

    A component INDEX is only meaningful for the decomposition it was chosen from.
    Change a preprocessing param, rebuild the cache, and ICA refits with a different
    component ordering - so the recorded indices still apply cleanly and silently
    remove the wrong sources. This is the check that turns that into an error.

    Entries recorded before the fingerprint existed carry none, and are let through
    with a notice rather than invalidated: their indices are almost certainly fine,
    and there is no evidence either way to act on.
    """
    reviewed = entry.get('params_fingerprint')
    current = _cached_fingerprint(subject, paths)
    if reviewed is None:
        print(f"  note: [{subject}]'s ICA review predates params fingerprinting; "
              f"assuming it still matches. Re-record it to pin it down.")
        return
    if current is not None and reviewed != current:
        raise RuntimeError(
            f"[{subject}] the recorded ICA components were picked against different "
            f"preprocessing params (reviewed {reviewed}, cache now {current}). Component "
            f"indices are only meaningful for the ICA they came from, so applying them "
            f"now would remove the wrong sources. Re-review with "
            f"prepare_subject('{subject}') and record_exclusions('{subject}', [...]).")


def _prepare_tfr_epochs(subject, params_dict, tfr_params, paths):
    """
    The cached epochs, cleaned and ready for a TFR: picked, CSD, low-pass.

    Everything stage 3 does before ``tfr_multitaper``, factored out because
    ``compute_subject_trial_power`` needs the identical starting point. If the two
    reproduced this by hand they could drift - a different pick order, a missed CSD -
    and the per-trial power would silently stop describing the same signal as the
    AverageTFRs it is compared against.

    TWO SOURCES, and which one is used decides what still has to be done here:

    ``<subject>_induced-epo.fif``   the continuous pipeline's output. ICA is already applied,
                                   the bad channels are already interpolated, AutoReject has
                                   already run and the recording and class means are already
                                   subtracted. Applying an ICA again, or centering again, would
                                   be doing each of those twice - so this path does NEITHER.
    ``<subject>_pre_ica-epo.fif``   the stage-1 cache, which still needs the recorded ICA
                                   exclusions applied. The historical path, kept so old trees
                                   remain reproducible.

    CSD stays here in both cases: it belongs after interpolation and the final average
    reference, and before the TFR.

    Returns ``(epochs, ica, entry, cache)``; the last three are what the ICLabel figure needs,
    and are ``None`` on the continuous path, which has no human-recorded entry to show.
    """
    cache = _cache_paths(subject, paths)

    if cache.induced.exists():
        meta = (json.loads(cache.continuous_meta.read_text())
                if cache.continuous_meta.exists() else {})
        print(f"[{subject}] continuous pipeline cache: ICA, interpolation, AutoReject and the "
              f"induced transform are already applied")
        if meta:
            ica_meta = meta.get('ica', {})
            print(f"  {ica_meta.get('n_components')} components, "
                  f"{len(ica_meta.get('exclude', []))} removed"
                  f"{' (refitted after pass 2)' if ica_meta.get('refitted_after_pass2') else ''}"
                  f"; final bads {meta.get('channels', {}).get('final_bads') or 'none'}")
            if ica_meta.get('sensorimotor_flags'):
                print(f"  !! {len(ica_meta['sensorimotor_flags'])} removed component(s) peaked "
                      f"on a core sensorimotor channel - see the subject's ICA QC figure")
        epochs = mne.read_epochs(cache.induced, preload=True, verbose='error')
        epochs = _pick_csd_lowpass(epochs, params_dict, tfr_params, subject)
        # same shape as a recorded entry, so status tables and provenance keep working; 'ica'
        # is None because nothing here applies one - it was applied upstream, on continuous data
        entry = {'exclude': (meta.get('ica') or {}).get('exclude', []),
                 'note': f"iclabel-auto (continuous pipeline, {meta.get('bad_channel_policy')})",
                 'reviewed': meta.get('built'),
                 'params_fingerprint': meta.get('params_fingerprint'),
                 'source': 'iclabel-auto', 'continuous_meta': meta}
        return epochs, None, entry, cache

    if not (cache.epochs.exists() and cache.ica.exists()):
        raise FileNotFoundError(
            f"No cached epochs/ICA for '{subject}'. Run prepare_subject('{subject}') first.")
    entry = load_ica_exclusions(paths).get(subject)
    if entry is None:
        raise KeyError(
            f"No ICA exclusions recorded for '{subject}'. Review it with "
            f"prepare_subject('{subject}') and then call "
            f"record_exclusions('{subject}', [...]).")
    _assert_review_current(subject, entry, paths)

    if cache.meta.exists():
        _check_meta(subject, json.loads(cache.meta.read_text()),
                    subject_files(subject, paths), params_dict)

    epochs = mne.read_epochs(cache.epochs, preload=True)
    ica = read_ica(cache.ica)
    ica.exclude = list(entry['exclude'])
    print(f"[{subject}] removing {len(ica.exclude)} component(s): {ica.exclude}"
          f"  ({entry.get('note') or 'no note'}, reviewed {entry.get('reviewed')})")
    epochs = apply_ica_to_epochs(ica, epochs)

    epochs = _pick_csd_lowpass(epochs, params_dict, tfr_params, subject)
    return epochs, ica, entry, cache


def _pick_csd_lowpass(epochs, params_dict, tfr_params, subject=''):
    """Pick the electrode group, apply CSD, low-pass. Shared by both cache paths."""
    picks = [elec for elec in params_dict['Electorde_Group'] if elec in epochs.ch_names]
    missing = [elec for elec in params_dict['Electorde_Group'] if elec not in epochs.ch_names]
    if missing:
        print(f"  !! {subject} is missing {missing} - its TFRs will not stack with the others")
    epochs.pick(picks)

    print(f"[{subject}] applying current source density...")
    epochs = mne.preprocessing.compute_current_source_density(epochs)
    epochs.filter(None, tfr_params['lowpass'], method=params_dict['filter_method'])
    return epochs


def compute_subject_tfrs(subject, save_h5=True, save_figs=True, save_contrasts=True,
                         params_dict=None, tfr_params=None, paths=None):
    """
    Stage 3 for one subject: apply the recorded ICA exclusions to the cached epochs,
    convert to CSD, and compute + save one baselined TFR per condition.

    Returns ``{event: AverageTFR}``.
    """
    paths = paths or project_paths()
    params_dict = params_dict or default_params()
    tfr_params = tfr_params or default_tfr_params()
    epochs, ica, entry, cache = _prepare_tfr_epochs(subject, params_dict, tfr_params,
                                                    paths)

    # Document what was actually removed, alongside the pre-decision figure. Only the stage-1
    # path can draw this: it is the figure a human's decision was made against, and the
    # continuous pipeline has no such decision - its equivalent QC is the sensorimotor-removal
    # figure written when the components were chosen.
    if save_figs and ica is not None:
        stored = json.loads(cache.iclabel.read_text()) if cache.iclabel.exists() else None
        if stored is not None:
            ica.labels_scores_ = np.asarray(stored['scores'])
            fig = plot_iclabel_summary(
                ica, {'labels': stored['labels']},
                suggest=iclabel_suggested_exclusions(
                    stored['labels'], tfr_params['iclabel_exclude_labels']),
                show=False,
                title=f'ICLabel — {subject} (removed: {ica.exclude})')
            _savefig(fig, subject_figure_dir(subject, 'ICA', paths) / 'iclabel_final.png',
                     paths, tfr_params)
            plt.close(fig)

    tfr_dir = subject_figure_dir(subject, 'TFR', paths)
    n_cycles = resolve_n_cycles(tfr_params)
    tfrs = {}
    for event in params_dict['desired_events']:
        if event not in epochs.event_id:
            print(f"  !! WARNING: [{subject}] has no '{event}' epochs — skipping it.")
            continue
        print(f"[{subject}] computing TFR for {event} ({len(epochs[event])} epochs)...")
        tfr = tfr_multitaper(
            epochs[event],
            freqs=tfr_params['freqs'],
            n_cycles=n_cycles,
            time_bandwidth=tfr_params['time_bandwidth'],
            use_fft=True,
            return_itc=False,
            average=True,
            decim=tfr_params['decim'],
            n_jobs=tfr_params['n_jobs'],
        )
        # BASELINE NORMALISATION. Each (channel, frequency) is divided by its own mean power
        # over the baseline window and logged, so every frequency is expressed as a proportional
        # change from its own pre-cue level. That is NOT the same as removing the 1/f slope:
        # aperiodic activity remains, so 10 Hz and 30 Hz become comparable as proportional
        # changes but not in physiological specificity or SNR, and a condition difference in
        # background power still affects the apparent size of an oscillatory change.
        #
        # average=True means trial power is averaged BEFORE the log, so no Jensen gap is
        # introduced across trials. A gap does remain across baseline TIMES - the mean of
        # log10(P/B) over the baseline window is <= 0 by concavity - measured on this cohort at
        # -0.0022 logratio (-0.50% in power) and, importantly, condition-dependent
        # (MiddleHand -0.0019, FixatedRest -0.0027). Averaging first therefore does not
        # establish the absence of every finite-sample bias involving a logarithm; see
        # tfr_stats.baseline_diagnostics, which records it per cell. Newer MNE offers
        # 'meanlogratio', which subtracts the mean log baseline instead; 1.6.1 does not have it.
        tfr.apply_baseline(tfr_params['baseline'], mode=tfr_params['mode'])
        tfrs[event] = tfr

        if save_h5:
            h5_path = paths.tfrs / f'{subject}_{event}_tfr.h5'
            tfr.save(h5_path, overwrite=True)
            print(f"  saved {h5_path.relative_to(paths.root)}")
        if save_figs:
            save_event_figures(tfr, subject, event, tfr_dir, paths, tfr_params)

    if save_figs and save_contrasts and len(tfrs) > 1:
        save_contrast_figures(tfrs, subject,
                              subject_figure_dir(subject, 'Contrasts', paths), paths,
                              tfr_params)
    return tfrs


#%%
# ============================================================
# Per-trial band power (stage 4c input)
# ============================================================
# dPCA needs trial-resolved data to cross-validate its regularizer and to run a
# condition-shuffle test. Every TFR above is average=True, so this is a second pass.


_TRIAL_POWER_KEYS = ('freqs', 'n_cycles', 'time_bandwidth', 'decim', 'lowpass',
                     'baseline', 'dpca_window', 'dpca_bands', 'bands')

# The preprocessing keys _prepare_tfr_epochs consumes. Narrower than
# _TFR_LIVE_PREPROCESSING because the figure and window settings do not reach the
# cached array.
_TRIAL_LIVE_PREPROCESSING = ('desired_events', 'Electorde_Group', 'PerformAvgRef',
                             'AddRefChannel', 'CenterByClass', 'CenterMode', 'PerformCsd',
                             'PerformAsr', 'filter_method', 'LowPass', 'HighPass',
                             'epoch_tmin', 'epoch_tmax')


def _trial_power_fingerprint(params_dict, tfr_params):
    """Hash of every setting the cached per-trial power actually depends on."""
    payload = {
        'tfr': {key: jsonable(tfr_params[key]) for key in _TRIAL_POWER_KEYS},
        'pre': {key: jsonable(params_dict.get(key)) for key in _TRIAL_LIVE_PREPROCESSING},
    }
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def _trial_power_path(subject, paths=None):
    paths = paths or project_paths()
    return paths.cache / f'{subject}_trialpower.npz'


def compute_subject_trial_power(subject, save=True, force=False, params_dict=None,
                                tfr_params=None, paths=None):
    """
    Per-trial log band power for one subject, ``(n_trials, n_ch, n_bands, n_times)``.

    Stage 4c's input. Runs the same cleaning as stage 3 (via ``_prepare_tfr_epochs``)
    and the same multitaper settings, but with ``average=False``.

    THREE THINGS ABOUT THIS ARE NOT OBVIOUS.

    *The full per-trial TFR is never persisted.* At 165 trials x 64 channels x 31
    frequencies x 551 samples it is 1.4 GB a subject. Each condition is reduced to
    bands and cropped to ``dpca_window`` as soon as it is computed and the TFR is
    dropped, so the peak is one condition (~400 MB) rather than four.

    *The baseline is pooled across conditions, at subject level.* A per-trial baseline
    injects the baseline window's own noise into every trial it divides; a per-condition
    baseline lets a baseline difference between conditions come back out as a condition
    effect, which is exactly the thing stage 4c is measuring. Pooling holds the
    reference fixed while leaving single-trial variability intact. As in MNE's
    ``logratio`` the denominator is the ARITHMETIC mean power over the baseline window,
    logged afterwards.

    *The trial mean of this does not equal the stage-3 AverageTFR.* Stage 3 averages
    power across trials and then takes the log; this logs each trial and leaves the
    averaging to the caller. log(mean) != mean(log) - Jensen's inequality, and the gap
    grows with trial-to-trial variance. That is deliberate: a linear decomposition
    wants the log, where power is roughly additive and roughly Gaussian. The agreement
    that IS checkable, and that ``verify_trial_power`` checks, is at the raw-power
    stage, before either log.

    Returns a namespace with ``power, labels, times, ch_names, band_names, info``.
    """
    paths = paths or project_paths()
    params_dict = params_dict or default_params()
    tfr_params = tfr_params or default_tfr_params()
    out_path = _trial_power_path(subject, paths)
    fingerprint = _trial_power_fingerprint(params_dict, tfr_params)

    if out_path.exists() and not force:
        cached = load_subject_trial_power(subject, paths=paths, fingerprint=fingerprint,
                                          strict=False)
        if cached is not None:
            print(f"[{subject}] per-trial power: reusing cache "
                  f"{out_path.relative_to(paths.root)}")
            return cached

    epochs, _, _, _ = _prepare_tfr_epochs(subject, params_dict, tfr_params, paths)
    n_cycles = resolve_n_cycles(tfr_params)
    bands = resolve_dpca_bands(tfr_params)
    freqs = np.asarray(tfr_params['freqs'], dtype=float)

    base_lo, base_hi = tfr_params['baseline']
    win_lo, win_hi = tfr_params['dpca_window']

    # Accumulated over every condition before anything is divided by it.
    baseline_sum = None
    baseline_count = 0
    log_power, labels, times, ch_names = {}, [], None, None

    for event in params_dict['desired_events']:
        if event not in epochs.event_id:
            print(f"  !! WARNING: [{subject}] has no '{event}' epochs — skipping it.")
            continue
        print(f"[{subject}] per-trial TFR for {event} "
              f"({len(epochs[event])} epochs)...")
        tfr = tfr_multitaper(
            epochs[event],
            freqs=freqs,
            n_cycles=n_cycles,
            time_bandwidth=tfr_params['time_bandwidth'],
            use_fft=True,
            return_itc=False,
            average=False,
            decim=tfr_params['decim'],
            n_jobs=tfr_params['n_jobs'],
        )
        if times is None:
            times, ch_names = tfr.times, list(tfr.ch_names)
            info = tfr.info.copy()
        base_mask = (tfr.times >= base_lo) & (tfr.times <= base_hi)
        win_mask = (tfr.times >= win_lo) & (tfr.times <= win_hi)
        if not base_mask.any():
            raise ValueError(f"baseline {tfr_params['baseline']} selects no samples.")

        # (n_ch, n_freqs), summed over trials AND baseline samples
        contribution = tfr.data[..., base_mask].sum(axis=(0, 3))
        baseline_sum = contribution if baseline_sum is None else baseline_sum + contribution
        baseline_count += tfr.data.shape[0] * int(base_mask.sum())

        log_power[event] = np.log10(tfr.data[..., win_mask]).astype(np.float32)
        labels += [event] * tfr.data.shape[0]
        del tfr

    if not log_power:
        raise RuntimeError(f"[{subject}] has none of {params_dict['desired_events']}.")

    log_baseline = np.log10(baseline_sum / baseline_count).astype(np.float32)
    win_mask = (times >= win_lo) & (times <= win_hi)
    band_names = list(bands)
    band_index = [np.flatnonzero((freqs >= lo) & (freqs <= hi))
                  for lo, hi in (bands[name] for name in band_names)]
    for name, idx in zip(band_names, band_index):
        if not len(idx):
            raise ValueError(f"dpca band {name!r} matched no estimated frequency; "
                             f"check_tfr_params should have caught this.")

    # logratio, then averaged within each band - the same order as stage 3's
    # apply_baseline followed by tfr_group.band_map, so a band means the same thing here
    # as it does on every other figure.
    stacked = []
    for event in log_power:
        ratio = log_power[event] - log_baseline[None, :, :, None]
        stacked.append(np.stack([ratio[:, :, idx, :].mean(axis=2)
                                 for idx in band_index], axis=2))
    power = np.concatenate(stacked).astype(np.float32)

    result = SimpleNamespace(
        power=power, labels=np.array(labels), times=times[win_mask],
        ch_names=ch_names, band_names=band_names, info=info,
        fingerprint=fingerprint, subject=subject)

    if save:
        np.savez(out_path, power=power, labels=np.array(labels),
                 times=times[win_mask], ch_names=np.array(ch_names),
                 band_names=np.array(band_names), fingerprint=fingerprint)
        print(f"  saved {out_path.relative_to(paths.root)}  "
              f"{power.shape}  {power.nbytes / 1e6:.0f} MB")
    return result


def load_subject_trial_power(subject, paths=None, fingerprint=None, strict=True):
    """
    Read a cached per-trial power file, refusing one built under different settings.

    ``strict=False`` returns None instead of raising, which is what
    ``compute_subject_trial_power`` wants when it is deciding whether to recompute.
    ``info`` is not cached (an mne.Info does not round-trip through npz); stage 4c takes
    the montage from the stage-3 TFRs, which cover the same channels.
    """
    paths = paths or project_paths()
    path = _trial_power_path(subject, paths)
    if not path.exists():
        if strict:
            raise FileNotFoundError(
                f"No per-trial power for '{subject}' at {path}. Run "
                f"compute_subject_trial_power('{subject}') first.")
        return None

    with np.load(path, allow_pickle=False) as data:
        cached = str(data['fingerprint'])
        if fingerprint is not None and cached != fingerprint:
            message = (f"[{subject}] cached per-trial power was built under different "
                       f"settings (cache {cached}, now {fingerprint}). Recompute it "
                       f"with force=True.")
            if strict:
                raise RuntimeError(message)
            print(f"  {message}")
            return None
        return SimpleNamespace(
            power=data['power'], labels=data['labels'], times=data['times'],
            ch_names=[str(name) for name in data['ch_names']],
            band_names=[str(name) for name in data['band_names']],
            info=None, fingerprint=cached, subject=subject)


def verify_trial_power(subject, event=None, band=None, params_dict=None,
                       tfr_params=None, paths=None, atol=1e-6):
    """
    Check the per-trial pass against the stage-3 AverageTFR it must agree with.

    Recomputes ONE condition both ways from the same cleaned epochs and compares the
    trial-averaged RAW power - before either path takes a log - because that is where
    the two are genuinely equal. Comparing after the log would fail for a correct
    implementation (see the Jensen note in ``compute_subject_trial_power``).

    Returns the max absolute difference, and raises if it exceeds ``atol``.
    """
    paths = paths or project_paths()
    params_dict = params_dict or default_params()
    tfr_params = tfr_params or default_tfr_params()
    event = event or params_dict['desired_events'][0]

    epochs, _, _, _ = _prepare_tfr_epochs(subject, params_dict, tfr_params, paths)
    shared = dict(freqs=np.asarray(tfr_params['freqs'], dtype=float),
                  n_cycles=resolve_n_cycles(tfr_params),
                  time_bandwidth=tfr_params['time_bandwidth'], use_fft=True,
                  return_itc=False, decim=tfr_params['decim'],
                  n_jobs=tfr_params['n_jobs'])

    averaged = tfr_multitaper(epochs[event], average=True, **shared)
    per_trial = tfr_multitaper(epochs[event], average=False, **shared)

    difference = float(np.max(np.abs(per_trial.data.mean(axis=0) - averaged.data)))
    scale = float(np.mean(np.abs(averaged.data)))
    relative = difference / scale if scale else difference
    print(f"[{subject}/{event}] trial-mean vs AverageTFR: max |diff| = {difference:.3e} "
          f"({relative:.2e} of the mean magnitude)")
    if relative > atol:
        raise AssertionError(
            f"[{subject}/{event}] the per-trial pass does not reproduce the stage-3 "
            f"AverageTFR: relative difference {relative:.2e} > {atol}. The two paths "
            f"have diverged in their preprocessing or their multitaper settings.")
    return difference


def run_trial_power_batch(subjects=None, force=False, params_dict=None, tfr_params=None,
                          paths=None):
    """
    Per-trial power for every reviewed subject. A failing subject is skipped, as in
    ``run_tfr_batch``.

    Returns ``{'results': {subject: namespace}, 'failures': {subject: str}}``.
    """
    paths = paths or project_paths()
    params_dict = params_dict or default_params()
    tfr_params = tfr_params or default_tfr_params()
    registry = load_ica_exclusions(paths)
    if subjects is None:
        subjects = [s for s in list_subjects(paths) if s in registry]
        if not subjects:
            raise RuntimeError(
                "No subject has recorded ICA exclusions yet. Run prepare_subject(<subject>) "
                "and record_exclusions(<subject>, [...]) first.")
    subjects = [subjects] if isinstance(subjects, str) else list(subjects)

    results, failures = {}, {}
    for i, subject in enumerate(subjects, 1):
        print(f"\n{'=' * 70}\n[{i}/{len(subjects)}] {subject}\n{'=' * 70}")
        try:
            results[subject] = compute_subject_trial_power(
                subject, force=force, params_dict=params_dict, tfr_params=tfr_params,
                paths=paths)
        except Exception as err:
            failures[subject] = f'{type(err).__name__}: {err}'
            print(f"  !! FAILED [{subject}]: {failures[subject]}")

    print(f"\n{'=' * 70}\nPer-trial power: {len(results)}/{len(subjects)} subject(s) done")
    for subject, reason in failures.items():
        print(f"  FAILED  {subject}: {reason}")
    return {'results': results, 'failures': failures}


#%%
def jsonable(value):
    """
    Anything in a params dict, as something ``json.dumps`` accepts.

    The TFR dict holds numpy arrays and tuples, which is why provenance cannot just
    dump it: an array raises, and a tuple round-trips as a list anyway.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    return value


def _tfr_provenance(params_dict, tfr_params, subjects, registry, paths):
    """
    What produced this run, written beside its outputs.

    ``analysis_common._run_provenance`` does this for the classifier analyses, but it
    cannot be imported here - analysis_common imports FROM this module - so this is
    the local equivalent. Records BOTH dicts in full: with the parameters cell in
    place they are the run, and until now nothing on disk recorded the TFR half of
    them at all.
    """
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=paths.root,
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        commit = None
    return {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'git_commit': commit or 'unknown',
        'versions': {'mne': mne.__version__, 'numpy': np.__version__},
        'label': paths.label,
        'params': jsonable(params_dict),
        'tfr_params': jsonable(tfr_params),
        'subjects': list(subjects),
        'ica_exclusions': {s: jsonable(registry[s]) for s in subjects if s in registry},
    }


def run_tfr_batch(subjects=None, save_h5=True, save_figs=True, save_contrasts=True,
                  batch_backend='Agg', params_dict=None, tfr_params=None, paths=None):
    """
    Stage 3 for every reviewed subject.

    A failing subject is reported and skipped rather than aborting the batch. Figures
    are rendered on a non-interactive backend by default — otherwise a full run opens
    ~180 Qt windows — and the previous backend is restored afterwards.

    Writes ``tfr_run.json`` beside the h5 files recording both params dicts, so a TFR
    can be traced back to the settings that made it.

    Parameters
    ----------
    subjects : list of str | None
        Defaults to every subject with recorded exclusions, in ``list_subjects`` order.
    batch_backend : str | None
        Matplotlib backend to render into. Pass None to keep the current one.

    Returns
    -------
    dict
        ``{subject: {event: AverageTFR}}`` for the subjects that succeeded.
    """
    paths = paths or project_paths()
    params_dict = params_dict or default_params()
    tfr_params = tfr_params or default_tfr_params()
    registry = load_ica_exclusions(paths)
    if subjects is None:
        subjects = [s for s in list_subjects(paths) if s in registry]
        if not subjects:
            raise RuntimeError(
                "No subject has recorded ICA exclusions yet. Run prepare_subject(<subject>) "
                "and record_exclusions(<subject>, [...]) first; review_status() shows "
                "what is outstanding.")
    subjects = [subjects] if isinstance(subjects, str) else list(subjects)

    previous_backend = matplotlib.get_backend()
    if batch_backend is not None and previous_backend.lower() != batch_backend.lower():
        plt.close('all')
        matplotlib.use(batch_backend, force=True)
        print(f"rendering figures on '{batch_backend}' "
              f"(restoring '{previous_backend}' afterwards)")

    results, failures = {}, {}
    try:
        for i, subject in enumerate(subjects, 1):
            print(f"\n{'=' * 70}\n[{i}/{len(subjects)}] {subject}\n{'=' * 70}")
            try:
                results[subject] = compute_subject_tfrs(
                    subject, save_h5=save_h5, save_figs=save_figs,
                    save_contrasts=save_contrasts, params_dict=params_dict,
                    tfr_params=tfr_params, paths=paths)
            except Exception as err:
                failures[subject] = f'{type(err).__name__}: {err}'
                print(f"  !! FAILED [{subject}]: {failures[subject]}")
            finally:
                plt.close('all')
    finally:
        if batch_backend is not None and previous_backend.lower() != batch_backend.lower():
            matplotlib.use(previous_backend, force=True)

    print(f"\n{'=' * 70}\nBatch summary: {len(results)}/{len(subjects)} subject(s) done"
          f"\n{'=' * 70}")
    print(f"{'subject':<9}{'events':>8}{'tfr h5':>8}{'figures':>9}   conditions")
    for subject in subjects:
        if subject in failures:
            print(f"{subject:<9}{'FAILED':>8}{'':>8}{'':>9}   {failures[subject]}")
            continue
        tfrs = results[subject]
        n_figs = sum(len(list(subject_figure_dir(subject, kind, paths).glob('*.png')))
                     for kind in ('ICA', 'TFR', 'Contrasts'))
        print(f"{subject:<9}{len(tfrs):>8}"
              f"{len(existing_tfr_files(subject, paths)):>8}{n_figs:>9}"
              f"   {', '.join(tfrs)}")
    if results:
        run_path = paths.tfrs / 'tfr_run.json'
        run_path.write_text(json.dumps(
            _tfr_provenance(params_dict, tfr_params, sorted(results), registry, paths),
            indent=1))
        print(f"\n  saved {run_path.relative_to(paths.root)}")
    if failures:
        print(f"\nRerun the failures with run_tfr_batch({list(failures)}).")
    return results
# %%
