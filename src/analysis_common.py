#%%
"""
Shared machinery for the per-subject batch analyses.

``windowed_batch`` and ``full_epoch_batch`` are peers: both preprocess the same
subjects the same way, cache the same epochs, balance them the same way and
cross-validate over the same folds. Everything that is genuinely common lives
here so neither analysis has to import the other, and so a change to the
preprocessing contract cannot silently apply to only one of them.

Nothing analysis-specific belongs in this module - no evaluation modes, no summary
tables, no plots of a particular metric.

OUTPUT LAYOUT
-------------
One tree per class set, both analyses inside it, cache shared between them:

    Analysis/<label>/
        Cache/              <subject>_<variant>-epo.fif (+ _meta.json)
        Windowed/           Figures/, Metrics/, windowed_summary.{csv,json}
        FullEpoch/          Figures/, Metrics/, full_epoch_summary.{csv,json}

``<label>`` identifies the class set (see run_label), so runs with different
``desired_events`` cannot overwrite, or silently reuse, each other's results.

NOTE: under IPython, importing this module (through ``src.preprocessing``) switches
matplotlib to the Qt backend for interactive figures; a plain interpreter is fine too.
"""

import copy
import json
import re
import subprocess
import time
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np
from pyxdf import load_xdf
from sklearn.model_selection import RepeatedStratifiedKFold

from . import params_spec
from .group_analysis import _get_classes_initials
from .preprocessing import (ASR_BACKENDS, ASR_ESTIMATORS, ASR_METHOD_BACKENDS,
                            ASR_METHODS, CENTER_MODES, EVENT_LABEL_ALIASES,
                            get_subject_bad_electrodes)
from .tfr_batch import ELECTRODE_GROUPS as _TFR_ELECTRODE_GROUPS
# list_subjects / subject_files are re-exported for the analysis modules and
# their notebooks, which import them from here rather than from tfr_batch.
from .tfr_batch import build_subject_epochs, list_subjects, subject_files  # noqa: F401

#%%
# ============================================================
# Configuration shared by every analysis
# ============================================================

ELECTRODE_GROUPS = dict(_TFR_ELECTRODE_GROUPS)
ELECTRODE_GROUPS['FC'] = ['FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6']

ELECTRODE_GROUP_NAMES = 'FC+C+CP+P'
DESIRED_EVENTS = ['MiddleHand', 'LeftHand', 'RightHand', 'FixatedRest']

# Balancing applies only when this class is present, and subsamples it down to the
# smallest other class. 'Rest' is the over-represented class in the paradigms that
# have it, which is what the original class_to_subsample='Rest' was written for.
# The 4-class MI config has no 'Rest', so it runs unbalanced by design.
BALANCE_TRIGGER_CLASS = 'Rest'

# One full preprocessing run per subject per variant; what the epoch CACHE is keyed
# on. A VARIANT is a preprocessing setting, not an evaluation mode: subject_params
# derives the centering params from the variant name, and each analysis module pairs
# variants into its own <train>2<test> modes (see the MODES dict in windowed_batch,
# full_epoch_batch and session_batch). Nothing about those modes belongs here.
#
# ORDER MATTERS. 'centered' must stay first - _meta_from_cache walks this tuple and
# takes the first cache that exists. Append new variants at the end.
#
# Each run costs a preprocessing pass and a multi-GB .fif, so the batch modules load
# only the variants their selected modes actually name - see variants_for_recipes.
EPOCH_VARIANTS = ('centered', 'uncentered', 'trial', 'grand')

# variant -> (CenterByClass, CenterMode). The ONE place the variant vocabulary meets
# the preprocessing params, and the reason a variant name means exactly one recipe.
#
# The first two rows are FROZEN. The epoch cache compares _META_PARAM_KEYS field by
# field (_check_meta), so 'uncentered' spelling its recipe 'none' instead of 'class'
# - which reads better, since CenterByClass=False makes CenterMode moot - would mark
# every cached .fif under Analysis/*/Cache/ stale and force a full rebuild to reach
# byte-identical epochs. Not worth it.
#
# The new rows set CenterByClass=True because it is the master on/off switch: with it
# False, preprocessing._effective_center_mode collapses to 'none' whatever CenterMode
# says. 'True' here means "the centering step runs", not "per class".
_VARIANT_CENTERING = {
    'centered':   (True,  'class'),   # per-class means, per recording. Label-dependent.
    'uncentered': (False, 'class'),   # nothing subtracted.
    'trial':      (True,  'trial'),   # per-trial common average reference. Label-free.
    'grand':      (True,  'grand'),   # per-recording grand mean. Label-free.
}


def variants_for_recipes(recipes, recipe_variants):
    """
    The epoch variants a set of centering recipes needs, in EPOCH_VARIANTS order.

    Without this every run would build every variant: a default c2c-only full-epoch
    run would pay for a preprocessing pass and a multi-GB cache per unused variant.
    ``recipe_variants`` is the calling module's {recipe: variant} map - the modules
    disagree on which recipes they support, so it is not a constant here.
    """
    wanted = {recipe_variants[recipe] for recipe in recipes}
    return tuple(v for v in EPOCH_VARIANTS if v in wanted)

CV_N_SPLITS = 5
CV_N_REPEATS = 2
CV_RANDOM_STATE = 22
RANDOM_SEED = 22          # np.random + random, both used unseeded upstream

FIGURE_DPI = 150

# Params that invalidate a cached epochs file when they change.
_META_PARAM_KEYS = ('PerformCsd', 'PerformAvgRef', 'AddRefChannel', 'CenterByClass',
                    'CenterMode', 'filter_method', 'epoch_tmin', 'epoch_tmax', 'LowPass', 'HighPass',
                    'Electorde_Group', 'bad_electrodes', 'desired_events',
                    'InterpolateBads', 'ApplyICA', 'ica_threshold', 'ica_source',
                    'PerformAsr', 'asr_backend', 'asr_cutoff', 'asr_max_bad_chans',
                    'asr_method', 'asr_estimator',
                    'BaselineWhiten', 'baseline_window', 'baseline_estimator')

# What a meta that predates a key was necessarily built with. Only keys ADDED to
# _META_PARAM_KEYS after caches already existed need an entry: without one,
# _check_meta reads the cache's silence as None, compares it against the current
# default, and declares every .fif in the tree stale - a multi-GB rebuild to reach
# byte-identical epochs. Every ASR key defaults to 'ASR off', which is precisely
# what the runs that wrote those caches did.
_META_PARAM_DEFAULTS = {'PerformAsr': False, 'asr_backend': 'asrpy',
                        'asr_cutoff': 20, 'asr_max_bad_chans': 0.1,
                        'asr_method': 'euclid', 'asr_estimator': 'lwf',
                        'CenterMode': 'class',
                        'InterpolateBads': False,
                        'ApplyICA': False,
                        'ica_threshold': 0.80,
                        # Every ICA cache built before ica_source existed read the 0.80
                        # stage-1 run in Cache/ - including the 'ica90' ones, which
                        # re-thresholded it. So they read as 'Cache', and an ica90 cache is
                        # stale against today's ICA_STAGE1[0.90] source.
                        'ica_source': 'Cache',
                        'BaselineWhiten': False,
                        'baseline_window': [-2.5, -0.5],
                        'baseline_estimator': 'oas'}

# Keys whose ABSENCE from the current params dict also means the default (see _check_meta).
_MISSING_MEANS_DEFAULT = ('ApplyICA', 'ica_threshold', 'ica_source')

# Every params key the pipeline reads, grouped by how a NOTEBOOK should treat it.
# The notebooks spell the whole dict out in a parameters cell, so the distinction
# between "edit this" and "editing this does nothing" has to be stated somewhere the
# reader can see; describe_params prints these groupings and check_params uses the
# key set to turn a typo from a silent no-op into an error.
PARAM_GROUPS = {
    # Edit freely - these reach the pipeline exactly as written.
    'active': ('desired_events', 'class_merge', 'Electorde_Group', 'PerformAvgRef',
               'AddRefChannel', 'InterpolateBads', 'bad_electrode_source', 'ApplyICA',
               'ica_threshold',
               'CenterByClass', 'CenterMode', 'PerformCsd', 'PerformAsr', 'asr_backend',
               'asr_cutoff', 'asr_max_bad_chans', 'asr_method', 'asr_estimator',
               'BaselineWhiten', 'baseline_window', 'baseline_estimator',
               'filter_method', 'LowPass', 'HighPass',
               'epoch_tmin', 'epoch_tmax', 'classifier_window_s', 'classifier_window_e',
               'windowed_prediction_params', 'augmentation_params', 'pipeline_name'),
    # Read only by the CSP / FBCSP / FBRK pipelines - inert while pipeline_name is
    # 'ts+FGDA'. Absent from default_params(), the last three: a cell that does not
    # set them takes the library defaults in training.py, and describe() stays quiet.
    'pipeline': ('n_components', 'n_components_fbcsp', 'fbcsp_k', 'filters_bands',
                 'fbrk_bands', 'svm_C', 'svm_kernel', 'svm_probability', 'lr_C',
                 'lda_shrinkage', 'recenter', 'align_by_recording',
                 'dpca_n_components', 'dpca_lambda', 'dpca_smooth_s',
                 'dl_resample_to', 'dl_epochs', 'dl_batch_size', 'dl_lr'),
    # Written by the pipeline itself; an edit in a notebook is silently discarded.
    'auto': ('bad_electrodes', 'events_trigger_dict',
             'epoch_tmins_and_maxes_grid', 'sfreq', 'ica_file', 'ica_exclude', 'ica_source'),
}

PARAM_DOCS = {
    'desired_events': 'classes to decode; also names the Analysis/<label>/ tree',
    'class_merge': "merge classes after loading, e.g. {'Idle': ['FixatedRest', 'Rest']};"
                   " the sources must be in desired_events. Not a cache key (the cache"
                   " holds the source classes). full_epoch_batch only; set LABEL",
    'Electorde_Group': 'channel picks, and the order the classifier sees them in',
    'PerformAvgRef': 'average re-reference',
    'AddRefChannel': 'reconstruct FCz (the online reference); requires PerformAvgRef',
    'InterpolateBads': 'spherical-spline interpolate bad_electrodes instead of dropping'
                       ' them, before the average reference: every subject then keeps the'
                       ' full Electorde_Group. Costs one covariance rank per channel, which'
                       " the pipelines' OAS shrinkage absorbs",
    'bad_electrode_source': "where subject_params takes bad_electrodes from: 'default' (the"
                            " current rule - the detected, reviewed list) or 'manual' (only"
                            " the hand-written bad_elecs_dict, as the real-time sessions"
                            " used). ApplyICA brings its own bad set, so it overrides"
                            " 'default' and refuses 'manual'",
    'ApplyICA': "apply the TFR pipeline's continuous ICA (Cache/<S>_continuous-ica.fif)"
                ' before interpolation; bad_electrodes then become THAT fit\'s bad set.'
                ' Needs InterpolateBads and PerformAvgRef. Fitted on the whole session:'
                ' label-free but not real-time-legal',
    'ica_threshold': 'ICLabel auto-exclusion threshold for ApplyICA: an artifact-class'
                     ' component is removed when its winning probability is >= this.'
                     ' 0.80 = the stored exclusions',
    'CenterByClass': 'mean removal on/off; each epoch variant overrides it per build',
    'CenterMode': "WHICH mean CenterByClass removes: 'class' (the class's own,"
                  " needs a trial's label, the historical behaviour), 'grand' (every"
                  " epoch in the recording, label-free) or 'trial' (the trial's own"
                  " channel mean, i.e. a re-reference); derived from the epoch variant"
                  " here, so a cell setting it reaches single-variant callers only",
    'PerformCsd': 'current-source-density transform',
    'PerformAsr': 'run ASR on the continuous data before ICA / epoching',
    'asr_cutoff': 'ASR rejection threshold, SD of the clean calibration data',
    'asr_max_bad_chans': 'max bad-channel fraction a calibration window may have',
    'asr_backend': "'asrpy' or 'meegkit'; riemann needs meegkit",
    'asr_method': "'euclid' or 'riemann' (Blum et al.; meegkit backend only)",
    'asr_estimator': "meegkit covariance estimator; riemann needs 'lwf' here",
    'BaselineWhiten': 'NOT IMPLEMENTED - the recipe was removed from preprocessing;'
                      ' the key is kept only so old cache metas stay comparable.'
                      ' check_params raises if you turn it on',
    'baseline_window': 'the pre-cue window BaselineWhiten estimates from, s (tuple)',
    'baseline_estimator': "covariance estimator for the baseline window; 'oas' or"
                          " 'lwf' shrink, 'scm' is singular-prone at 2 s x ~35 ch",
    'filter_method': "MNE filter method ('iir' / 'fir')",
    'LowPass': 'band-pass low edge, Hz',
    'HighPass': 'band-pass high edge, Hz',
    'epoch_tmin': 'epoch crop start, s relative to cue',
    'epoch_tmax': 'epoch crop end, s',
    'classifier_window_s': 'training crop start, s',
    'classifier_window_e': 'training crop end, s',
    'windowed_prediction_params': 'prediction sliding window {win_len, win_step}, s',
    'augmentation_params': 'training-set sliding window; win_len 0 disables it',
    'pipeline_name': 'classifier pipeline; also part of the saved metric filenames',
    'dl_resample_to': 'Hz the convnet pipelines decimate to (eegnet only)',
    'dl_epochs': 'max training epochs for the convnet pipelines',
    'dl_batch_size': 'minibatch size for the convnet pipelines',
    'dl_lr': 'AdamW learning rate for the convnet pipelines',
    'recenter': 'whiten each batch by its own riemannian mean before the tangent'
                ' space (ts+lda / ts+FGDA); unsupervised session adaptation',
    'align_by_recording': '+drct in the windowed analysis: per fold, whiten each'
                          " recording by the riemannian mean of ITS TRAINING crops"
                          ' (leak-free; needs recording ids). Not with +rct',
    'lda_shrinkage': "LDA shrinkage for every pipeline ending in one: None (svd,"
                     " the historical default), 'auto', or a float in [0, 1]",
    'dpca_n_components': 'dPCA components kept from the condition marginalization '
                         '(dpca+ts+lda only); 12 -> 78 tangent features, vs 666 raw',
    'dpca_lambda': "dPCA ridge lambda (dpca+ts+lda only); 'auto' cross-validates it "
                   "inside each training fold",
    'dpca_smooth_s': 'envelope smoothing the dPCA filter is fitted on, s '
                     '(dpca+ts+lda only)',
    'n_components': 'CSP components (CSP pipelines only)',
    'n_components_fbcsp': 'CSP components per band AND class (fbcsp+lda only); even',
    'fbcsp_k': 'MIBIF features kept before pairing (fbcsp+lda only)',
    'filters_bands': 'FBCSP filter bank, Hz (fbcsp+lda only)',
    'fbrk_bands': 'FBRK filter bank, Hz (fbrk+svm only); keep inside LowPass..HighPass',
    'svm_C': 'SVM regularisation (fbrk+svm only)',
    'svm_kernel': 'SVM kernel (fbrk+svm only)',
    'svm_probability': 'fit SVM probabilities; only for a model a live loop calls predict_proba on',
    'lr_C': 'logistic-regression inverse regularisation (ts+lr only); src/benchmark.py'
            ' tunes it by inner CV, this is the untuned value',
    'bad_electrodes': 'per subject, from get_subject_bad_electrodes - set by subject_params',
    'events_trigger_dict': "per subject, from epochs.event_id - set by the batch",
    'epoch_tmins_and_maxes_grid': 'vestigial: read nowhere in this repo',
    'sfreq': "sampling rate; the CV runners set it from epochs.info before"
             " fitting, and fbrk+svm / shallowfbcspnet read it",
    'ica_file': 'per subject, set by subject_params when ApplyICA is on',
    'ica_exclude': 'per subject, set by subject_params from ica_threshold',
    'ica_source': "the stage-1 run the ICA and its bad set come from (ICA_STAGE1), set by"
                  " subject_params from ica_threshold",
}

KNOWN_PARAM_KEYS = frozenset(key for group in PARAM_GROUPS.values() for key in group)

_PARAM_GROUP_TITLES = {
    'active': 'ACTIVE',
    'pipeline': "PIPELINE KNOBS - each is read by one pipeline family only, "
                "so {pipeline!r} ignores the rest",
    'auto': 'SET AUTOMATICALLY - edits here are discarded',
}


#%%
# ============================================================
# Run label, paths and parameters
# ============================================================

def run_label(params_dict=None, label=None):
    """
    Directory-safe tag identifying a run's class set, e.g. 'MH_LH_RH_FR' or 'LH_RH'.

    Every output of a run is nested under this, so runs with different
    ``desired_events`` cannot overwrite or silently reuse each other's results.

    Built with ``group_analysis._get_classes_initials``, the same helper that already
    names the per-subject files inside ``Metrics/Individuals/``, so the folder and the
    filenames inside it agree.

    Derived from the **requested** ``desired_events``, not the per-subject resolved
    list: a subject missing one class must still land in the run's folder rather than
    scattering into one of its own. Pass ``label`` to override - useful when the same
    classes are run with different filters or electrode groups.
    """
    if label:
        return str(label)
    events = (params_dict or default_params())['desired_events']
    return _get_classes_initials(list(events))


def project_paths(root=None, label=None, params_dict=None, analysis=None):
    """
    Resolve this run's directories, creating the output ones if needed.

    The root is derived from this file's location rather than the working directory,
    so it is identical whether the caller runs from ``notebooks/`` or the repo root.

    Layout is one tree per class set, with both analyses inside it::

        Analysis/<label>/Cache/            shared by every analysis
        Analysis/<label>/Windowed/...
        Analysis/<label>/FullEpoch/...

    The cache sits beside the analyses rather than inside one of them, because both
    consume the identical preprocessed epochs and neither owns them.

    Without ``analysis`` you get the label-level paths (``analysis_root``, ``cache``);
    with ``analysis='Windowed'`` you additionally get ``out``, ``figures``,
    ``group_figures``, ``metrics_individual`` and ``metrics_group`` beneath it.
    """
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    label = run_label(params_dict, label)
    analysis_root = root / 'Analysis' / label
    paths = SimpleNamespace(
        root=root,
        recordings=root / 'Recordings',
        label=label,
        analysis=analysis,
        analysis_root=analysis_root,
        cache=analysis_root / 'Cache',
    )
    made = [paths.cache]
    if analysis:
        out = analysis_root / analysis
        paths.out = out
        paths.figures = out / 'Figures'
        paths.group_figures = out / 'Figures' / 'Group'
        paths.metrics_individual = out / 'Metrics' / 'Individuals'
        paths.metrics_group = out / 'Metrics' / 'Group'
        made += [paths.figures, paths.group_figures,
                 paths.metrics_individual, paths.metrics_group]
    for out_dir in made:
        out_dir.mkdir(parents=True, exist_ok=True)
    return paths


def subject_figure_dir(subject, variant, paths=None):
    """``Benchmark/<label>/Figures/<subject>/<variant>/``, created on demand."""
    paths = paths or project_paths()
    out_dir = paths.figures / subject / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _variant_dir(parent, variant):
    out_dir = parent / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def default_params(electrode_group_names=ELECTRODE_GROUP_NAMES, desired_events=None):
    """
    The benchmark's parameters, inherited from notebooks/Main_Experiment.ipynb.

    ``bad_electrodes`` is left empty here and filled in per subject by
    ``subject_params``, which is the only sanctioned way to build a per-subject dict.
    """
    params_dict = {}
    params_dict['PerformCsd'] = False
    params_dict['PerformAsr'] = False       # ASR before ICA; see
                                            # preprocessing.apply_asr
    params_dict['asr_backend'] = 'asrpy'    # 'meegkit' for riemannian ASR
    params_dict['asr_cutoff'] = 20
    params_dict['asr_max_bad_chans'] = 0.1
    params_dict['asr_method'] = 'euclid'
    params_dict['asr_estimator'] = 'lwf'    # meegkit only; riemann needs it
    params_dict['PerformAvgRef'] = True
    params_dict['AddRefChannel'] = True     # reconstruct FCz, the online reference
    params_dict['CenterByClass'] = True     # mean removal on/off; the epoch
                                            # variants override it per build
    params_dict['CenterMode'] = 'class'     # WHICH mean; see preprocessing.center_epochs
    # Per-trial baseline whitening. OFF by default so every existing cache and
    # result is unaffected; turning it on rebuilds the epoch cache, so set LABEL
    # too if you want the whitened and unwhitened trees side by side.
    params_dict['BaselineWhiten'] = False
    params_dict['baseline_window'] = (-2.5, -0.5)
    params_dict['baseline_estimator'] = 'oas'
    params_dict['Electorde_Group'] = [
        elec for group in electrode_group_names.split('+')
        for elec in ELECTRODE_GROUPS[group]
    ]
    params_dict['bad_electrodes'] = {}
    params_dict['InterpolateBads'] = False  # historical behaviour: bads are dropped
    params_dict['ApplyICA'] = False         # TFR continuous ICA before interpolation
    params_dict['ica_threshold'] = 0.80     # ICLabel auto-exclusion threshold for it
    params_dict['filter_method'] = 'iir'
    params_dict['epoch_tmins_and_maxes_grid'] = [-5, 6]
    params_dict['epoch_tmin'] = -5
    params_dict['epoch_tmax'] = 6
    params_dict['n_components'] = 8
    params_dict['LowPass'] = 8
    params_dict['HighPass'] = 32
    params_dict['filters_bands'] = [[7, 12], [12, 20], [20, 28], [28, 35]]
    params_dict['augmentation_params'] = {'win_len': 0, 'win_step': 0.25}
    params_dict['classifier_window_s'] = 0.2
    params_dict['classifier_window_e'] = 4
    params_dict['windowed_prediction_params'] = {'win_len': 2, 'win_step': 0.25}
    params_dict['pipeline_name'] = 'ts+FGDA'
    params_dict['n_components_fbcsp'] = 4   # m=2 filter PAIRS per band and
                                           # class, as in Ang et al.
    params_dict['desired_events'] = list(desired_events or DESIRED_EVENTS)
    return params_dict


def subject_params(subject, variant, params_dict=None, paths=None):
    """
    A private params dict for one subject and one EPOCH VARIANT.

    ``variant`` is a preprocessing setting, not an evaluation mode - the modes pair
    these up afterwards.

    Deep-copies before touching anything: ``bad_electrodes``, ``events_trigger_dict``
    and ``desired_events`` are all per-subject, and a shared dict would let one
    subject silently contaminate the next. ``classifier_training`` inverts
    ``events_trigger_dict`` to build the label space, so a stale one produces a wrong
    label space rather than an error.

    ``CenterByClass`` and ``CenterMode`` are the ACTIVE params this overrides: together
    they ARE the variant. A params cell supplies the defaults (and the values
    single-variant callers get) while the variant being built wins here. Honouring the
    cell values instead would build every variant identically and collapse every
    cross-centering mode into u2u without an error - ``check_params`` warns when a cell
    sets either to a non-default.

    Both come from ``_VARIANT_CENTERING``, so a variant name maps to exactly one recipe
    and nothing can redefine it downstream: the ``<train>2<test>`` modes built on these
    names (see the recipe table in ``full_epoch_batch``) go on meaning what they say.
    A cell setting ``CenterMode='grand'`` reaches single-variant callers only.
    """
    if variant not in EPOCH_VARIANTS:
        raise ValueError(f"variant must be one of {EPOCH_VARIANTS}, got {variant!r}")
    params = copy.deepcopy(params_dict or default_params())
    params['bad_electrodes'] = get_subject_bad_electrodes(
        subject, source=params.get('bad_electrode_source', 'default'))
    if params.get('ApplyICA'):
        (params['bad_electrodes'], params['ica_file'], params['ica_exclude'],
         params['ica_source']) = ica_setup(subject, params.get('ica_threshold', 0.80), paths)
    params['CenterByClass'], params['CenterMode'] = _VARIANT_CENTERING[variant]
    return params


# {ICLabel threshold: (stage-1 cache directory, auto-exclusions file)}: the TFR stage-1
# run made AT that threshold. Each is its own run - tfr_batch.prepare_subject_continuous
# adjudicates the bad channels after a first ICA cleaning and refits once if the bad set
# grew, so a stricter threshold can end with a different bad set and a different
# decomposition (at 0.90: S03, S04, S17, S06). Re-thresholding the 0.80 fit is therefore NOT
# the 0.90 pipeline, and a threshold with no run of its own is refused.
ICA_STAGE1 = {0.80: ('Cache', 'ica_exclusions_auto.json'),
              0.90: ('Cache/ica90', 'ica_exclusions_auto_ica90.json')}


def ica_setup(subject, threshold=0.80, paths=None):
    """
    ``(bad_channels, ica_file, exclude, source)`` for applying the TFR pipeline's continuous
    ICA made at ``threshold``.

    The decomposition is the one tfr_batch.prepare_subject_continuous fitted and saved as
    ``<source>/<S>_continuous-ica.fif`` - extended infomax on the whole session - where
    ``source`` is ICA_STAGE1's directory for the threshold. Its bad set comes with it: that
    ICA was fitted with exactly ``channels.final_bads`` removed (and the eye and
    temporal-edge channels KEPT, so it could find the eye and muscle components), so
    applying it demands that same set and no other.

    ``exclude`` is ICLabel's rule (tfr_batch.iclabel_auto_exclusions) re-run at
    ``threshold`` on that run's stored labels and winning probabilities - no refit - and
    must reproduce the list the run stored.
    """
    from .tfr_batch import iclabel_auto_exclusions
    matches = [t for t in ICA_STAGE1 if np.isclose(threshold, t)]
    if not matches:
        raise ValueError(f"[{subject}] no TFR stage-1 run was made at ICLabel threshold "
                         f"{threshold}; runs exist for {sorted(ICA_STAGE1)}. Run "
                         f"prepare_subject_continuous with iclabel_auto_threshold={threshold} "
                         f"(its own cache_label) and register it in ICA_STAGE1.")
    source, exclusions_name = ICA_STAGE1[matches[0]]
    paths = paths or project_paths()
    root = Path(paths.root)
    ica_file = root / source / f'{subject}_continuous-ica.fif'
    meta_file = root / source / f'{subject}_continuous_meta.json'
    for path in (ica_file, meta_file):
        if not path.exists():
            raise FileNotFoundError(f"[{subject}] ApplyICA needs {path} - run the TFR stage 1 "
                                    f"(tfr_batch.prepare_subject_continuous) first.")
    meta = json.loads(meta_file.read_text())
    if not np.isclose(meta['ica'].get('auto_threshold', 0.80), threshold):
        raise RuntimeError(f"[{subject}] {meta_file} was made at ICLabel threshold "
                           f"{meta['ica'].get('auto_threshold')}, not {threshold}")
    auto = json.loads((root / 'configs' / exclusions_name).read_text())[subject]
    if auto.get('params_fingerprint') != meta.get('params_fingerprint'):
        raise RuntimeError(f"[{subject}] {exclusions_name} and {meta_file.name} come "
                           f"from different fits")
    exclude, _ = iclabel_auto_exclusions(
        {'labels': auto['labels'], 'y_pred_proba': auto['probabilities']},
        auto_threshold=threshold)
    exclude = sorted(int(i) for i in exclude)
    stored = (sorted(auto['exclude']), sorted(meta['ica']['exclude']))
    if not (exclude == stored[0] == stored[1]):
        raise RuntimeError(f"[{subject}] re-deriving the exclusions at {threshold} does "
                           f"not reproduce the stored lists {stored}")
    return sorted(meta['channels']['final_bads']), str(ica_file), exclude, source


# Keys whose value is too long to print, and the unit to count them in.
_PARAM_SUMMARIZE = {'Electorde_Group': 'ch'}


def describe_params(params_dict=None):
    """
    Print every params key, grouped, with a ``*`` where it differs from the default.

    The notebooks spell the whole dict out in a parameters cell, so this is the
    readback: it names the keys the pipeline actually reads, says which of them the
    current ``pipeline_name`` ignores, and which are overwritten downstream - none of
    which is visible from the cell itself.
    """
    params_dict = params_dict if params_dict is not None else default_params()
    params_spec.describe(
        params_dict, PARAM_GROUPS, PARAM_DOCS,
        defaults=default_params(), titles=_PARAM_GROUP_TITLES,
        known=KNOWN_PARAM_KEYS, summarize=_PARAM_SUMMARIZE,
        pipeline=params_dict.get('pipeline_name'))
    print("  ('*' = differs from default_params())")


def _recorded_params(paths):
    """
    The params that produced the tree already at ``paths``, or ``{}`` if it is fresh.

    Two sources, because neither is complete on its own: the epoch cache's meta
    carries the _META_PARAM_KEYS for any run that ever built epochs, while an
    analysis summary carries the whole dict but only once one has been written.
    The summary wins where both have a key.
    """
    def _first(directory, pattern, extract):
        for path in sorted((directory or Path()).glob(pattern) if directory else []):
            try:
                return extract(json.loads(path.read_text())) or {}
            except (OSError, ValueError, AttributeError):
                continue
        return {}

    recorded = _first(getattr(paths, 'cache', None), '*_meta.json',
                      lambda blob: blob.get('params'))
    recorded.update(_first(getattr(paths, 'out', None), '*_summary.json',
                           lambda blob: (blob.get('run') or {}).get('params')))
    return recorded


def _check_class_merge(params_dict):
    """
    Raise unless ``class_merge`` is None or ``{new_class: [source, ...]}`` with every
    source in desired_events and none used twice.
    """
    merge = params_dict.get('class_merge')
    if not merge:
        return
    if not isinstance(merge, dict) or not all(
            isinstance(new, str) and isinstance(sources, (list, tuple)) and sources
            and all(isinstance(s, str) for s in sources)
            for new, sources in merge.items()):
        raise ValueError(f"class_merge must be {{new_class: [source, ...]}}, got {merge!r}.")
    sources = [s for group in merge.values() for s in group]
    unknown = [s for s in sources if s not in params_dict['desired_events']]
    if unknown:
        raise ValueError(f"class_merge sources {unknown} are not in desired_events "
                         f"{params_dict['desired_events']}: the cache is built from "
                         f"desired_events, so they would never be loaded.")
    repeated = sorted({s for s in sources if sources.count(s) > 1})
    if repeated:
        raise ValueError(f"class_merge uses {repeated} in more than one group.")


def check_params(params_dict, label=None, paths=None):
    """
    Validate a notebook's params cell and return it, so the call can be chained.

    Raises on the mistakes that are otherwise silent or expensive: a misspelled key
    (which today is simply ignored), and combinations that either fail deep inside
    preprocessing or produce a nonsensical crop.

    Warns - rather than raises - when the params differ from the ones that produced
    the tree already on disk while ``label`` is None. That is the real hazard, since
    ``run_label`` names the tree from ``desired_events`` alone: the group JSONs are
    merged, not replaced (``_merge_group_results``), and ``run_windowed_batch``
    reuses per-subject entries whose only guard is the class list. The comparison is
    against what was actually recorded rather than against ``default_params()``, so a
    cell that deliberately departs from the library default does not nag every run.
    """
    unknown = params_spec.unknown_keys(params_dict, KNOWN_PARAM_KEYS)
    if unknown:
        raise ValueError(f"params keys read by nothing: {', '.join(unknown)}. "
                         f"A misspelled key is silently ignored, so this is an error.")

    if params_dict.get('AddRefChannel') and not params_dict.get('PerformAvgRef'):
        raise ValueError("AddRefChannel=True requires PerformAvgRef=True: without "
                         "average referencing the reconstructed FCz is all zeros.")
    if params_dict.get('PerformAsr'):
        if params_dict.get('asr_cutoff', 20) <= 0:
            raise ValueError(f"asr_cutoff must be > 0, got "
                             f"{params_dict['asr_cutoff']}.")
        method = params_dict.get('asr_method', 'euclid')
        backend = params_dict.get('asr_backend', 'asrpy')
        estimator = params_dict.get('asr_estimator', 'lwf')
        if method not in ASR_METHODS:
            raise ValueError(f"asr_method must be one of {ASR_METHODS}, got "
                             f"{method!r}.")
        if backend not in ASR_BACKENDS:
            raise ValueError(f"asr_backend must be one of {ASR_BACKENDS}, got "
                             f"{backend!r}.")
        if estimator not in ASR_ESTIMATORS:
            raise ValueError(f"asr_estimator must be one of {ASR_ESTIMATORS}, got "
                             f"{estimator!r}.")
        # Caught here rather than three hours into a batch: asrpy accepts 'riemann'
        # and silently runs euclidean, so this pairing is the difference between a
        # riemannian run and a mislabelled euclidean one.
        if backend not in ASR_METHOD_BACKENDS[method]:
            raise ValueError(
                f"asr_method={method!r} needs asr_backend in "
                f"{ASR_METHOD_BACKENDS[method]}, not {backend!r}.")
        if method == 'riemann' and estimator == 'scm':
            raise ValueError(
                "asr_method='riemann' cannot use asr_estimator='scm': the average "
                "reference leaves the block covariances singular, and the riemannian "
                "mean needs a matrix logarithm, which is only defined for strictly "
                "positive definite input. Use 'lwf' (the default).")
        # Same class of invariant as AddRefChannel above: the live loop rebuilds the
        # offline chain step for step, and it has no ASR step. A model trained on
        # ASR-cleaned epochs is therefore seeing something at inference time that it
        # never saw in training.
        print("  !! PerformAsr is on. The live loop (notebooks/Live_Stream.ipynb) does "
              "not run ASR, so a model")
        print("     trained here will not match the data it sees online unless the "
              "fitted ASR is applied there")
        print("     too. Fine for offline analysis; check before deploying a model.")

    center_mode = params_dict.get('CenterMode', 'class')
    if center_mode not in CENTER_MODES:
        raise ValueError(f"CenterMode must be one of {CENTER_MODES}, got "
                         f"{center_mode!r}.")

    if params_dict['HighPass'] <= params_dict['LowPass']:
        raise ValueError(f"HighPass ({params_dict['HighPass']}) must exceed LowPass "
                         f"({params_dict['LowPass']}).")
    if params_dict['epoch_tmin'] >= params_dict['epoch_tmax']:
        raise ValueError(f"epoch_tmin ({params_dict['epoch_tmin']}) must precede "
                         f"epoch_tmax ({params_dict['epoch_tmax']}).")
    win_s, win_e = params_dict['classifier_window_s'], params_dict['classifier_window_e']
    if win_s >= win_e:
        raise ValueError(f"classifier_window_s ({win_s}) must precede "
                         f"classifier_window_e ({win_e}).")
    if win_s < params_dict['epoch_tmin'] or win_e > params_dict['epoch_tmax']:
        raise ValueError(f"classifier window [{win_s}, {win_e}] falls outside the epoch "
                         f"[{params_dict['epoch_tmin']}, {params_dict['epoch_tmax']}].")
    if len(params_dict['desired_events']) < 2:
        raise ValueError(f"need at least 2 desired_events to classify, got "
                         f"{params_dict['desired_events']}.")
    if not params_dict['Electorde_Group']:
        raise ValueError("Electorde_Group is empty: no channels would be picked.")
    _check_class_merge(params_dict)

    defaults = default_params()
    overwritten = [k for k in PARAM_GROUPS['auto']
                   if k in params_dict and k in defaults and defaults[k] != params_dict[k]]
    if overwritten:
        print(f"  !! {overwritten} are set by the pipeline per subject; the values in "
              f"the params cell are discarded.")

    # CenterByClass is ACTIVE (it is a real preprocessing switch and reaches
    # EEG_Preprocessing as written), but this stack builds an epoch variant per
    # recipe and subject_params derives both params from the variant - so a cell
    # that changes them here would be honoured nowhere. Said out loud rather
    # than left as a silent no-op.

    # The trial CAR costs one covariance rank, so an unshrunk CSP pipeline on it
    # produces meaningless filters. classifier_training refuses this outright; said
    # here too because there it surfaces N subjects into a batch, and here it
    # surfaces at the params cell. Imported locally to leave this module's import
    # graph (and src/__init__'s star-import order) alone.
    from .training import UNREGULARIZED_PIPELINES
    if center_mode == 'trial' and params_dict.get('pipeline_name') in UNREGULARIZED_PIPELINES:
        print(f"  !! pipeline_name={params_dict['pipeline_name']!r} builds CSP without "
              f"shrinkage and CenterMode 'trial' makes the covariances rank-deficient "
              f"by one; classifier_training will refuse this run.")

    # BaselineWhiten's implementation (preprocessing.baseline_whiten_epochs) was
    # removed. The params keys stay so cache metas written while it existed remain
    # comparable, but honouring the flag is impossible - so say so rather than
    # letting a cell set it and quietly get unwhitened epochs.
    if params_dict.get('BaselineWhiten'):
        raise ValueError(
            "BaselineWhiten=True, but per-trial baseline whitening is no longer "
            "implemented - preprocessing.baseline_whiten_epochs was removed. Setting "
            "it would silently produce unwhitened epochs. Leave it False.")

    # +drct and +rct answer the same question - where a recording's covariances sit -
    # and stacking them whitens twice, the second time by the test batch, which would
    # also bring back the transduction +drct exists to avoid.
    if params_dict.get('align_by_recording') and (
            'rct' in str(params_dict.get('pipeline_name', '')).split('+')
            or params_dict.get('recenter')):
        raise ValueError(
            f"align_by_recording (+drct) cannot be combined with test-batch recentering "
            f"(pipeline_name={params_dict.get('pipeline_name')!r}, "
            f"recenter={params_dict.get('recenter')!r}): pick one.")

    source = params_dict.get('bad_electrode_source', 'default')
    if source not in ('default', 'manual'):
        raise ValueError(f"bad_electrode_source must be 'default' or 'manual', got {source!r}.")
    if source == 'manual' and params_dict.get('ApplyICA'):
        raise ValueError("bad_electrode_source='manual' cannot combine with ApplyICA: the ICA "
                         "was fitted with its own bad set, which ApplyICA then imposes.")

    # ApplyICA follows the TFR pipeline's spatial order - reference over the good channels,
    # ICA, interpolate the ICA's bad set, reference again - so it needs both of those on.
    if params_dict.get('ApplyICA'):
        if not (params_dict.get('InterpolateBads') and params_dict.get('PerformAvgRef')):
            raise ValueError("ApplyICA needs InterpolateBads=True and PerformAvgRef=True: the "
                             "ICA was fitted on average-referenced data with its bad channels "
                             "removed, and they are interpolated back afterwards.")
        threshold = params_dict.get('ica_threshold', 0.80)
        if not 0.5 <= float(threshold) <= 1.0:
            raise ValueError(f"ica_threshold must be in [0.5, 1], got {threshold!r}.")

    if (params_dict.get('CenterByClass', True), center_mode) != (True, 'class'):
        print(f"  !! CenterByClass={params_dict.get('CenterByClass', True)!r} / "
              f"CenterMode={center_mode!r} are overridden per epoch variant here: "
              f"each of {EPOCH_VARIANTS} is built with its own recipe "
              f"({_VARIANT_CENTERING}) regardless, and the modes pair them.\n"
              f"     They take effect only for single-variant callers "
              f"(EEG_Preprocessing directly, e.g. the Main_* notebooks).")

    if label is None and paths is not None:
        recorded = _recorded_params(paths)
        # desired_events already names the tree, and the cache records the per-subject
        # RESOLVED class list, so a subject missing a class would always look changed.
        # CenterByClass is excluded for the same reason: the cache meta records the
        # PER-VARIANT value, so an 'uncentered' meta would always look changed.
        # CenterMode rides along with it: a meta written before the key existed has
        # no value for it, and _META_PARAM_DEFAULTS already says what that means.
        comparable = [k for k in PARAM_GROUPS['active'] + PARAM_GROUPS['pipeline']
                      if k not in ('desired_events', 'CenterByClass', 'CenterMode')]
        changed = params_spec.changed_against(params_dict, recorded, comparable)
        if changed:
            print(f"  !! {paths.label!r} was built with different params: {changed}.\n"
                  f"     Results merge by subject rather than replace, so this run would "
                  f"mix the two.\n"
                  f"     Set LABEL to a new name, or FORCE=True (and SKIP_DONE=False) to "
                  f"rebuild the tree.")
    return params_dict



#%%
# ============================================================
# Event discovery - what classes does this subject actually have?
# ============================================================

def probe_subject_events(subject, paths=None):
    """
    Marker labels present in each of a subject's recordings.

    Reads only the Markers stream, so this costs milliseconds instead of loading
    every EEG sample. Applies the same alias map as ``standardize_event_labels``
    (ClosePalm -> MiddleHand), so legacy recordings report their canonical labels.
    """
    paths = paths or project_paths()
    found = {}
    for xdf_file in subject_files(subject, paths):
        streams, _ = load_xdf(str(xdf_file), select_streams=[{'type': 'Markers'}])
        labels = set()
        for stream in streams:
            for sample in stream['time_series']:
                label = sample[0] if isinstance(sample, (list, tuple, np.ndarray)) else sample
                labels.add(EVENT_LABEL_ALIASES.get(str(label), str(label)))
        found[xdf_file.name] = labels
    return found


def resolve_subject_events(subject, params_dict, paths=None):
    """
    The desired events this subject actually has, in DESIRED_EVENTS order.

    Intersected across all of the subject's recordings, because ``EEG_Preprocessing``
    iterates ``desired_events`` and indexes ``epochs[event]`` per file - a class
    missing from one file raises there. Narrowing up front turns a mid-run KeyError
    into an explicit, recorded class list.
    """
    per_file = probe_subject_events(subject, paths)
    common = set.intersection(*per_file.values()) if per_file else set()
    resolved = [ev for ev in params_dict['desired_events'] if ev in common]
    if len(resolved) < 2:
        raise RuntimeError(
            f"[{subject}] only {len(resolved)} of the desired classes "
            f"{params_dict['desired_events']} are present in every recording "
            f"(found per file: { {k: sorted(v) for k, v in per_file.items()} }). "
            f"Need at least 2 to classify.")
    if len(resolved) < len(params_dict['desired_events']):
        missing = [ev for ev in params_dict['desired_events'] if ev not in resolved]
        print(f"  !! [{subject}] missing {missing} in at least one recording; "
              f"benchmarking on {resolved}")
    return resolved



#%%
# ============================================================
# Epoch cache (shared between the analyses)
# ============================================================

def _cache_paths(subject, variant, paths=None):
    """Cache file paths for one (subject, variant)."""
    paths = paths or project_paths()
    # The -epo suffix follows MNE's convention so save/read don't warn.
    return SimpleNamespace(
        epochs=paths.cache / f'{subject}_{variant}-epo.fif',
        meta=paths.cache / f'{subject}_{variant}_meta.json',
    )


def _serializable_params(params_dict):
    """
    The cache-invalidating params, JSON-safe (bad_electrodes is a set).

    Deliberately narrow: this is the epoch cache's KEY, compared field by field in
    ``_check_meta``. Widening it would mark every cached .fif in the repo stale.
    Use ``_all_serializable_params`` for provenance, which has no such constraint.
    """
    out = {}
    for key in _META_PARAM_KEYS:
        value = params_dict.get(key)
        if isinstance(value, (set, frozenset)):
            value = sorted(value)
        elif isinstance(value, tuple):
            # JSON has no tuple: a cached meta reads back as a list, so leaving a
            # tuple here would make `cached != current` true forever and rebuild
            # the whole tree on every run. Normalise both sides to list.
            value = list(value)
        out[key] = value
    return out


def _all_serializable_params(params_dict):
    """
    The WHOLE params dict, JSON-safe - what provenance records.

    The notebooks now set every key in a parameters cell, so a summary that recorded
    only the cache key would omit the pipeline, the classifier window and the
    prediction window: exactly the settings a reader would want to check a number
    against. Sorted by key so two summaries diff cleanly.
    """
    return {key: sorted(value) if isinstance(value, (set, frozenset)) else value
            for key, value in sorted(params_dict.items())}


def _build_meta(subject, variant, files, epochs, params_dict):
    """Provenance for a cached epochs file."""
    return {
        'subject': subject,
        'variant': variant,
        'files': [{'name': f.name, 'size': f.stat().st_size} for f in files],
        'n_epochs': len(epochs),
        'class_counts': _class_counts(epochs),
        'ch_names': list(epochs.ch_names),
        'params': _serializable_params(params_dict),
        'built': date.today().isoformat(),
    }


def _check_meta(subject, meta, files, params_dict):
    """
    True when the cache is stale. Prints what changed.

    Unlike tfr_batch, which only warns because a human's recorded ICA decision is
    pinned to its cache, nothing here is pinned to the cached epochs - so the caller
    rebuilds silently, keeping a re-run correct after any params edit without anyone
    having to remember force=True.
    """
    reasons = []
    current_files = [{'name': f.name, 'size': f.stat().st_size} for f in files]
    if meta.get('files') != current_files:
        reasons.append('recordings changed')
    cached, current = meta.get('params', {}), _serializable_params(params_dict)
    # The ICA keys are read with .get() downstream, so a params dict that predates them
    # behaves exactly as their defaults: read its silence (None, from
    # _serializable_params) that way too, on either side, rather than declaring every
    # cache stale for a caller that never heard of ICA.
    def value(side, key):
        v = side.get(key, _META_PARAM_DEFAULTS.get(key))
        return _META_PARAM_DEFAULTS[key] if v is None and key in _MISSING_MEANS_DEFAULT else v

    changed = [k for k in _META_PARAM_KEYS if value(cached, k) != value(current, k)]
    if changed:
        reasons.append(f"params changed: {changed}")
    if reasons:
        print(f"  [{subject}] cache is stale ({'; '.join(reasons)}) - rebuilding")
    return bool(reasons)


def load_or_build_epochs(subject, variant, params_dict, paths=None, force=False):
    """
    Cached preprocessed epochs for one (subject, variant), building them if needed.

    Narrows ``params_dict['desired_events']`` in place to the classes this subject
    actually has before any EEG is loaded. Returns ``(epochs, meta)``.
    """
    paths = paths or project_paths()
    cache = _cache_paths(subject, variant, paths)
    files = subject_files(subject, paths)

    if not force and cache.epochs.exists() and cache.meta.exists():
        meta = json.loads(cache.meta.read_text())
        # the cached run's class list is what the cached epochs contain
        cached_events = meta.get('params', {}).get('desired_events')
        probe = dict(params_dict, desired_events=cached_events or params_dict['desired_events'])
        if not _check_meta(subject, meta, files, probe):
            params_dict['desired_events'] = list(cached_events)
            epochs = mne.read_epochs(cache.epochs, preload=True, verbose='error')
            # Caches written before recording provenance existed have no
            # 'recording' column; leave-one-recording-out cannot work without it
            # and it is not recoverable after concatenation, so rebuild.
            if epochs.metadata is None or 'recording' not in epochs.metadata:
                print(f"  [{subject}/{variant}] cache predates recording provenance "
                      f"- rebuilding")
            else:
                print(f"  [{subject}/{variant}] cache hit: {len(epochs)} epochs, "
                      f"{len(epochs.ch_names)} channels, classes {list(epochs.event_id)}")
                return epochs, meta

    params_dict['desired_events'] = resolve_subject_events(subject, params_dict, paths)
    epochs = build_subject_epochs(subject, params_dict, paths)
    meta = _build_meta(subject, variant, files, epochs, params_dict)
    epochs.save(cache.epochs, overwrite=True, verbose='error')
    cache.meta.write_text(json.dumps(meta, indent=1))
    print(f"  [{subject}/{variant}] cached {cache.epochs.relative_to(paths.root)}")
    return epochs, meta



#%%
# ============================================================
# Figure helpers
# ============================================================

def _savefig(fig, path, paths=None, attempts=4, pause_s=1.5):
    """
    Save one figure and report its root-relative path.

    RETRIED, because this is Windows. A freshly created PNG is occasionally held for a moment by
    something outside this process - an indexer, a virus scanner, an open image viewer - and
    ``savefig`` then fails with ``OSError: [Errno 22] Invalid argument``. tfr_batch._savefig has
    carried this retry since it cost a 19-subject batch its last subject; this copy did not, and
    the same error then killed a finished 21-subject decoding run at its very last figure, after
    every fold had been computed. The write is idempotent, so retrying costs nothing.
    """
    for attempt in range(1, attempts + 1):
        try:
            fig.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight', facecolor=fig.get_facecolor())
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


@contextmanager
def _batch_backend(backend='Agg'):
    """
    Render headlessly for the duration, then restore the previous backend.

    Also what makes _capture_figures work: under a non-interactive backend
    plt.show() is a no-op, so the figures the evaluation plotters create survive
    the call and can still be saved.
    """
    previous = matplotlib.get_backend()
    plt.close('all')
    if backend is not None and previous.lower() != backend.lower():
        matplotlib.use(backend, force=True)
    try:
        yield
    finally:
        plt.close('all')
        if backend is not None and previous.lower() != backend.lower():
            matplotlib.use(previous, force=True)


def _capture_figures(plot_fn, out_path, paths=None, **kwargs):
    """
    Call a plotter that shows-and-discards, and save whatever figures it created.

    Every plotter in src/evaluation.py calls plt.show() internally and none returns
    a figure handle or takes a save path. Under a non-interactive backend plt.show()
    does nothing, so the new figures are still in plt.get_fignums() afterwards and
    can be saved here - which is why this module never needs to modify evaluation.py.
    """
    if matplotlib.get_backend().lower() not in ('agg', 'pdf', 'ps', 'svg', 'template'):
        raise RuntimeError(
            f"_capture_figures needs a non-interactive backend (got "
            f"{matplotlib.get_backend()}); wrap the call in _batch_backend().")
    out_path = Path(out_path)
    before = set(plt.get_fignums())
    value = plot_fn(**kwargs)
    new = [n for n in plt.get_fignums() if n not in before]
    for i, num in enumerate(new):
        fig = plt.figure(num)
        path = out_path if len(new) == 1 else out_path.with_name(
            f'{out_path.stem}_{i + 1}{out_path.suffix}')
        _savefig(fig, path, paths)
        plt.close(fig)
    if not new:
        print(f"  !! {plot_fn.__name__} produced no figure for {out_path.name}")
    return value



#%%
# ============================================================
# Trials: counts, balancing, folds, alignment
# ============================================================

def _class_counts(epochs):
    """Trial count per class actually present."""
    return {label: int(len(epochs[label])) for label in epochs.event_id}


def _class_indices(epochs):
    """Positional epoch indices per class.

    Derived from ``events[:, 2]`` rather than ``epochs[label].selection``, which
    indexes the pre-drop data and only coincides with position while nothing has
    been dropped.
    """
    codes = epochs.events[:, 2]
    return {label: np.where(codes == code)[0] for label, code in epochs.event_id.items()}


def _balance_indices(epochs, trigger_class=BALANCE_TRIGGER_CLASS):
    """
    Which epochs to keep so the classes are balanced. Returns ``(keep, balanced)``.

    Balancing applies **only when ``trigger_class`` is one of the classes**, and it
    subsamples that class down to the smallest other one. That is the paradigm the
    original ``class_to_subsample='Rest'`` was written for: 'Rest' is the
    over-represented class there. Configs without it - such as the 4-class MI set -
    run unbalanced by design.

    ``keep`` is None when nothing is dropped. Returning indices rather than epochs
    is what lets the caller apply the *same* selection to both centering variants;
    balancing them independently would break the trial alignment the cross-mode
    evaluations depend on.
    """
    if not trigger_class:
        return None, False
    counts = _class_counts(epochs)
    if trigger_class not in counts:
        # The 4-class MI config (MiddleHand/LeftHand/RightHand/FixatedRest) lands
        # here: no 'Rest' class, so nothing is balanced and every trial is kept.
        # Raw accuracy then sits against a per-subject majority baseline rather
        # than 1/n_classes, which is why macro F1 is reported beside it.
        return None, False

    if len(counts) < 2:
        print(f"  !! only {len(counts)} class present; not balancing")
        return None, False

    others = min(v for k, v in counts.items() if k != trigger_class)
    if counts[trigger_class] <= others:
        print(f"  !! '{trigger_class}' has {counts[trigger_class]} trials, not more than the "
              f"smallest other class ({others}); nothing to subsample, running unbalanced")
        return None, False

    # Subsample the over-represented trigger class down to the smallest other class.
    per_class = _class_indices(epochs)
    keep = np.sort(np.concatenate(
        [np.random.choice(idx, size=others, replace=False) if label == trigger_class else idx
         for label, idx in per_class.items()]))
    return keep, True


def _make_cv_split(epochs_cropped, events):
    """
    A fresh CV generator. Never store one: it is consumed on first use.

    RepeatedStratifiedKFold rather than StratifiedShuffleSplit so every trial is
    tested exactly CV_N_REPEATS times and none is skipped.
    """
    cv = RepeatedStratifiedKFold(n_splits=CV_N_SPLITS, n_repeats=CV_N_REPEATS,
                                 random_state=CV_RANDOM_STATE)
    return cv.split(epochs_cropped.get_data(), events[:, 2])


def _assert_variants_aligned(subject, epochs_by_variant):
    """
    Every loaded centering variant must be the same trials in the same order.

    Everything the cross modes claim rests on this: a c2u score is only meaningful
    if row i of the centered copy and row i of the uncentered copy are the same
    trial. run_windowed_classification_aug_cv checks counts and labels, but not
    onsets - two different orderings with the same label sequence would slip past
    it, so check onsets here.
    """
    reference = None
    for variant, epochs in epochs_by_variant.items():
        signature = (len(epochs), tuple(epochs.events[:, 0]), tuple(epochs.events[:, 2]),
                     tuple(epochs.ch_names))
        if reference is None:
            reference, ref_variant = signature, variant
            continue
        if signature != reference:
            raise RuntimeError(
                f"[{subject}] epoch variants '{ref_variant}' and '{variant}' are not "
                f"trial-aligned (counts/onsets/labels/channels differ); the cross-mode "
                f"evaluations would compare different trials.")


def as_selection(value, allowed, name, module, default=None):
    """
    Normalise a "which cells to run" selector to a validated list of names.

    ``None`` means every key of ``allowed``. A bare STRING is wrapped rather than
    iterated, which is the whole point of this function: ``list('c2u')`` is
    ``['c', '2', 'u']``, and a runner that normalises with a plain ``list()`` then
    fails many minutes into the batch with a bare ``KeyError: 'c'`` - one per subject,
    naming a mode nobody wrote. Every subject failing that way still leaves whatever
    is already on disk in place, so the summary that follows looks merely incomplete
    rather than empty.

    Unknown names are rejected HERE, at the boundary, where the message can name both
    the offending value and the valid ones - before any preprocessing has run.

    Parameters
    ----------
    value : None, str, or iterable of str
        Anything falsy (including an empty list) means ``default``, which is what the
        ``list(value or ALLOWED)`` this replaced did.
    allowed : mapping or iterable of str
        Every name that IS valid; a dict of them (SPLITS, MODES, DEFINITIONS) is the
        usual case.
    name, module : str
        Only for the error message, e.g. 'modes' and 'session_batch'.
    default : mapping, iterable of str, or None
        What a falsy ``value`` selects, when that is NOT everything allowed -
        full_epoch_batch runs MODES ('c2c' alone) by default but accepts any of
        DIAGNOSTIC_MODES. None -> all of ``allowed``.
    """
    if not value:
        return list(allowed if default is None else default)
    selected = [value] if isinstance(value, str) else list(value)
    unknown = [v for v in selected if v not in allowed]
    if unknown:
        raise ValueError(
            f"{module}: {name}={value!r} names unknown {name}: {unknown}. Known {name} "
            f"are {sorted(allowed)}. (A bare string is read as ONE name, not as its "
            f"characters - pass {name}='<name>' or {name}=['<name>', ...].)")
    return selected


def assert_caveat_modes(caveats, known_modes, module):
    """
    Every ``<x>2<y>`` token in a module's CAVEATS must be one of its own modes.

    The caveats are copied verbatim into the summary JSON, so they travel with the
    numbers - which makes a caveat naming a mode that does not exist a wrong claim
    on file rather than a typo in a comment. This module stays mode-agnostic: the
    caller passes its own mode names in.

    Called at import time by each analysis module, so the check costs one regex pass
    over a handful of strings and fails the moment a module is imported.
    """
    named = {token for text in caveats for token in re.findall(r'\b[a-z]2[a-z]\b', text)}
    unknown = sorted(named - set(known_modes))
    if unknown:
        raise AssertionError(
            f"{module}.CAVEATS names mode(s) {unknown} that are not defined in that "
            f"module; known modes are {sorted(known_modes)}. The caveats are written "
            f"into the summary JSON, so this would ship a claim about a mode nobody "
            f"can run.")


#%%
# ============================================================
# Metrics derived from pooled confusion matrices
# ============================================================

def _pooled_confusion(entry, t_start, t_end):
    """
    Confusion matrix summed over every fold and every window in [t_start, t_end].

    Rows are true classes, columns predicted - the orientation sklearn produces and
    the one _f1_macro_from_cms / _balanced_accuracy_from_cms assume.
    """
    cms = entry.get('folds_confusion_matrices_per_window')
    w_times = entry.get('w_times')
    if not cms or w_times is None:
        return None
    w_times = np.asarray(w_times, dtype=float)
    idx = np.where((w_times >= t_start) & (w_times <= t_end))[0]
    if len(idx) == 0:
        return None
    total = None
    for fold in cms:
        for wi in idx:
            cm = np.asarray(fold[wi][0], dtype=float)
            total = cm if total is None else total + cm
    return total


def _balanced_accuracy_from_cms(entry, t_start, t_end):
    """
    Mean per-class recall. Survives class imbalance in a way raw accuracy does not.
    """
    total = _pooled_confusion(entry, t_start, t_end)
    if total is None:
        return float('nan')
    with np.errstate(invalid='ignore', divide='ignore'):
        recalls = np.diag(total) / total.sum(axis=1)
    return float(np.nanmean(recalls))


def _f1_macro_from_cms(entry, t_start, t_end):
    """
    Macro F1 - the unweighted mean of the per-class F1 scores.

    Computed from the pooled confusion matrix rather than from predictions, which
    is why it needs no extra plumbing: the matrices are already collected per fold
    per window. Equivalent to sklearn's f1_score(average='macro') on the pooled
    counts. Reported beside raw accuracy because the 4-class config runs unbalanced,
    so accuracy sits against a per-subject majority baseline rather than 1/n_classes.
    """
    total = _pooled_confusion(entry, t_start, t_end)
    if total is None:
        return float('nan')
    with np.errstate(invalid='ignore', divide='ignore'):
        precision = np.diag(total) / total.sum(axis=0)
        recall = np.diag(total) / total.sum(axis=1)
        f1 = 2 * precision * recall / (precision + recall)
    return float(np.nanmean(np.where(np.isnan(f1), 0.0, f1)))


#%%
# ============================================================
# Bookkeeping
# ============================================================

def _run_provenance(params_dict, subjects, paths, **extra):
    """
    Timestamp, git commit, versions and config - so a summary can be traced back.

    Only records what every analysis shares. Anything analysis-specific (the mode
    table, the evaluation window) is passed in as ``extra`` by the caller, so this
    function never needs to know which analyses exist.
    """
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=paths.root,
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        commit = None
    import sklearn
    params_dict = params_dict or default_params()
    return {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'git_commit': commit or 'unknown',
        'versions': {'mne': mne.__version__, 'sklearn': sklearn.__version__,
                     'numpy': np.__version__},
        'params': _all_serializable_params(params_dict),
        'cv': {'scheme': 'RepeatedStratifiedKFold', 'n_splits': CV_N_SPLITS,
               'n_repeats': CV_N_REPEATS, 'random_state': CV_RANDOM_STATE},
        'seed': RANDOM_SEED,
        'balance_trigger_class': BALANCE_TRIGGER_CLASS,
        # From the run's own params, not the module default: a notebook is free to
        # pick a different electrode set, and reporting the default there would
        # contradict the n_channels column beside it.
        'electrodes_requested': list(params_dict['Electorde_Group']),
        'n_channels_expected': len(params_dict['Electorde_Group']),
        'subjects': list(subjects),
        **extra,
    }


def _meta_from_cache(subject, entry, paths):
    """
    Rebuild the summary metadata for a subject whose result was REUSED.

    A reused subject never runs the worker, so nothing populates subject_meta and
    its summary row would come out empty. The cached epochs' _meta.json carries
    everything the row needs; the class list comes from the stored entry.
    """
    classes = list(entry.get('desired_events') or [])
    meta = {'classes': classes, 'n_classes': len(classes) or None}
    for variant in EPOCH_VARIANTS:
        cache = _cache_paths(subject, variant, paths)
        if not cache.meta.exists():
            continue
        cached = json.loads(cache.meta.read_text())
        counts = cached.get('class_counts') or {}
        meta.update({'n_files': len(cached.get('files') or []),
                     'n_epochs': cached.get('n_epochs'),
                     'n_channels': len(cached.get('ch_names') or []) or None,
                     'counts_after': counts,
                     'majority_baseline': (max(counts.values()) / sum(counts.values())
                                           if counts else None)})
        break
    return meta



def _merge_group_results(entries, path, loader):
    """
    Union this run's entries with whatever is already on disk, by subject.

    Without this, running a subset (``run_..._batch(['S01'])``) would rewrite the
    group file with only S10 and silently drop the other subjects - which is exactly
    what the batch's own "Rerun the failures with ..." message invites you to do.
    Entries from this run win for the subjects it covers.

    ``loader`` is the matching reader (``load_group_results`` for the windowed
    analysis, ``load_group_results_full_epoch`` for the other).
    """
    merged = {}
    if path.exists():
        try:
            for existing in loader(path):
                merged[existing.get('subject_name')] = existing
        except Exception as err:
            print(f"  !! could not read {path.name} ({type(err).__name__}); "
                  f"writing only this run's subjects")
    for entry in entries:
        merged[entry.get('subject_name')] = entry
    return [merged[k] for k in sorted(merged)]
