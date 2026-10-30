#%%
"""
Windowed decoding analysis: accuracy as a function of time, all subjects.

The counterpart of ``full_epoch_batch``. Where that one asks "given the whole
trial, how well can it be classified" - one number per subject, what a manuscript
reports - this asks **when** the information is there, by sliding a short window
across the epoch and cross-validating at every position.

    Stage 1  run_windowed_batch()    unattended, every subject x every mode
             -> Analysis/<label>/Cache/<subj>_<variant>-epo.fif (+ _meta.json)
             -> Analysis/<label>/Windowed/Metrics/Individuals/<mode>/*.json
             -> Analysis/<label>/Windowed/Figures/<subj>/<mode>/*.png
    Stage 2  summarize_windowed()    group stats, group figures, the summary table
             -> Analysis/<label>/Windowed/Metrics/Group/group_windowed_<mode>.json
             -> Analysis/<label>/Windowed/Figures/Group/<mode>/*.png
             -> Analysis/<label>/Windowed/windowed_summary.csv  and  .json

``<label>`` identifies the run's CLASS SET (e.g. 'MH_LH_RH_FR', 'LH_RH'), so
changing ``desired_events`` cannot overwrite a previous run, reuse its cached
epochs, or have skip_done hand back its results. The epoch cache is shared with
``full_epoch_batch`` - same epochs, no duplication. Everything common to the two
analyses lives in ``analysis_common``.

WHAT THIS MEASURES
------------------
Class-mean centering is LABEL-DEPENDENT: a trial's class must be known to centre
it, so it cannot be applied to an unlabelled trial and the live loop does not apply
it. So every subject is evaluated over a train/test centering matrix:

                    test centered      test uncentered
    train centered      c2c                 c2u     <- the deployment question
    train uncentered    u2c                 u2u

All four use the SAME loaded epochs, the SAME balancing selection and the SAME CV
folds, so the delta_* columns are exactly paired per subject and differ only in
which copy the training and test rows were drawn from.

    delta_cost_of_centering_at_inference = c2c - c2u
    delta_centered_vs_never_centered     = c2u - u2u

Caveats travel with every result via windowed_summary.json['caveats'] so they
cannot be separated from the numbers; see CAVEATS below.

NOTE: under IPython, importing this module (through ``src.preprocessing``) switches
matplotlib to the Qt backend for interactive figures; a plain interpreter is fine too.
Driven from ``notebooks/Windowed_Analysis.ipynb``.
"""

import copy
import io
from types import SimpleNamespace
import json
import random
import time
from contextlib import redirect_stdout

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import windowed_stats as WS
from .analysis_common import (BALANCE_TRIGGER_CLASS, CV_N_REPEATS, CV_N_SPLITS,
                              DESIRED_EVENTS, EPOCH_VARIANTS, RANDOM_SEED,
                              _assert_variants_aligned, _balance_indices,
                              _balanced_accuracy_from_cms, _batch_backend,
                              _cache_paths, _capture_figures, _check_meta, _class_counts,
                              _f1_macro_from_cms, _get_classes_initials, _make_cv_split,
                              as_selection, assert_caveat_modes,
                              _merge_group_results, _meta_from_cache, _run_provenance,
                              _variant_dir, default_params, list_subjects,
                              load_or_build_epochs, subject_figure_dir,
                              subject_files, subject_params, variants_for_recipes)
# re-exported so `from src.windowed_batch import *` gives the notebook these too
# re-exported so `from src.windowed_batch import *` reaches the parameters cell
from .analysis_common import (ELECTRODE_GROUP_NAMES, ELECTRODE_GROUPS,  # noqa: F401
                              PARAM_GROUPS, check_params, describe_params, run_label)
from .analysis_common import project_paths as _common_paths
from .evaluation import (plot_accuracy_over_time, plot_accuracy_over_time_group,
                         plot_average_confusion_fixed_cv,
                         plot_average_confusion_fixed_cv_group)
from .group_analysis import (add_subject_to_group, descriptive_stats_group,
                             load_group_results, save_group_results)
from .preprocessing import Split_training_validation, crop_the_data
from .training import run_windowed_classification_aug_cv


# The default analysis tree: 2 s decision windows. A run with a different window scheme
# (e.g. 1 s windows) gets its own sibling tree - 'Windowed_1s', 'Windowed_1s_train1s' - so
# its entries never meet the 2 s ones (skip_done would hand them back as if they matched).
ANALYSIS = 'Windowed'


def project_paths(root=None, label=None, params_dict=None, analysis=ANALYSIS):
    """This analysis's directories: ``Analysis/<label>/<analysis>/`` plus the shared cache."""
    return _common_paths(root, label, params_dict, analysis=analysis)


# The classifier pipelines the real-time analysis compares, each in its own subtree
# (Windowed/<pipeline>/): skip_done matches a saved entry on the class list alone, so
# two pipelines sharing a tree would silently hand back each other's results.
#   ts+FGDA       strictly train-only
#   ts+FGDA+rct   TRANSDUCTIVE: every window of the test fold is recentred by the
#                 Riemannian mean of the test fold's trials at that same window
#   ts+FGDA+drct  leak-free recentering: each recording whitened by the mean of its
#                 TRAINING crops in this fold (training.run_windowed_classification_aug_cv)
PIPELINES = {
    'ts+FGDA': {'pipeline_name': 'ts+FGDA'},
    'ts+FGDA+rct': {'pipeline_name': 'ts+FGDA+rct'},
    'ts+FGDA+drct': {'pipeline_name': 'ts+FGDA', 'align_by_recording': True},
}
PIPELINES['csp+lda+drct'] = {'pipeline_name': 'csp+lda', 'align_by_recording': True}
# A HELD-OUT BLOCK ONLY (loro_windowed): +drct, but the held-out block's reference is the
# mean of its first `align_warmup` cued trials (unlabelled, never scored) instead of the
# pooled training mean. A within-session fold has no held-out block, so
# run_subject_windowed refuses it rather than silently running plain +drct.
PIPELINES['ts+FGDA+drct@K20'] = {'pipeline_name': 'ts+FGDA', 'align_by_recording': True,
                                 'align_warmup': 20}
REFERENCE_PIPELINE = 'ts+FGDA'

# CSP components per task size, fixed because the windowed path has no nested search: the
# benchmark's inner CV picked 4 most often for every binary task and 8 for the 4-class one
# (17 of 21 subjects), so the multi-class tasks here take 8.
CSP_COMPONENTS = {2: 4, 'multi': 8}

# Tasks a 5-class (MH, FR, LH, RH, Rest) cache can be restricted to. 'merge' collapses
# source classes into one; 'balance' names the class subsampled down to the smallest other
# one - the Idle rule chosen on 2026-09-17 (Idle = FixatedRest + Rest, drawn down to the
# imagery class's count). Without a task, the cache's own class set is used, as before.
_IDLE = {'merge': {'Idle': ('FixatedRest', 'Rest')}, 'balance': 'Idle'}
WINDOWED_TASKS = {
    'RH_LH': {'classes': ('RightHand', 'LeftHand')},
    'MH_RH': {'classes': ('MiddleHand', 'RightHand')},
    'MH_LH': {'classes': ('MiddleHand', 'LeftHand')},
    'MH_FR': {'classes': ('MiddleHand', 'FixatedRest')},
    'LH_FR': {'classes': ('LeftHand', 'FixatedRest')},
    'RH_FR': {'classes': ('RightHand', 'FixatedRest')},
    'MH_Idle': {'classes': ('MiddleHand', 'Idle'), **_IDLE},
    'RH_Idle': {'classes': ('RightHand', 'Idle'), **_IDLE},
    'LH_Idle': {'classes': ('LeftHand', 'Idle'), **_IDLE},
    'RH_LH_MH': {'classes': ('RightHand', 'LeftHand', 'MiddleHand')},
    # The live decoder (Live_Stream): trained 3-class with Rest drawn down to the FR count
    # (the BALANCE_TRIGGER_CLASS rule, applied because no task 'balance' is set), and its
    # FR and Rest predictions read as Idle. 'collapse' maps labels AFTER prediction, in
    # load_predictions; training, folds and the stored npz stay 3-class.
    'MH_FR_Rest': {'classes': ('MiddleHand', 'FixatedRest', 'Rest'),
                   'collapse': {'Idle': ('FixatedRest', 'Rest')}},
    # The full class sets, run off the 5-class cache so every task of a subject shares its
    # epochs: four-class (no Rest), and five-class with Rest drawn down to the smallest
    # other class (FixatedRest) by the BALANCE_TRIGGER_CLASS rule - no task 'balance'.
    'MH_FR_LH_RH': {'classes': ('MiddleHand', 'FixatedRest', 'LeftHand', 'RightHand')},
    'MH_FR_LH_RH_Rest': {'classes': ('MiddleHand', 'FixatedRest', 'LeftHand', 'RightHand',
                                     'Rest')},
}


def is_idle_task(task):
    """Idle tasks mix epochs aligned to Rest onsets, which sit 5.0 s after the previous cue:
    their windows ending before 2 s (or after 5 s) overlap neighbouring epochs."""
    spec = WINDOWED_TASKS[task] if task else {}
    return bool(task) and ('Idle' in spec['classes'] or 'Idle' in spec.get('collapse', {}))


def pipeline_params(params_dict, pipeline, task=None):
    """A copy of ``params_dict`` set up for one entry of PIPELINES (and, for CSP, the task)."""
    params = copy.deepcopy(params_dict)
    params.pop('align_by_recording', None)
    params.pop('align_warmup', None)
    params.update(PIPELINES[pipeline])
    if params['pipeline_name'].startswith('csp'):
        n = len(WINDOWED_TASKS[task]['classes']) if task else len(params['desired_events'])
        params['n_components'] = CSP_COMPONENTS[2] if n == 2 else CSP_COMPONENTS['multi']
    return params


def pipeline_paths(label, pipeline, root=None, task=None, analysis=ANALYSIS):
    """``Analysis/<label>/<analysis>/[<task>/]<pipeline>/``, sharing ``Analysis/<label>/Cache/``."""
    if pipeline not in PIPELINES:
        raise ValueError(f"pipeline must be one of {list(PIPELINES)}, got {pipeline!r}")
    if task is not None and task not in WINDOWED_TASKS:
        raise ValueError(f"task must be one of {list(WINDOWED_TASKS)}, got {task!r}")
    sub = f'{analysis}/{task}/{pipeline}' if task else f'{analysis}/{pipeline}'
    return _common_paths(root, label, None, analysis=sub)


def _task_epochs(epochs, spec):
    """``epochs`` restricted to a task's classes, with its merge applied (a new object)."""
    from .full_epoch_batch import _merge_classes
    merge = {k: list(v) for k, v in (spec.get('merge') or {}).items()}
    sources = [s for c in spec['classes'] for s in merge.get(c, [c])]
    missing = [c for c in spec['classes']
               if not any(s in epochs.event_id for s in merge.get(c, [c]))]
    if missing:
        raise ValueError(f"task classes {missing} have no epochs in this cache "
                         f"(event_id {list(epochs.event_id)})")
    out = epochs[[s for s in sources if s in epochs.event_id]]
    if merge:
        _merge_classes(out, merge)
    return out


REST_CLASS = 'Rest'


def _window_bounds(epochs, win_len):
    """
    ``(lo, hi)`` per epoch: the window END times (s from the epoch's own event) whose
    windows hold that epoch only. A Rest epoch starts 5.0 s after the previous cue, so its
    windows ending before ``win_len`` hold that trial's imagery, and those ending after the
    next event of its recording hold the next trial; lo = win_len, hi = time to that event
    (+inf for a recording's last). Every other epoch is left whole: its pre-cue windows
    hold the preceding rest interval, the same for every class.
    """
    n = len(epochs.events)
    lo, hi = np.full(n, -np.inf), np.full(n, np.inf)
    rest = epochs.event_id.get(REST_CLASS)
    if rest is None:
        return lo, hi
    lo[epochs.events[:, 2] == rest] = win_len
    samples = epochs.events[:, 0]
    recording = (epochs.metadata['recording'].to_numpy()
                 if epochs.metadata is not None and 'recording' in epochs.metadata
                 else np.zeros(n))
    for r in pd.unique(recording):
        idx = np.flatnonzero(recording == r)
        idx = idx[np.argsort(samples[idx], kind='stable')]
        for a, b in zip(idx[:-1], idx[1:]):
            if epochs.events[a, 2] == rest:
                hi[a] = (samples[b] - samples[a]) / epochs.info['sfreq']
    return lo, hi


def _task_balance_indices(epochs, spec, seed):
    """
    Which epochs to keep so the task's ``balance`` class matches its smallest other class.

    ONE seeded permutation of that class's epochs, taken in epoch order, and the first n
    kept: the Idle pool (every FixatedRest and Rest epoch) is the same object for MH_Idle,
    LH_Idle and RH_Idle, so the three tasks keep the same Idle trials - nested subsets
    when their imagery counts differ by a trial - and their comparison stays paired.
    """
    target = spec.get('balance')
    if not target or target not in epochs.event_id:
        return None
    codes = epochs.events[:, 2]
    pool = np.flatnonzero(codes == epochs.event_id[target])
    n = min(int((codes == code).sum()) for name, code in epochs.event_id.items()
            if name != target)
    if len(pool) <= n:
        return None
    chosen = pool[np.random.RandomState(seed).permutation(len(pool))[:n]]
    return np.sort(np.concatenate([chosen, np.flatnonzero(codes != epochs.event_id[target])]))


#%%
# ============================================================
# Configuration specific to the windowed analysis
# ============================================================

# The evaluation matrix: {mode: (train recipe, test recipe)}.
#
# Naming: <train>2<test>, where the letter is the centering recipe each side used -
# the same letters as full_epoch_batch and session_batch:
#
#     c   class means computed per XDF FILE - what EEG_Preprocessing produces with
#         CenterByClass=True (the 'centered' epoch variant), so it also removes
#         between-session drift. The recipe name behind the letter is 'file'.
#     u   not centered (the 'uncentered' variant)
#
# full_epoch_batch adds g = global pooled and l = fold-local, which need class means
# re-estimated on a chosen trial subset. This module does not implement those: it
# pairs whole epoch variants, so _variant_for below rejects them rather than
# quietly substituting one.
#
# Centering is params_dict['CenterByClass'], applied inside EEG_Preprocessing once per
# recording - which is exactly what the two variants are: subject_params sets the flag
# from the variant name. So a cross cell is not built by centering part of one set; it
# takes training rows from one complete variant and test rows from the other. The two
# variants are trial-aligned (same events, same order), which
# run_windowed_classification_aug_cv requires and this module asserts.
#
# c2u is the deployment question: the live loop serves UNCENTERED data, because
# class-conditional centering cannot be applied to an unlabelled trial (you would
# have to know its class to pick the mean to subtract).
#
# t2t and r2r are the LABEL-FREE recipes, and they get no cross cells. A cross cell
# exists for c because per-class centering cannot be applied to an unlabelled trial
# at all, so the train/test mismatch is forced by deployment. These two need no
# labels, so a live system applies the identical transform to every incoming trial -
# t2u would measure a preprocessing bug, not a quantity.
MODES = {
    'c2c': ('file', 'file'),   # what Main_Experiment measures today
    'u2u': (None, None),       # a pipeline that never centers
    'c2u': ('file', None),     # train centered, serve live  <- the question
    'u2c': (None, 'file'),     # symmetry check
    't2t': ('trial', 'trial'),          # per-trial CAR, label-free, deployable
    'r2r': ('recording', 'recording'),  # per-recording grand mean, label-free
}

# The two comparisons the matrix exists to produce.
#   cost_of_centering_at_inference = c2c - c2u
#       how much of a centered-trained model's measured accuracy evaporates once it
#       is served the uncentered data the live loop actually produces.
#   centered_vs_never_centered     = c2u - u2u
#       whether that centered-trained model, serving uncentered data, still beats a
#       model that never centered at all. Negative means train uncentered to deploy.
#   trial_car_benefit              = t2t - u2u
#       whether re-referencing to the trial's own channel mean buys anything.
#   recording_drift_benefit        = r2r - u2u
#       whether removing each recording's grand mean buys anything. This is the
#       between-session drift that 'file' removes along with the class means.
#   deployable_vs_deployable       = r2r - c2u
#       the one that decides what to ship: both sides are achievable live.
MODE_DELTAS = {
    'cost_of_centering_at_inference': ('c2c', 'c2u'),
    'centered_vs_never_centered': ('c2u', 'u2u'),
    'trial_car_benefit': ('t2t', 'u2u'),
    'recording_drift_benefit': ('r2r', 'u2u'),
    'deployable_vs_deployable': ('r2r', 'c2u'),
}

# {recipe: epoch variant}. The modes above name recipes, the epoch cache is keyed on
# variants, and this is the only place the two vocabularies meet.
_RECIPE_VARIANTS = {'file': 'centered', None: 'uncentered',
                    'trial': 'trial', 'recording': 'grand'}

# How a recipe is spelled in the printed tables, which talk about epoch variants.
_RECIPE_LABELS = {'file': 'centered', None: 'uncentered',
                  'trial': 'trial-CAR', 'recording': 'rec-grand'}


def _variant_for(recipe):
    """
    The epoch variant a centering recipe corresponds to.

    Raises on 'global'/'fold': full_epoch_batch implements those by re-estimating
    class means on a chosen trial subset, which this module has no machinery for.
    Falling back to a variant would silently answer a different question.
    """
    if recipe not in _RECIPE_VARIANTS:
        raise ValueError(
            f"recipe {recipe!r} has no epoch variant in this module - {list(MODES)} "
            f"pair whole variants, so only {list(_RECIPE_VARIANTS)} are supported. "
            f"'global'/'fold' live in full_epoch_batch.")
    return _RECIPE_VARIANTS[recipe]

# RepeatedStratifiedKFold, not StratifiedShuffleSplit: same 10 fits and the same
# 80/20 proportions, but each repeat is a true partition, so every trial is tested
# exactly n_repeats times and none is skipped. ShuffleSplit(10, 0.2) leaves ~11% of


EVAL_WINDOW = (2.0, 5.0)       # headline accuracy window
PRE_CUE_WINDOW = (-2.0, 0.0)   # must be ~chance; the leakage canary
CONFUSION_WINDOWS = ((0.0, 5.0), (2.0, 5.0), (-2.0, 0.0))
PRE_CUE_FLAG_MARGIN = 0.10     # flag when pre-cue accuracy exceeds chance by this


# One file per MODE, not per epoch variant - the filenames on disk are
# group_windowed_c2c.json and friends.
GROUP_RESULTS_NAME = 'group_windowed_{mode}.json'
SUMMARY_CSV_NAME = 'windowed_summary.csv'
SUMMARY_JSON_NAME = 'windowed_summary.json'


CAVEATS = [
    "The c/u modes are a train/test centering matrix: c2c/u2u are the diagonals, c2u trains "
    "on centered data and tests on uncentered data (the live case, since class-conditional "
    "centering cannot be applied to an unlabelled trial), and u2c is the symmetry check. "
    "t2t and r2r are the LABEL-FREE recipes and have diagonal cells only: being applicable "
    "to an unlabelled trial, they are applied on both sides live, so a cross cell would "
    "describe a preprocessing bug rather than a deployment constraint. Every mode uses "
    "identical CV folds, so the delta_* columns are exactly paired per subject.",
    "THE TWO LABEL-FREE RECIPES. t re-references each trial to its own channel mean: "
    "leak-free trivially, since it has no estimation set at all, but it removes no evoked "
    "response, so t2t is a different preprocessing choice rather than a leak-free c2c. It "
    "costs one covariance rank, so it needs a shrunk estimator. r removes each RECORDING's "
    "grand mean - the between-session drift that the file recipe removes along with the "
    "class means - and is transductive within a recording, the same bargain "
    "RiemannianRecentering makes. delta_deployable_vs_deployable (r2r - c2u) is the "
    "comparison that decides what to ship, because both sides are achievable live.",
    "on centered data and tests on uncentered data (the live case, since class-conditional "
    "centering cannot be applied to an unlabelled trial), and u2c is the symmetry check. All "
    "four use identical CV folds, so the delta_* columns are exactly paired per subject.",
    "POOLED CENTERING LIMITATION: the centered copy's class means were computed per XDF file "
    "over every trial of that class in that file - test trials included, which is the leak. "
    "So in c2u the TEST data is clean uncentered signal but the "
    "TRAINING data still carries the label leak. c2u therefore answers 'what happens if you "
    "train the way Main_Experiment does today and then deploy', not 'what happens if you train "
    "centering correctly and then deploy'. The leak-free version would centre inside each fold "
    "using training-fold class means only - full_epoch_batch implements it (its fold-local mode).",
    "HOW BIG THAT LEAK IS, measured rather than asserted. The pre-cue window (-2..0 s) "
    "carries no class signal, so anything above chance there is artifact. n=19, "
    "ts+FGDA+rct: u2u 0.2547 (the artifact floor with no centering at all), c2u 0.2585, "
    "c2c 0.2597, against 0.25 chance. The part attributable to centering is +0.004 to "
    "+0.005; full_epoch_batch's independent global-versus-fold-local contrast puts it at "
    "+0.011. This is far below "
    "PRE_CUE_FLAG_MARGIN, so precue_flag CANNOT detect it - read the raw acc_precue_* "
    "values, not the flag. And fixing it by moving centering into the fold is not "
    "obviously worth it: fold-local centering measured -0.010 (n.s.) against no centering "
    "at all, because fold-local pooling destroys the per-file structure that the "
    "per-file-versus-global contrast (+0.063) says carries the benefit.",
    "A SEPARATE AND POSSIBLY LARGER LEAK, specific to this module: the epoch is 11 s "
    "(epoch_tmin -5, epoch_tmax 6) while the median inter-trial interval is ~11.1 s "
    "(min ~9.5 s), so about 45 percent of ADJACENT TRIAL PAIRS OVERLAP by up to ~1.5 s - "
    "trial i's tail (+4.5..+6 s) shares raw samples with trial i+1's early pre-cue "
    "(-5..-3.5 s). Because this module slides across the whole epoch and "
    "RepeatedStratifiedKFold splits trials at random, adjacent trials routinely land on "
    "opposite sides of the split. full_epoch_batch is unaffected (its window is 0..5 s, "
    "which would need ISI < 5 s to overlap). It does not touch the -2..0 pre-cue window, "
    "so the numbers above stay clean, but it is unmeasured and no centering recipe "
    "addresses it.",
    "Centering removes the per-class evoked response, so centered results are induced power.",
    "acc_precue_* covers windows entirely before the cue and must be at chance "
    f"(flagged when it exceeds chance by {PRE_CUE_FLAG_MARGIN}). Read it before the headline.",
    "acc_eval_within_sem / _within_ci95 are within-subject and ANTICONSERVATIVE: any two of "
    "the 10 CV training sets share ~78% of their trials, so fold scores are correlated and "
    "std/sqrt(n_folds) understates the variance. Use the GROUP row's between-subject spread.",
    f"CV is RepeatedStratifiedKFold({CV_N_SPLITS}, n_repeats={CV_N_REPEATS}); Main_Experiment "
    "used StratifiedShuffleSplit(10, 0.2), which left ~11% of trials never tested. Per-subject "
    "numbers therefore differ slightly from prior Metrics/ results.",
    f"Balancing applies only when a '{BALANCE_TRIGGER_CLASS}' class is present, in which case "
    "that class is subsampled to the smallest other one. The 4-class MI config has no "
    f"'{BALANCE_TRIGGER_CLASS}' and so runs UNBALANCED by design: raw accuracy sits against a "
    "per-subject majority_baseline rather than 1/n_classes, which is why macro F1 is reported "
    "beside it.",
    "Training uses only the [classifier_window_s, classifier_window_e] crop and the minimum "
    "inter-trial gap exceeds that window, so training segments from different trials never "
    "share samples, even though the full 11 s epochs do overlap at their edges.",
    "Subjects without an entry in get_subject_bad_electrodes keep all channels while others "
    "drop 1-5, so n_channels varies across subjects; see the n_channels / dropped_bads columns.",
    "Subjects lacking one of the desired classes are benchmarked on the classes they have and "
    "excluded from the group cohort (in_group_cohort=False) rather than compared across "
    "different class counts.",
    "CAUSALITY. With filter_method='iir' every filter is a forward-only Butterworth "
    "(phase='forward'), so a window's content depends on no later sample - what a live "
    "decoder has. With 'fir' the filters are zero-phase and each window also carries about "
    "0.8 s of LATER signal, which makes onsets early and flatters the first windows after the "
    "cue. The decoding cache has no ICA. Read params.filter_method in the provenance block.",
    "RANDOM FOLDS ARE NOT DEPLOYMENT. The folds mix every block of the session, so a model "
    "is trained on trials recorded after the ones it is tested on. This measures WHEN the "
    "information is decodable within a session; accuracy for a decoder trained on the "
    "calibration blocks and run on later ones needs a chronological split.",
    "PIPELINES. ts+FGDA is train-only. ts+FGDA+rct is TRANSDUCTIVE: each window of the test "
    "fold is recentred by the Riemannian mean of the test fold's trials at that same window, "
    "future trials included - impossible live. ts+FGDA+drct whitens each recording by the "
    "Riemannian mean of its TRAINING crops in the fold: no test sample enters it, but the "
    "reference may include trials recorded after the test trial.",
    "TIME AXIS. Windows are labelled by their END time t - the moment a live decoder has the "
    "window's last sample and can decide - and a window ending at t holds data from "
    "[t - win_len, t]. Windows ending between 0 and win_len straddle the cue.",
]

# The caveats ship inside windowed_summary.json, so a mode named there but not defined
# here would be a wrong claim travelling with the numbers.
assert_caveat_modes(CAVEATS, MODES, 'windowed_batch')

# The caveats that describe the random within-session folds. A run evaluated on another
# split passes a ``protocol`` ({'name', 'caveats', 'cv'}) to the summaries, which drops
# these and ships its own - so a held-out-block result never travels with a statement
# about random folds.
_CV_CAVEAT_PREFIXES = ('RANDOM FOLDS ARE NOT DEPLOYMENT', 'CV is ', 'acc_eval_within_sem',
                       'A SEPARATE AND POSSIBLY LARGER LEAK')


def _protocol_caveats(caveats, protocol=None):
    """``caveats`` as they apply under ``protocol`` (unchanged without one)."""
    if not protocol:
        return list(caveats)
    return ([c for c in caveats if not c.startswith(_CV_CAVEAT_PREFIXES)]
            + list(protocol['caveats']))


#%%
# ============================================================
# Figures
# ============================================================

def save_subject_figures(subject, variant, scores_windows, folds_cm, w_times,
                         params_dict, paths=None):
    """Accuracy-over-time plus one confusion matrix per CONFUSION_WINDOWS entry."""
    paths = paths or project_paths()
    out_dir = subject_figure_dir(subject, variant, paths)
    _capture_figures(plot_accuracy_over_time, out_dir / 'accuracy_over_time.png', paths,
                     scores_windows=scores_windows, w_times=w_times,
                     params_dict=params_dict, axes_handle=None)
    for t_start, t_end in CONFUSION_WINDOWS:
        _capture_figures(plot_average_confusion_fixed_cv,
                         out_dir / f'confusion_{t_start}-{t_end}s.png', paths,
                         folds_conf_matrices_per_window=folds_cm, w_times=w_times,
                         t_start=t_start, t_end=t_end, normalize=True)


def save_group_figures(group_results, variant, n_classes, paths=None):
    """Group accuracy-over-time and group confusion matrix for one variant."""
    paths = paths or project_paths()
    out_dir = _variant_dir(paths.group_figures, variant)
    w_times = group_results[0]['w_times']
    _capture_figures(plot_accuracy_over_time_group,
                     out_dir / 'accuracy_over_time_group.png', paths,
                     group_results=group_results, n_classes=n_classes, figsize=(12, 5))
    t_start, t_end = EVAL_WINDOW
    _capture_figures(plot_average_confusion_fixed_cv_group,
                     out_dir / f'confusion_group_{t_start}-{t_end}s.png', paths,
                     group_results=group_results, w_times=w_times,
                     t_start=t_start, t_end=t_end, normalize=True)



#%%
# ============================================================
# Per-subject worker
# ============================================================

def _save_predictions(subject, mode, collected, scores_windows, w_times, events, params,
                      recording, align_log, paths, bounds=None, trial_id=None,
                      n_splits=CV_N_SPLITS, extra=None):
    """
    Write ``Metrics/Predictions/<subject>_<mode>.npz`` (and, for +drct, the reference
    log under ``Metrics/drct/``) - the per-trial record the real-time metrics need.

    Outside ``Metrics/Individuals/`` on purpose: the completeness globs there count
    one file per subject, so a sidecar must not make a failed subject look done.

    Checks, before writing, that the stored predictions reproduce every fold's score
    exactly: the npz is then provably the data behind the module's own numbers.

    ``trial_id`` (each trial's index in the cache file) identifies trials across runs.
    ``n_splits`` is the folds per repeat: every trial must be predicted exactly once per
    repeat, so a single held-out split passes its test trials alone with n_splits=1.
    ``extra`` adds arrays to the npz.
    """
    label_of = {code: name for name, code in params['events_trigger_dict'].items()}
    y_true = np.array([label_of[code] for code in events[:, 2]])
    for k, fold in enumerate(collected):
        acc = (fold['y_pred'] == y_true[fold['test_idx']][None, :]).mean(axis=1)
        if not np.allclose(acc, scores_windows[k]):
            raise AssertionError(f"[{subject}/{mode}] fold {k}: stored predictions do not "
                                 f"reproduce the fold's window scores")
    pred = WS.assemble_predictions(collected, len(y_true), n_splits)
    out = paths.out / 'Metrics' / 'Predictions'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f'{subject}_{mode}.npz', pred=pred, y_true=y_true,
        recording=np.asarray(recording if recording is not None else [], dtype=str),
        w_times=np.asarray(w_times, dtype=float),
        classes=np.array(WS.ordered_classes(y_true)),
        pipeline=np.array(params.get('pipeline_name', '')),
        align_by_recording=np.array(bool(params.get('align_by_recording'))),
        # per-trial window-end span holding that trial only (_window_bounds)
        **({'valid_end_lo': bounds[0], 'valid_end_hi': bounds[1]} if bounds else {}),
        **({'trial_id': np.asarray(trial_id, dtype=int)} if trial_id is not None else {}),
        **(extra or {}))
    if align_log:
        log_dir = paths.out / 'Metrics' / 'drct'
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f'{subject}_{mode}.json').write_text(json.dumps(
            [{str(r): v for r, v in fold.items()} for fold in align_log], indent=1))


def run_subject_windowed(subject, modes=None, params_dict=None, paths=None, force=False,
                          save_figs=True, seed=RANDOM_SEED,
                          balance_trigger_class=BALANCE_TRIGGER_CLASS, task=None):
    """
    Cross-validate one subject across the train/test centering matrix.

    Loads both epoch variants once, balances them with a single shared selection,
    and evaluates every mode in MODES off the *same* folds, so the differences
    between modes are exactly paired and attributable only to the centering of the
    training and test sources.

    ``task`` (a WINDOWED_TASKS key) restricts the cache's epochs to that task's classes,
    applies its merge and its balance rule first; None uses the cache's class set as is.

    Returns ``{mode: result dict}`` plus a shared 'meta' entry.
    """
    paths = paths or project_paths()
    modes = as_selection(modes, MODES, 'modes', 'windowed_batch')
    if (params_dict or {}).get('align_warmup'):
        raise ValueError("align_warmup needs a held-out block to warm up on; within-session "
                         "folds have none (use loro_windowed)")
    # balance/Split_training_validation use np.random and random, both unseeded.
    np.random.seed(seed)
    random.seed(seed)
    started = time.perf_counter()

    # --- load the variants the selected modes need ---------------------------
    # Params are built for every variant regardless (they are just dicts, and the
    # mode loop indexes them by train variant); only the epochs load lazily, since
    # each one costs a preprocessing pass and a multi-GB cache file.
    wanted = variants_for_recipes({r for m in modes for r in MODES[m]}, _RECIPE_VARIANTS)
    epochs_by_variant, params_by_variant, meta = {}, {}, None
    for variant in EPOCH_VARIANTS:
        params_by_variant[variant] = subject_params(subject, variant, params_dict, paths)
        if variant not in wanted:
            continue
        epochs_by_variant[variant], meta = load_or_build_epochs(
            subject, variant, params_by_variant[variant], paths, force)
    _assert_variants_aligned(subject, epochs_by_variant)
    ref_variant = next(v for v in EPOCH_VARIANTS if v in epochs_by_variant)

    # Before any restriction, while every class is present to say where the next cue is:
    # the window-end span in which each epoch's windows hold that epoch only.
    win_len = params_by_variant[ref_variant]['windowed_prediction_params']['win_len']
    lo, hi = _window_bounds(epochs_by_variant[ref_variant], win_len)
    for epochs in epochs_by_variant.values():
        if epochs.metadata is None:
            epochs.metadata = pd.DataFrame(index=range(len(epochs)))
        epochs.metadata['valid_end_lo'], epochs.metadata['valid_end_hi'] = lo, hi
        # each epoch's position in the cache file: the trial's identity in the stored npz,
        # so runs that keep different trials (other folds, other balancing) can be paired
        epochs.metadata['cache_index'] = np.arange(len(epochs))

    task_balanced = False
    if task is not None:
        spec = WINDOWED_TASKS[task]
        epochs_by_variant = {v: _task_epochs(e, spec) for v, e in epochs_by_variant.items()}
        for params in params_by_variant.values():
            params['desired_events'] = list(spec['classes'])
        pool_counts = _class_counts(epochs_by_variant[ref_variant])
        keep = _task_balance_indices(epochs_by_variant[ref_variant], spec, seed)
        if keep is not None:
            epochs_by_variant = {v: e[keep] for v, e in epochs_by_variant.items()}
            task_balanced = True
        print(f"  [{subject}] task {task}: {pool_counts} -> "
              f"{_class_counts(epochs_by_variant[ref_variant])}")

    reference = epochs_by_variant[ref_variant]
    counts_before = _class_counts(reference)
    n_epochs_before = len(reference)

    # --- balance ONCE, apply the same selection to both variants -------------
    keep, balanced = _balance_indices(reference, balance_trigger_class)
    balanced = balanced or task_balanced
    if keep is not None:
        epochs_by_variant = {v: e[keep] for v, e in epochs_by_variant.items()}
        reference = epochs_by_variant[ref_variant]
        print(f"  [{subject}] balanced {counts_before} -> {_class_counts(reference)} "
              f"({n_epochs_before} -> {len(reference)} trials)")
    counts_after = _class_counts(reference)

    # --- label space, from THIS subject's epochs ----------------------------
    # classifier_training inverts events_trigger_dict to build string labels, so a
    # stale one yields a wrong label space rather than an error.
    events = reference.events
    for params in params_by_variant.values():
        params['events_trigger_dict'] = {k: v for k, v in reference.event_id.items()
                                         if k in params['desired_events']}
        params['desired_events'] = list(params['events_trigger_dict'])
    params = params_by_variant[ref_variant]
    assert set(params['events_trigger_dict'].values()) == set(np.unique(events[:, 2])), (
        f"[{subject}] label space mismatch: events_trigger_dict="
        f"{params['events_trigger_dict']} vs event codes {sorted(set(np.unique(events[:, 2])))}")

    # which XDF file each (balanced) trial came from: +drct's references are per recording
    recording = (reference.metadata['recording'].to_numpy()
                 if reference.metadata is not None and 'recording' in reference.metadata
                 else None)

    bounds = ((reference.metadata['valid_end_lo'].to_numpy(dtype=float),
               reference.metadata['valid_end_hi'].to_numpy(dtype=float))
              if reference.metadata is not None and 'valid_end_lo' in reference.metadata
              else None)
    trial_id = reference.metadata['cache_index'].to_numpy(dtype=int)

    # --- crop both variants --------------------------------------------------
    cropped_by_variant = {}
    for variant, epochs in epochs_by_variant.items():
        train_inds, validation_inds, _ = Split_training_validation(
            epochs, None, params['events_trigger_dict'])
        cropped_by_variant[variant] = crop_the_data(
            epochs.copy(), train_inds, validation_inds,
            params['classifier_window_s'], params['classifier_window_e'],
            use_all_for_training=False)['epochs_cropped']

    # --- evaluate every cell of the matrix on identical folds ----------------
    dropped = sorted(set(params['Electorde_Group']) - set(reference.ch_names))
    shared = {
        'subject': subject,
        'classes': list(params['desired_events']),
        'n_classes': len(params['desired_events']),
        'ch_names': list(reference.ch_names),
        'n_channels': len(reference.ch_names),
        'dropped_bads': dropped,
        'n_files': len(meta['files']),
        'n_epochs': len(reference),
        'n_epochs_before': n_epochs_before,
        'counts_before': counts_before,
        'counts_after': counts_after,
        'balanced': balanced,
        'task': task,
    }

    results = {}
    for mode in modes:
        train_recipe, test_recipe = MODES[mode]
        train_variant = _variant_for(train_recipe)
        test_variant = _variant_for(test_recipe)
        # The TRAIN variant's params, not EPOCH_VARIANTS[0]'s. CenterByClass is the one
        # key subject_params varies by variant, and no pipeline read it until
        # dpca+ts+lda - which must refuse the centered variant, since per-class mean
        # removal zeroes the condition marginalization it decomposes. Every other
        # pipeline is unaffected (the two dicts are otherwise identical), and the
        # params recorded with the result now describe the data actually trained on:
        # a u2u run used to save CenterByClass=True.
        mode_params = params_by_variant[train_variant]
        mode_started = time.perf_counter()
        # A fresh generator per mode, but identical folds: same labels, same
        # random_state, so the modes are exactly paired.
        cv_split = _make_cv_split(cropped_by_variant[train_variant], events)
        collected, align_log = [], []
        scores_windows, folds_cm, w_times = run_windowed_classification_aug_cv(
            epochs_by_variant[test_variant], cropped_by_variant[train_variant],
            cv_split, mode_params, recording=recording, align_log=align_log,
            collect=collected)
        _save_predictions(subject, mode, collected, scores_windows, w_times, events,
                          mode_params, recording, align_log, paths, bounds, trial_id)

        if save_figs:
            save_subject_figures(subject, mode, scores_windows, folds_cm, w_times,
                                 mode_params, paths)

        results[mode] = dict(
            shared, mode=mode, train_variant=train_variant, test_variant=test_variant,
            scores_windows=scores_windows,
            folds_confusion_matrices_per_window=folds_cm, w_times=w_times,
            params=mode_params,
            runtime_s=round(time.perf_counter() - mode_started, 1))
        print(f"  [{subject}/{mode}] train={train_variant} test={test_variant} "
              f"-> {results[mode]['runtime_s']}s")

    print(f"  [{subject}] {len(modes)} mode(s) in "
          f"{round(time.perf_counter() - started, 1)}s")
    return results



#%%
# ============================================================
# Summary
# ============================================================

def _quiet_stats(entries, n_classes, tmin=None, tmax=None):
    """descriptive_stats_group without its printed table."""
    with redirect_stdout(io.StringIO()):
        return descriptive_stats_group(entries, n_classes=n_classes, tmin=tmin, tmax=tmax)



def _add_mode_deltas(row, metrics=('acc_eval_mean', 'f1_macro_eval')):
    """Paired mode differences. Identical folds across modes make these exact."""
    for name, (left, right) in MODE_DELTAS.items():
        for metric in metrics:
            a, b = row.get(f'{metric}_{left}'), row.get(f'{metric}_{right}')
            if a is not None and b is not None and not (pd.isna(a) or pd.isna(b)):
                suffix = '' if metric == 'acc_eval_mean' else '_f1'
                row[f'delta_{name}{suffix}'] = a - b
    return row


def _cohorts(group_results):
    """
    Split entries into the largest comparable cohort and the rest.

    Comparability is (class tuple, n_windows): mixing a 3-class subject into
    4-class group stats would compare different chance levels, and unequal window
    counts break descriptive_stats_group's shared-shape assumption.
    """
    buckets = {}
    for entry in group_results:
        classes = tuple(entry.get('desired_events') or [])
        n_windows = len(np.asarray(entry['scores_windows'], dtype=float)[0])
        buckets.setdefault((classes, n_windows), []).append(entry)
    if not buckets:
        return [], {}
    key = max(buckets, key=lambda k: len(buckets[k]))
    cohort = buckets[key]
    excluded = {}
    for other_key, entries in buckets.items():
        if other_key == key:
            continue
        for entry in entries:
            excluded[entry['subject_name']] = (
                f"classes={list(other_key[0])}, n_windows={other_key[1]} "
                f"(cohort is {list(key[0])}, {key[1]})")
    return cohort, excluded



def _variant_columns(entry, n_classes, chance):
    """The per-variant metric block for one subject."""
    stats_full = _quiet_stats([entry], n_classes)['per_subject'][0]
    stats_eval = _quiet_stats([entry], n_classes, *EVAL_WINDOW)['per_subject'][0]
    stats_pre = _quiet_stats([entry], n_classes, *PRE_CUE_WINDOW)['per_subject'][0]
    return {
        'acc_full_mean': stats_full['mean'],
        'acc_full_peak': stats_full['peak_acc'],
        'acc_full_peak_t': stats_full['peak_time'],
        'acc_eval_mean': stats_eval['mean'],
        'acc_eval_within_sem': stats_eval['sem'],
        'acc_eval_within_ci95': stats_eval['ci95'],
        'acc_eval_fold_min': stats_eval['min'],
        'acc_eval_fold_max': stats_eval['max'],
        'acc_eval_above_chance': stats_eval['above_chance'],
        'f1_macro_eval': _f1_macro_from_cms(entry, *EVAL_WINDOW),
        'bal_acc_eval': _balanced_accuracy_from_cms(entry, *EVAL_WINDOW),
        'acc_precue_mean': stats_pre['mean'],
        'precue_flag': bool(stats_pre['mean'] > chance + PRE_CUE_FLAG_MARGIN),
        'n_folds': stats_eval['n_folds'],
        'n_windows': stats_full['n_windows'],
    }



def build_summary(results_by_variant, subject_meta, failures=None,
                            params_dict=None, paths=None, write=True, protocol=None):
    """
    Build, write and print the cross-subject summary.

    One row per subject with both variants side by side, plus a GROUP row carrying
    the between-subject statistics - the uncertainty that actually supports a claim
    about the pipeline. Returns ``(DataFrame, payload)``.

    ``protocol`` ({'name', 'caveats', 'cv'}) describes a split other than the random
    within-session folds: it replaces their caveats and the provenance's ``cv`` entry.
    """
    paths = paths or project_paths()
    failures = failures or {}
    cohorts = {v: _cohorts(entries) for v, entries in results_by_variant.items()}

    # failures are keyed '<subject>/<variant>'; rows are per subject
    failed_subjects = {key.split('/')[0] for key in failures}
    subjects = sorted({e['subject_name'] for entries in results_by_variant.values()
                       for e in entries} | failed_subjects | set(subject_meta))
    rows = []
    for subject in subjects:
        meta = subject_meta.get(subject, {})
        subject_failures = {k.split('/', 1)[1]: v for k, v in failures.items()
                            if k.split('/')[0] == subject}
        row = {'subject': subject,
               'status': ('failed' if len(subject_failures) >= len(results_by_variant)
                          else 'partial' if subject_failures else 'ok'),
               'error': '; '.join(f'{v}: {e}' for v, e in sorted(subject_failures.items())),
               'n_files': meta.get('n_files'),
               'n_epochs': meta.get('n_epochs'),
               'n_epochs_before': meta.get('n_epochs_before'),
               'n_channels': meta.get('n_channels'),
               'dropped_bads': '|'.join(meta.get('dropped_bads') or []),
               'classes': '|'.join(meta.get('classes') or []),
               'n_classes': meta.get('n_classes'),
               'balanced': meta.get('balanced'),
               }
        counts = meta.get('counts_after') or {}
        row['chance'] = 1.0 / meta['n_classes'] if meta.get('n_classes') else None
        row['majority_baseline'] = (max(counts.values()) / sum(counts.values())
                                    if counts else None)
        for event in DESIRED_EVENTS:
            row[f'n_{event}'] = counts.get(event)

        for variant in results_by_variant:
            entry = next((e for e in results_by_variant[variant]
                          if e['subject_name'] == subject), None)
            if entry is None or not meta.get('n_classes'):
                continue
            block = _variant_columns(entry, meta['n_classes'], row['chance'])
            for key, value in block.items():
                if key in ('n_folds', 'n_windows'):
                    row[key] = value
                else:
                    row[f'{key}_{variant}'] = value
            row[f'runtime_s_{variant}'] = meta.get(f'runtime_s_{variant}')

        # in the cohort only if EVERY variant agrees; assigning inside the loop
        # above would silently let the last variant win on a disagreement.
        row['in_group_cohort'] = bool(results_by_variant) and all(
            any(e['subject_name'] == subject for e in cohorts[v][0])
            for v in results_by_variant if results_by_variant[v])

        _add_mode_deltas(row)
        rows.append(row)

    group_row = {'subject': 'GROUP', 'status': 'ok', 'error': ''}
    group_stats = {}
    for variant, (cohort, excluded) in cohorts.items():
        if not cohort:
            continue
        n_classes = len(cohort[0].get('desired_events') or DESIRED_EVENTS)
        stats = _quiet_stats(cohort, n_classes, *EVAL_WINDOW)
        pre = _quiet_stats(cohort, n_classes, *PRE_CUE_WINDOW)
        group_stats[variant] = {'eval': stats['group'], 'precue': pre['group'],
                                'n_subjects': stats['group']['n_subjects'],
                                'classes': list(cohort[0].get('desired_events') or []),
                                'excluded': excluded}
        group_row['n_classes'] = n_classes
        group_row['chance'] = 1.0 / n_classes
        group_row[f'acc_eval_mean_{variant}'] = stats['group']['grand_mean']
        group_row[f'acc_eval_between_std_{variant}'] = stats['group']['between_std']
        group_row[f'acc_eval_between_sem_{variant}'] = stats['group']['sem']
        group_row[f'acc_eval_between_ci95_{variant}'] = stats['group']['ci95']
        group_row[f'acc_eval_above_chance_{variant}'] = stats['group']['above_chance']
        group_row[f'acc_precue_mean_{variant}'] = pre['group']['grand_mean']
        group_row['n_subjects'] = stats['group']['n_subjects']

        # Group macro F1 is the mean of the per-subject values (descriptive_stats_group
        # only knows about accuracy), with the between-subject spread beside it.
        f1s = np.array([r.get(f'f1_macro_eval_{variant}') for r in rows
                        if r.get('in_group_cohort')
                        and r.get(f'f1_macro_eval_{variant}') is not None], dtype=float)
        f1s = f1s[~np.isnan(f1s)]
        if len(f1s):
            group_row[f'f1_macro_eval_{variant}'] = float(f1s.mean())
            group_row[f'f1_macro_between_std_{variant}'] = (
                float(f1s.std(ddof=1)) if len(f1s) > 1 else float('nan'))
            group_stats[variant]['f1_macro'] = {
                'mean': float(f1s.mean()),
                'between_std': float(f1s.std(ddof=1)) if len(f1s) > 1 else float('nan'),
                'n_subjects': int(len(f1s))}
    _add_mode_deltas(group_row)
    rows.append(group_row)

    df = pd.DataFrame(rows)
    payload = {
        'run': _run_provenance(params_dict, subjects, paths,
                               modes={m: list(v) for m, v in MODES.items()},
                               eval_window=list(EVAL_WINDOW),
                               pre_cue_window=list(PRE_CUE_WINDOW),
                               **({'cv': protocol['cv'], 'protocol': protocol['name']}
                                  if protocol else {})),
        'group': group_stats,
        'per_subject': rows[:-1],
        'failures': failures,
        'caveats': _protocol_caveats(CAVEATS, protocol),
    }
    if write:
        csv_path = paths.out / SUMMARY_CSV_NAME
        json_path = paths.out / SUMMARY_JSON_NAME
        df.to_csv(csv_path, index=False)
        json_path.write_text(json.dumps(payload, indent=1, default=str))
        print(f"  saved {csv_path.relative_to(paths.root)}")
        print(f"  saved {json_path.relative_to(paths.root)}")

    _print_summary(df, group_stats)
    return df, payload


def _print_summary(df, group_stats):
    """The human-readable table, leading with the leakage canary."""
    print(f"\n{'=' * 78}\nWindowed summary\n{'=' * 78}")
    cols = ['subject', 'status', 'n_classes', 'n_channels', 'n_epochs', 'majority_baseline']
    for mode in MODES:
        cols += [c for c in (f'acc_eval_mean_{mode}', f'f1_macro_eval_{mode}')
                 if c in df.columns]
    cols += [c for c in df.columns if c.startswith('delta_')]
    with pd.option_context('display.width', 250, 'display.max_columns', 60):
        print(df[[c for c in cols if c in df.columns]].to_string(
            index=False, float_format=lambda v: f'{v:.3f}'))

    print(f"\n{'-' * 78}\nTrain/test centering matrix (accuracy {EVAL_WINDOW[0]}-"
          f"{EVAL_WINDOW[1]}s, macro F1 in brackets)\n{'-' * 78}")
    group = df[df.subject == 'GROUP']
    if len(group):
        g = group.iloc[0]
        # Iterate the RECIPES that MODES actually uses, rather than a fixed 2x2, so a
        # recipe added above shows up here without a second edit. Rows and columns
        # are labelled with the variant names a reader thinks in.
        recipes = [r for r in _RECIPE_LABELS
                   if any(r in pair for pair in MODES.values())]
        print(f"{'':<16}" + ''.join(f"{'test ' + _RECIPE_LABELS[r]:>20}" for r in recipes))
        for train in recipes:
            cells = []
            for test in recipes:
                mode = next((m for m, (tr, te) in MODES.items()
                             if tr == train and te == test), None)
                acc, f1 = g.get(f'acc_eval_mean_{mode}'), g.get(f'f1_macro_eval_{mode}')
                if acc is None or pd.isna(acc):
                    cells.append('-')
                elif f1 is None or pd.isna(f1):
                    cells.append(f"{acc:.3f}")
                else:
                    cells.append(f"{acc:.3f} [{f1:.3f}]")
            print(f"train {_RECIPE_LABELS[train]:<10}" + ''.join(f"{c:>20}" for c in cells))

    for mode, stats in group_stats.items():
        g = stats['eval']
        train, test = (_RECIPE_LABELS.get(r, '?') for r in MODES.get(mode, ('?', '?')))
        f1 = stats.get('f1_macro', {})
        print(f"\n[{mode}] train={train} test={test} | n={g['n_subjects']} subjects, "
              f"classes={stats['classes']}")
        print(f"   accuracy {EVAL_WINDOW[0]}-{EVAL_WINDOW[1]}s: {g['grand_mean']:.3f} "
              f"+/- {g['between_std']:.3f} (between-subject SD), "
              f"SEM {g['sem']:.3f}, 95% CI +/-{g['ci95']:.3f}")
        if f1:
            print(f"   macro F1: {f1['mean']:.3f} +/- {f1['between_std']:.3f} "
                  f"(between-subject SD)")
        print(f"   pre-cue {PRE_CUE_WINDOW[0]}-{PRE_CUE_WINDOW[1]}s: "
              f"{stats['precue']['grand_mean']:.3f}   <- must be near chance")
        if stats['excluded']:
            print(f"   excluded from cohort: {stats['excluded']}")

    # `is True` on purpose: a missing/failed variant leaves NaN here, and NaN is
    # truthy, which would flag every failed subject as a leak.
    flagged = [r['subject'] for _, r in df.iterrows()
               if any(r.get(f'precue_flag_{v}') is True for v in MODES)]
    if flagged:
        print(f"\n!! PRE-CUE ACCURACY ABOVE CHANCE for {flagged} - investigate before "
              f"trusting the headline numbers.")


def summarize_windowed(results_by_variant=None, subject_meta=None, failures=None,
                        params_dict=None, paths=None, save_figs=True, write=True,
                        label=None, protocol=None):
    """
    Group statistics, group figures and the summary table.

    Re-runnable from disk: with no arguments it loads
    ``Benchmark/Metrics/Group/group_windowed_<variant>.json``, so the summary can be
    rebuilt without re-classifying anything. ``protocol``: see build_summary.
    """
    paths = paths or project_paths(label=label, params_dict=params_dict)
    if results_by_variant is None:
        results_by_variant, subject_meta = load_windowed_results(paths)
    if not any(results_by_variant.values()):
        print("No benchmark results found. Run run_windowed_batch() first.")
        return None, None

    if save_figs:
        with _batch_backend():
            for variant, entries in results_by_variant.items():
                cohort, _ = _cohorts(entries)
                if not cohort:
                    continue
                n_classes = len(cohort[0].get('desired_events') or DESIRED_EVENTS)
                save_group_figures(cohort, variant, n_classes, paths)

    return build_summary(results_by_variant, subject_meta or {},
                                   failures, params_dict, paths, write, protocol)



#%%
# ============================================================
# Status and batch driver
# ============================================================

def load_windowed_results(paths=None, label=None, params_dict=None):
    """Group results and per-subject meta previously written to Benchmark/<label>/."""
    paths = paths or project_paths(label=label, params_dict=params_dict)
    results_by_mode, subject_meta = {}, {}
    for mode in MODES:
        path = paths.metrics_group / GROUP_RESULTS_NAME.format(mode=mode)
        results_by_mode[mode] = load_group_results(path) if path.exists() else []
    for meta_file in sorted(paths.cache.glob('*_meta.json')):
        meta = json.loads(meta_file.read_text())
        subject = meta.get('subject')
        if not subject:
            continue
        entry = subject_meta.setdefault(subject, {})
        entry.setdefault('n_files', len(meta.get('files', [])))
        entry.setdefault('n_epochs', meta.get('n_epochs'))
        entry.setdefault('classes', list((meta.get('params') or {}).get('desired_events') or []))
        entry.setdefault('n_classes', len(entry['classes']) or None)
        entry.setdefault('n_channels', len(meta.get('ch_names') or []) or None)
    return results_by_mode, subject_meta


def windowed_status(paths=None, verbose=True, label=None, params_dict=None):
    """Per-subject progress: recordings, cached variants, metrics on disk."""
    paths = paths or project_paths(label=label, params_dict=params_dict)
    classes = _get_classes_initials((params_dict or default_params())['desired_events'])
    subjects = list_subjects(paths)
    rows = []
    for subject in subjects:
        row = {'subject': subject, 'n_files': len(subject_files(subject, paths))}
        # Two different things, and conflating them is what made these columns
        # useless: the epoch cache is keyed on EPOCH_VARIANTS ('<subj>_centered-epo.fif'),
        # while metrics are written one directory per MODE.
        for variant in EPOCH_VARIANTS:
            row[f'cached_{variant}'] = _cache_paths(subject, variant, paths).epochs.exists()
        for mode in MODES:
            metrics_dir = paths.metrics_individual / mode
            # class tag in the glob: a leftover file from another class set must not
            # make this subject look done
            row[f'metrics_{mode}'] = bool(
                list(metrics_dir.glob(f'{subject}_{classes}_*.json'))
            ) if metrics_dir.exists() else False
        rows.append(row)
    df = pd.DataFrame(rows)
    if verbose:
        print(f"Windowed root: {paths.out}   (label '{paths.label}')")
        print(df.to_string(index=False))
        todo = [r['subject'] for r in rows
                if not all(r[f'metrics_{m}'] for m in MODES)]
        print(f"\n{len(subjects) - len(todo)}/{len(subjects)} subject(s) complete."
              + (f" Outstanding: {todo}" if todo else " Nothing outstanding."))
    return df



def assert_cache_current(subjects=None, params_dict=None, paths=None, variant='uncentered'):
    """
    Read-only preflight: raise unless every subject's cached epochs exist and match
    ``params_dict`` - i.e. unless ``load_or_build_epochs`` would take the cache hit.

    ``load_or_build_epochs`` REBUILDS and OVERWRITES a stale cache silently, so a batch
    started with params that differ from the cache's (a filter method, a flag default)
    re-preprocesses the cohort and replaces the epochs every other analysis of the
    label reads. Run this first and nothing can.
    """
    paths = paths or project_paths(params_dict=params_dict)
    subjects = list_subjects(paths) if subjects is None else list(subjects)
    problems = {}
    for subject in subjects:
        cache = _cache_paths(subject, variant, paths)
        if not (cache.epochs.exists() and cache.meta.exists()):
            problems[subject] = 'no cached epochs'
            continue
        meta = json.loads(cache.meta.read_text())
        params = subject_params(subject, variant, params_dict, paths)
        cached_events = meta.get('params', {}).get('desired_events')
        probe = dict(params, desired_events=cached_events or params['desired_events'])
        said = io.StringIO()
        with redirect_stdout(said):
            stale = _check_meta(subject, meta, subject_files(subject, paths), probe)
        if stale:
            problems[subject] = said.getvalue().strip().replace(' - rebuilding', '')
    if problems:
        raise RuntimeError(f"{len(problems)} subject(s) would be (re)built from the "
                           f"recordings: {problems}")
    print(f"  cache current for all {len(subjects)} subject(s) ({paths.cache})")
    return True


def _existing_entry(subject, mode, paths, desired_events=None):
    """
    A previously saved entry for this subject/mode, if it matches the class set.

    Matching on the subject alone is not enough. Label-scoped directories already
    keep different class sets apart, but an entry can still be stale within a label
    (same classes, different filters or electrode group). Comparing the stored
    desired_events turns a silently-wrong reused number into a recompute.
    """
    path = paths.metrics_group / GROUP_RESULTS_NAME.format(mode=mode)
    if not path.exists():
        return None
    for entry in load_group_results(path):
        if entry.get('subject_name') != subject:
            continue
        stored = entry.get('desired_events')
        # Compare as SETS: the stored list comes from epochs.event_id, which MNE
        # orders alphabetically, while the requested list is in config order. Only
        # the membership identifies the class set; ordering affects nothing
        # downstream (the classifier derives classes_ from the labels it sees).
        if desired_events is not None and stored is not None                 and set(stored) != set(desired_events):
            print(f"  [{subject}/{mode}] saved result is for classes {sorted(stored)}, "
                  f"not {sorted(desired_events)} - recomputing")
            return None
        return entry
    return None



def run_windowed_batch(subjects=None, modes=MODES, force=False, skip_done=True,
                        save_figs=True, batch_backend='Agg', params_dict=None,
                        paths=None, seed=RANDOM_SEED,
                        balance_trigger_class=BALANCE_TRIGGER_CLASS, label=None,
                        task=None):
    """
    Benchmark every subject across the train/test centering matrix, then summarise.

    A failing subject is reported and skipped, never fatal. ``skip_done`` reuses a
    previously saved entry instead of recomputing, which both makes an interrupted
    run resumable and stops ``add_subject_to_group`` (which does not deduplicate)
    from double-weighting a subject.

    Note the whole matrix is computed per subject in one go, because all four modes
    share the same loaded epochs, the same balancing selection and the same folds -
    that sharing is what makes the delta_* columns exactly paired.

    ``task`` restricts every subject to one WINDOWED_TASKS entry (see
    run_subject_windowed); give it its own ``paths`` (pipeline_paths(..., task=task)).
    """
    paths = paths or project_paths(label=label, params_dict=params_dict)
    requested_events = (list(WINDOWED_TASKS[task]['classes']) if task else
                        list((params_dict or default_params())['desired_events']))
    print(f"output label: '{paths.label}'  ->  {paths.out.relative_to(paths.root)}")
    subjects = (list_subjects(paths) if subjects is None
                else [subjects] if isinstance(subjects, str) else list(subjects))
    modes = as_selection(modes, MODES, 'modes', 'windowed_batch')

    results_by_variant = {m: [] for m in modes}
    subject_meta, failures = {}, {}

    with _batch_backend(batch_backend):
        for i, subject in enumerate(subjects, 1):
            print(f"\n{'=' * 70}\n[{i}/{len(subjects)}] {subject}\n{'=' * 70}")
            try:
                pending = modes
                if skip_done and not force:
                    reused = {m: _existing_entry(subject, m, paths, requested_events)
                              for m in modes}
                    for mode, entry in reused.items():
                        if entry is not None:
                            print(f"  [{subject}/{mode}] reusing saved result "
                                  f"(skip_done=True)")
                            results_by_variant[mode].append(entry)
                            subject_meta.setdefault(
                                subject, _meta_from_cache(subject, entry, paths))
                    pending = [m for m, e in reused.items() if e is None]
                if not pending:
                    continue

                results = run_subject_windowed(
                    subject, pending, params_dict, paths, force, save_figs, seed,
                    balance_trigger_class, task=task)
                for mode, result in results.items():
                    add_subject_to_group(
                        results_by_variant[mode], subject, result['scores_windows'],
                        result['folds_confusion_matrices_per_window'], result['w_times'],
                        params_dict=result['params'],
                        save_dir=_variant_dir(paths.metrics_individual, mode))
                    meta = subject_meta.setdefault(subject, {})
                    meta.update({k: result[k] for k in
                                 ('n_files', 'n_epochs', 'n_epochs_before', 'n_channels',
                                  'dropped_bads',
                                  'classes', 'n_classes', 'counts_before', 'counts_after',
                                  'balanced')})
                    meta[f'runtime_s_{mode}'] = result['runtime_s']
            except Exception as err:
                # one failure takes the whole subject, since the modes share the
                # loaded epochs and folds
                for mode in modes:
                    failures[f'{subject}/{mode}'] = f'{type(err).__name__}: {err}'
                print(f"  !! FAILED [{subject}]: {type(err).__name__}: {err}")
            finally:
                plt.close('all')

    for mode, entries in results_by_variant.items():
        if not entries:
            continue
        name = GROUP_RESULTS_NAME.format(mode=mode)
        merged = _merge_group_results(entries, paths.metrics_group / name,
                                  load_group_results)
        if len(merged) > len(entries):
            print(f"  [{mode}] merged {len(entries)} from this run with "
                  f"{len(merged) - len(entries)} already on disk")
        results_by_variant[mode] = merged
        save_group_results(merged, paths.metrics_group, filename=name)
        # subjects carried in from disk have no meta from this run, so their summary
        # rows would come out blank; fill them from their cached epochs' metadata
        for entry in merged:
            name_ = entry.get('subject_name')
            if name_ and name_ not in subject_meta:
                subject_meta[name_] = _meta_from_cache(name_, entry, paths)

    # verify against disk rather than trusting in-memory state
    print(f"\n{'=' * 70}\nBatch: {len(subjects) - len({k.split('/')[0] for k in failures})}"
          f"/{len(subjects)} subject(s) without failures\n{'=' * 70}")
    print(f"{'subject':<10}" + ''.join(f"{m:>9}" for m in modes) + "   figures")
    for subject in subjects:
        cells = []
        for mode in modes:
            key = f'{subject}/{mode}'
            metrics_dir = paths.metrics_individual / mode
            ok = metrics_dir.exists() and bool(
                list(metrics_dir.glob(f'{subject}_*.json')))
            cells.append('FAIL' if key in failures else ('ok' if ok else '-'))
        n_figs = sum(len(list((paths.figures / subject / m).glob('*.png')))
                     for m in modes if (paths.figures / subject / m).exists())
        print(f"{subject:<10}" + ''.join(f"{c:>9}" for c in cells) + f"   {n_figs}")
    if failures:
        for key, err in failures.items():
            print(f"  {key}: {err}")
        rerun = sorted({k.split('/')[0] for k in failures})
        print(f"\nRerun the failures with run_windowed_batch({rerun}).")

    df, payload = summarize_windowed(results_by_variant, subject_meta, failures,
                                      params_dict, paths, save_figs)
    return {'results_by_variant': results_by_variant, 'subject_meta': subject_meta,
            'failures': failures, 'summary': df, 'payload': payload}



#%%
# ============================================================
# Real-time summary across pipelines
# ============================================================

LATENCY_RUNS = (1, 3)            # first correct window; first 3 in a row (0.75 s held)
LATENCY_PERMUTATIONS = 1000
PIPELINE_CONTRASTS = (('ts+FGDA+drct', 'ts+FGDA'), ('ts+FGDA+rct', 'ts+FGDA'),
                      ('ts+FGDA+drct', 'ts+FGDA+rct'), ('csp+lda+drct', 'ts+FGDA+drct'),
                      # held-out block only: what the warm-up buys over each train-only row
                      ('ts+FGDA+drct@K20', 'ts+FGDA'), ('ts+FGDA+drct@K20', 'ts+FGDA+drct'))
IDLE_EVAL_ONLY = (2.0, 5.0)      # Idle tasks: the only windows free of neighbouring epochs
# (null, what is tested) per time course. J = informedness, see TIME_CAVEATS.
TIME_MEASURES = (('bal_acc', 0.25), ('J_LH', 0.0), ('J_RH', 0.0), ('J_MH', 0.0),
                 ('J_FR', 0.0), ('J_MH_minus_hands', 0.0))
TIME_SUMMARY_NAME = 'windowed_time_summary.json'

# Pipelines never share a chart with the classes, whose colours are the first four
# categorical slots; each pipeline also has its own line style, so identity is never
# carried by colour alone.
# @K20 takes categorical slot 8 (red). Against the drct green its protan separation is
# Delta E 7.2 (OKLab x100), legal only with secondary encoding - which every chart here
# carries: its own dash pattern, a direct end label and a legend.
PIPELINE_STYLE = {'ts+FGDA': ('#52514e', '-'), 'ts+FGDA+rct': ('#4a3aa7', '--'),
                  'ts+FGDA+drct': ('#008300', ':'), 'csp+lda+drct': ('#e87ba4', '-.'),
                  'ts+FGDA+drct@K20': ('#e34948', (0, (6, 2, 1, 2)))}
# The pipeline differences, each its own colour and dash (never a pipeline's).
CONTRAST_STYLE = {'ts+FGDA+drct - ts+FGDA': ('#008300', '-'),
                  'ts+FGDA+rct - ts+FGDA': ('#4a3aa7', '--'),
                  'ts+FGDA+drct - ts+FGDA+rct': ('#e87ba4', ':'),
                  'csp+lda+drct - ts+FGDA+drct': ('#52514e', '-.'),
                  'ts+FGDA+drct@K20 - ts+FGDA': ('#e34948', (0, (6, 2, 1, 2))),
                  'ts+FGDA+drct@K20 - ts+FGDA+drct': ('#2a78d6', '--')}
IDLE_COLOR = '#6d6c68'           # the merged Idle class: a neutral, never a class hue


def _abbrev(cls):
    from .benchmark_core import ABBREV
    return ABBREV.get(cls, cls)


def _design(classes, task=None):
    """
    What a class set supports: its chance level, the curves to test, the vote period and
    whether latency and onsets mean anything. The 4-class set reproduces TIME_MEASURES.
    """
    abbrs = [_abbrev(c) for c in classes]
    k = len(classes)
    measures = [('bal_acc', 1.0 / k)]
    if k > 2:                     # binary: J_A = J_B = 2 * bal_acc - 1, nothing new to test
        measures += [(f'J_{a}', 0.0) for a in abbrs]
    if {'MH', 'LH', 'RH'} <= set(abbrs):
        measures.append(('J_MH_minus_hands', 0.0))
    idle = 'Idle' in classes
    # Rest as a class of its own (five-class): a Rest epoch's windows before win_len hold
    # the previous trial, so its latency would time the previous trial; none is computed.
    rest = REST_CLASS in classes
    return SimpleNamespace(k=k, chance=1.0 / k, abbrs=abbrs, measures=measures, idle=idle,
                           rest=rest, mh_hands={'MH', 'LH', 'RH'} <= set(abbrs),
                           vote_period=IDLE_EVAL_ONLY if idle else WS.FEEDBACK_PERIOD,
                           latency=not (idle or rest))

TIME_CAVEATS = [
    "Every test is across subjects: an exact sign-flip permutation t-test on the per-subject "
    "values (tfr_stats.exact_sign_flip_test). A time course is tmax-corrected across the "
    "windows of that ONE curve; nothing corrects across curves (pipelines, classes). Scalar "
    "pipeline contrasts are Holm-adjusted across the three contrasts of each metric.",
    "Per-class curves: recall is plotted, but INFORMEDNESS (J = recall - false-positive rate, "
    "one-vs-rest) is what is tested. A class's recall has a chance level equal to how often "
    "the classifier predicts that class; J's is 0 whatever that bias.",
    "Onset = end time of the first window after the cue whose tmax-corrected p < .05. The "
    "information may begin up to one window length earlier; the end time is when a live "
    "decoder could have used it. A significant window ending at or before the cue is a "
    "canary failure and is listed in onsets.csv.",
    "Vote = the majority over a trial's windows ending in (0, 5] s, a tie going to the tied "
    "class predicted most recently: one decision per trial, as a discrete command uses it.",
    "Latency = end time of the first window after the cue that is correct (run 1), or that "
    "completes 3 consecutive correct windows (run 3: 0.75 s held). Never-reached trials are "
    "censored and count as 5.25 s in means (a restricted mean). The null permutes the true "
    "labels across a subject's trials 1000 times, each trial keeping its own prediction "
    "sequence. A 4-class guesser is right within a few windows, so a raw latency means "
    "little; observed minus null is the quantity.",
]

TASK_CAVEATS = [
    "TASKS. Every task is a restriction of ONE 5-class cache (MiddleHand, FixatedRest, "
    "LeftHand, RightHand, Rest), so all tasks share identical epochs and a subject's tasks "
    "are paired. Chance is 1/K. In a binary task per-class informedness is redundant "
    "(J_A = J_B = 2 * balanced accuracy - 1), so only balanced accuracy is tested.",
    "csp+lda+drct uses a FIXED n_components - 4 for binary tasks, 8 for 3-class - the "
    "benchmark's modal inner-CV choices; the windowed path has no nested search.",
]

IDLE_CAVEATS = [
    "IDLE = FixatedRest + Rest, subsampled (one seeded permutation per subject, shared by "
    "MH_Idle, LH_Idle and RH_Idle) down to the imagery class's count.",
    # the rest applies to every task holding Rest epochs, collapsed ones included
    "Rest epochs are aligned to the Rest onset, which comes 5.0 s after the previous cue (the next cue 4.7-7.5 s "
    "later). So a Rest epoch's windows ending before 2 s hold the previous trial's imagery "
    "and its pre-onset windows are not a canary; imagery windows ending before ~1.5 s can "
    "contain samples from the preceding Rest epoch's training crop. Onsets, latency and the "
    "pre-cue canary are therefore NOT reported for Idle tasks; read the eval windows "
    "(end 2-5 s), which are free of that overlap, and the vote over windows ending in (2, 5].",
]

MASKED_IDLE_CAVEATS = [
    "REST WINDOWS MASKED. Rest epochs are aligned to the Rest onset, 5.0 s after the previous "
    "cue, so a Rest epoch's windows ending before win_len (2 s) hold the previous trial's "
    "imagery and those ending after the next cue hold the next trial. Those (window, trial) "
    "cells are left out of every per-window score and vote (bounds per trial from the cache's "
    "events: _window_bounds). Before 2 s the Idle class is therefore FixatedRest only, whose "
    "pre-cue windows hold the same rest interval as MiddleHand's: with nothing leaking, "
    "balanced accuracy there is 0.5 whatever the classifier's bias, so the pre-cue canary and "
    "onsets are reported. The Idle mix changes at 2 s, where the Rest trials enter; read the "
    "curve across that step with that in mind. MH windows ending before ~1.5 s can still "
    "contain samples of the preceding Rest epoch's training crop, which pushes MH and FR "
    "pre-cue windows alike toward Idle.",
]

COLLAPSED_IDLE_CAVEATS = [
    "LIVE-MATCHED IDLE (MH_FR_Rest): the model is trained THREE-class (MiddleHand, "
    "FixatedRest, Rest), Rest drawn down to the smaller of the MH and FR counts (in practice "
    "FR's), as the live decoder was; its FR and Rest predictions, and the FR and Rest trials, "
    "are then read as Idle. So Idle outnumbers MH (e.g. 60 vs 48) and balanced accuracy, not "
    "accuracy, is the measure. bal_acc_source is the model's own three-class balanced "
    "accuracy (chance 1/3); collapsed_recall_<class> is how often trials of that trained "
    "class came out as their collapsed class (FR and Rest -> Idle), so FR-vs-Rest confusions "
    "cost nothing. The Rest-onset alignment caveat below applies unchanged.",
]


REST_CLASS_CAVEATS = [
    "REST AS A CLASS (five-class). Rest epochs are aligned to the Rest onset, 5.0 s after "
    "the previous cue, so their windows ending before win_len (2 s) hold that trial's "
    "imagery and are left out of every score (_window_bounds). Before 2 s there is "
    "therefore no Rest class: balanced accuracy averages the other four, while the "
    "classifier can still predict Rest. Its null is then not 1/K but the mean, over the "
    "classes present, of how often each was predicted (windowed_stats.chance_by_window; "
    "exactly 1/K wherever every class is present) - the 'chance' column, which the "
    "balanced-accuracy tests use. Rest trials vote over their valid windows only (2 s "
    "on), and no latency is computed for this class set.",
]


def load_predictions(label, pipeline, mode='u2u', root=None, task=None, analysis=ANALYSIS):
    """
    ``{subject: arrays}`` from ``<analysis>/[<task>/]<pipeline>/Metrics/Predictions/``.

    A task with a ``collapse`` is scored on the collapsed labels: ``y_true``, ``pred`` and
    ``classes`` come back collapsed, and the model's own labels are kept as
    ``y_true_source`` / ``pred_source`` / ``classes_source``.

    A record saved with ``valid_end_lo/hi`` (see _window_bounds) also gets
    ``valid[window, trial]``, the windows that hold their own trial only - but only when
    the task has Rest epochs, the one class it can mask; older records get none.
    """
    folder = (pipeline_paths(label, pipeline, root, task, analysis).out
              / 'Metrics' / 'Predictions')
    collapse = WINDOWED_TASKS[task].get('collapse') if task else None
    out = {}
    for path in sorted(folder.glob(f'*_{mode}.npz')):
        with np.load(path, allow_pickle=False) as data:
            rec = {k: data[k] for k in data.files}
        if 'valid_end_lo' in rec and np.isfinite(rec['valid_end_lo']).any():
            rec['valid'] = WS.valid_mask(rec['w_times'], rec['valid_end_lo'],
                                         rec['valid_end_hi'])
        if collapse:
            rec = WS.collapse_record(rec, collapse)
        out[path.name[:-len(f'_{mode}.npz')]] = rec
    return out


def _subject_realtime(subject, pipeline, rec, n_perm, seed):
    """One subject x pipeline: the per-window rows, the scalar row, the latency curves."""
    classes = [str(c) for c in rec['classes']]
    design = _design(classes)
    y, pred, w = rec['y_true'].astype(str), rec['pred'].astype(str), rec['w_times']
    valid = rec.get('valid')           # None: every (window, trial) scored, as before
    wm = WS.window_metrics(y, pred, classes, valid=valid)
    chance = WS.chance_by_window(y, pred, classes, valid=valid)
    windows = []
    for i, t in enumerate(w):
        row = {'subject': subject, 'pipeline': pipeline, 'window_end': round(float(t), 4),
               'acc': wm['acc'][i], 'bal_acc': wm['bal_acc'][i], 'chance': chance[i]}
        for k, c in enumerate(classes):
            row[f'recall_{_abbrev(c)}'] = wm['recall'][i, k]
            row[f'J_{_abbrev(c)}'] = wm['informedness'][i, k]
        if design.mh_hands:
            row['J_MH_minus_hands'] = row['J_MH'] - (row['J_LH'] + row['J_RH']) / 2
        windows.append(row)

    in_eval = (w >= EVAL_WINDOW[0] - 1e-9) & (w <= EVAL_WINDOW[1] + 1e-9)
    # A collapsed task: what the trained classes did before collapsing, and how often each
    # source class came out as its collapsed class (FR -> Idle, Rest -> Idle).
    source = {}
    if 'y_true_source' in rec:
        ys, ps = rec['y_true_source'], rec['pred_source']
        source['bal_acc_source'] = WS.window_metrics(
            ys, ps, [str(c) for c in rec['classes_source']], valid=valid)['bal_acc']
        hit = pred == y[None, None, :]
        ok = np.ones(pred.shape[1:], dtype=bool) if valid is None else valid
        for c in (str(c) for c in rec['classes_source']):
            n = (ok[:, ys == c]).sum(axis=1) * pred.shape[0]
            hits = (hit[:, :, ys == c] & ok[None, :, ys == c]).sum(axis=(0, 2))
            source[f'collapsed_recall_{_abbrev(c)}'] = np.where(n > 0, hits / np.maximum(n, 1),
                                                                np.nan)
        for i, row in enumerate(windows):
            row.update({k: v[i] for k, v in source.items()})
    vm = WS.vote_metrics(y, pred, w, classes, period=design.vote_period, valid=valid)
    scalar = {'subject': subject, 'pipeline': pipeline, 'n_trials': len(y),
              'eval_acc': float(wm['acc'][in_eval].mean()),
              'eval_bal_acc': float(wm['bal_acc'][in_eval].mean()),
              'vote_acc': vm['acc'], 'vote_bal_acc': vm['bal_acc']}
    scalar.update({f'eval_{k}': float(np.nanmean(v[in_eval])) for k, v in source.items()})
    for k, c in enumerate(classes):
        scalar[f'vote_recall_{_abbrev(c)}'] = vm['recall'][k]
        scalar[f'vote_J_{_abbrev(c)}'] = vm['informedness'][k]
    if design.mh_hands:
        scalar['vote_J_MH_minus_hands'] = (scalar['vote_J_MH']
                                           - (scalar['vote_J_LH'] + scalar['vote_J_RH']) / 2)
    curves = []
    if not design.latency:
        return windows, scalar, curves

    grid = w[WS.feedback_windows(w)]
    cap = float(grid[-1] + (grid[1] - grid[0]))
    for run in LATENCY_RUNS:
        lat = WS.first_latency(pred == y[None, None, :], w, run)
        null = WS.latency_null(y, pred, w, run, n_perm, seed)
        scalar[f'lat{run}_mean'] = WS.capped_mean(lat, cap)
        scalar[f'lat{run}_null_mean'] = float(np.mean(np.minimum(null, cap)))
        scalar[f'lat{run}_reached'] = float(np.mean(np.isfinite(lat)))
        scalar[f'lat{run}_null_reached'] = float(np.mean(np.isfinite(null)))
        scalar[f'lat{run}_median'] = float(np.median(lat))
        scalar[f'lat{run}_null_median'] = float(np.median(np.median(null.reshape(n_perm, -1), axis=1)))
        for c in classes:
            rows = y == c
            scalar[f'lat{run}_mean_{_abbrev(c)}'] = WS.capped_mean(lat[:, rows], cap)
        if design.mh_hands:
            scalar[f'lat{run}_MH_minus_hands'] = (scalar[f'lat{run}_mean_MH'] - (
                scalar[f'lat{run}_mean_LH'] + scalar[f'lat{run}_mean_RH']) / 2)
        observed = WS.reached_curve(lat, grid)
        expected = (null[..., None] <= grid + 1e-9).mean(axis=(0, 1, 2))
        curves += [{'subject': subject, 'pipeline': pipeline, 'run': run,
                    'window_end': round(float(t), 4), 'reached': o, 'reached_null': e}
                   for t, o, e in zip(grid, observed, expected)]
    return windows, scalar, curves


def _time_tests(windows, pipelines, design=None):
    """Every time course against its null, tmax across the windows of each curve."""
    measures = design.measures if design is not None else TIME_MEASURES
    from .benchmark_core import describe
    from .tfr_stats import exact_sign_flip_test
    rows, onsets = [], []

    def one(curve, measure, M, null):
        # ``null``: a constant, or a subject x window frame aligned with M (the per-window
        # chance of balanced accuracy, WS.chance_by_window)
        X = M.to_numpy(dtype=float)
        N = (null.loc[M.index, M.columns].to_numpy(dtype=float)
             if isinstance(null, pd.DataFrame) else np.full(X.shape, float(null)))
        w_times = M.columns.to_numpy(dtype=float)
        res = exact_sign_flip_test(X - N)
        for j, t in enumerate(w_times):
            d = describe(X[:, j])
            rows.append({'curve': curve, 'measure': measure, 'window_end': t, 'n': d['n'],
                         'mean': d['mean'], 'ci95_low': d['ci95_low'],
                         'ci95_high': d['ci95_high'], 'null': float(N[:, j].mean()),
                         't': res.t[j],
                         'dz': res.dz[j], 'p_raw': res.p_raw[j], 'p_tmax': res.p_tmax[j]})
        after = w_times > 0
        peak = int(np.argmax(np.where(after, X.mean(axis=0), -np.inf)))
        row = {'curve': curve, 'measure': measure, 'n': len(X),
               'onset_s': WS.onset(res.p_tmax, w_times),
               'n_significant_windows': int((res.p_tmax < 0.05).sum()),
               'peak_mean': float(X.mean(axis=0)[peak]),
               'peak_at_s': float(w_times[peak]),
               'precue_significant': WS.precue_hits(res.p_tmax, w_times),
               'precue_mean': float(X[:, ~after].mean())}
        if design is not None and design.idle and not getattr(design, 'masked', False):
            # Rest epochs start 5.0 s after the previous cue: before 2 s their windows hold
            # that trial's imagery, so onset and canary would describe the overlap, not Idle.
            # A masked record (valid, from _window_bounds) leaves those windows out, and
            # then its onset and canary are read like any other task's.
            row.update({'onset_s': None, 'precue_significant': 'n/a (Idle: overlapping epochs)',
                        'onset_valid': False})
        onsets.append(row)

    def grid(pipeline, measure):
        sub = windows[windows['pipeline'] == pipeline]
        return sub.pivot(index='subject', columns='window_end', values=measure)

    for pipeline in pipelines:
        for measure, null in measures:
            if measure == 'bal_acc' and 'chance' in windows:
                null = grid(pipeline, 'chance')
            one(pipeline, measure, grid(pipeline, measure), null)
    for a, b in PIPELINE_CONTRASTS:
        if a in pipelines and b in pipelines:
            A, B = grid(a, 'bal_acc'), grid(b, 'bal_acc')
            common = A.index.intersection(B.index)
            one(f'{a} - {b}', 'bal_acc', A.loc[common] - B.loc[common], 0.0)
    return pd.DataFrame(rows), pd.DataFrame(onsets)


def _scalar_tests(scalars, pipelines, design=None):
    """Vote and latency against their nulls per pipeline; pipeline contrasts, Holm'd."""
    from .benchmark_core import describe, paired_summary
    from .tfr_stats import exact_sign_flip_test, holm_adjusted
    chance = design.chance if design is not None else 0.25
    mh_hands = design.mh_hands if design is not None else True
    latency = design.latency if design is not None else True

    def test(values, null=0.0):
        values = np.asarray(values, dtype=float)
        return float(exact_sign_flip_test((values - null)[:, None]).p_raw[0])

    against_null = []
    for pipeline in pipelines:
        s = scalars[scalars['pipeline'] == pipeline].set_index('subject')
        checks = [('vote_bal_acc', s['vote_bal_acc'], chance)]
        if mh_hands:
            checks.append(('vote_J_MH_minus_hands', s['vote_J_MH_minus_hands'], 0.0))
        for run in (LATENCY_RUNS if latency else ()):
            checks += [(f'lat{run}_mean - null', s[f'lat{run}_mean'] - s[f'lat{run}_null_mean'], 0.0),
                       (f'lat{run}_reached - null',
                        s[f'lat{run}_reached'] - s[f'lat{run}_null_reached'], 0.0)]
            if mh_hands:
                checks.append((f'lat{run}_MH_minus_hands', s[f'lat{run}_MH_minus_hands'], 0.0))
        for name, values, null in checks:
            d = describe(values)
            against_null.append({'pipeline': pipeline, 'quantity': name, 'null': null, **d,
                                 'k_above_null': int((values > null).sum()),
                                 'p': test(values, null)})

    contrasts = []
    metrics = ['eval_bal_acc', 'vote_bal_acc'] + [f'lat{r}_mean' for r in
                                                  (LATENCY_RUNS if latency else ())]
    for metric in metrics:
        block = []
        for a, b in PIPELINE_CONTRASTS:
            if a not in pipelines or b not in pipelines:
                continue
            A = scalars[scalars['pipeline'] == a].set_index('subject')[metric]
            B = scalars[scalars['pipeline'] == b].set_index('subject')[metric]
            delta = (A - B).dropna()
            block.append({'metric': metric, 'contrast': f'{a} - {b}',
                          **paired_summary(delta), 'p_signflip': test(delta)})
        for row, p_holm in zip(block, holm_adjusted([r['p_signflip'] for r in block])):
            row['p_holm'] = p_holm
        contrasts += block
    return pd.DataFrame(against_null), pd.DataFrame(contrasts)


def _task_outputs(paths, task, tag=None):
    """Where a task's group tables, figures and summary go (today's layout without a task).
    ``tag`` nests a second set of outputs from the same predictions one level further."""
    if not task and not tag:
        return paths
    parts = (['tasks', task] if task else []) + ([tag] if tag else [])
    out = SimpleNamespace(root=paths.root, out=paths.out.joinpath(*parts),
                          metrics_group=paths.metrics_group.joinpath(*parts),
                          figures=paths.figures.joinpath(*parts))
    for d in (out.out, out.metrics_group, out.figures):
        d.mkdir(parents=True, exist_ok=True)
    return out


def _subset_trials(rec, keep):
    """A predictions record restricted to the trials ``keep`` (boolean, one per trial)."""
    n = len(rec['y_true'])
    fixed = {'w_times', 'classes', 'classes_source'}
    return {k: (v[..., keep] if k not in fixed and isinstance(v, np.ndarray) and v.ndim
                and v.shape[-1] == n else v)
            for k, v in rec.items()}


def _match_trials(predictions, pipelines):
    """
    Every pipeline's record of a subject cut to the trials ALL of them scored, matched by
    ``trial_id`` - so a pipeline that scores fewer trials (a warm-up) is compared with
    the others on identical trials.
    """
    out = {p: {} for p in pipelines}
    subjects = set.intersection(*(set(predictions[p]) for p in pipelines))
    for subject in sorted(subjects):
        recs = {p: predictions[p][subject] for p in pipelines}
        if any('trial_id' not in r for r in recs.values()):
            raise ValueError(f"[{subject}] match_trials needs trial_id in every record")
        common = set.intersection(*(set(r['trial_id'].tolist()) for r in recs.values()))
        for p, r in recs.items():
            out[p][subject] = _subset_trials(r, np.isin(r['trial_id'], sorted(common)))
        ids = {tuple(out[p][subject]['trial_id'].tolist()) for p in pipelines}
        if len(ids) != 1:
            raise AssertionError(f"[{subject}] matched records disagree on trial order")
    return out


def summarize_windowed_time(label, pipelines=None, mode='u2u', n_perm=LATENCY_PERMUTATIONS,
                            seed=RANDOM_SEED, save_figs=True, root=None, task=None,
                            analysis=ANALYSIS, protocol=None, match_trials=False, tag=None):
    """
    The real-time summary across pipelines, from the stored per-trial predictions.

    ``task`` (a WINDOWED_TASKS key) reads ``Windowed/<task>/<pipeline>/`` and writes to
    ``Windowed/Metrics/Group/tasks/<task>/`` and ``Windowed/Figures/tasks/<task>/``; the
    chance level, the tested curves, the vote period and latency follow the task's classes
    (``_design``). Without a task the 4-class layout and tables are exactly as before.

    Writes ``Analysis/<label>/Windowed/Metrics/Group/``:
        per_subject_windows.csv   subject x pipeline x window: acc, bal_acc, recall, J
        per_subject_scalars.csv   eval-window, vote and latency numbers per subject
        latency_curves.csv        fraction of trials reached by t, observed and null
        time_resolved.csv         group mean, CI, p_raw, p_tmax per curve and window
        onsets.csv                first significant window per curve, canary hits
        realtime_vs_null.csv      vote and latency against their nulls
        pipeline_contrasts.csv    paired pipeline differences, Holm across contrasts
    plus ``Windowed/windowed_time_summary.json`` and the figures in ``Windowed/Figures/``.

    ``analysis`` names the tree read and written (``ANALYSIS``, the 2 s windows, by default;
    e.g. ``'Windowed_1s'`` for a 1 s run) - see ``project_paths``.

    ``protocol`` ({'name', 'caveats', 'cv'}): the split was not random within-session folds;
    its caveats replace theirs. ``match_trials`` cuts every pipeline to the trials all of
    them scored (by trial_id), and ``tag`` writes that second set of outputs to its own
    subfolder (``.../Metrics/Group/[tasks/<task>/]<tag>/``).
    """
    pipelines = [p for p in (pipelines or PIPELINES)]
    paths = _task_outputs(project_paths(root=root, label=label, analysis=analysis), task, tag)
    predictions = {p: load_predictions(label, p, mode, root, task, analysis) for p in pipelines}
    pipelines = [p for p in pipelines if predictions[p]]
    if match_trials:
        predictions = _match_trials(predictions, pipelines)
    subjects = sorted(set.intersection(*(set(predictions[p]) for p in pipelines)))
    first = predictions[pipelines[0]][subjects[0]]
    design = _design([str(c) for c in first['classes']], task)
    masked = {'valid' in predictions[p][s] for p in pipelines for s in subjects}
    if len(masked) != 1:
        raise ValueError("some subjects' predictions carry window bounds and some do not; "
                         "rerun the task so they are scored alike")
    design.masked = masked.pop()
    # where the Rest trials enter the curves (win_len): drawn as a marker
    design.rest_from = (float(first['valid_end_lo'][np.isfinite(first['valid_end_lo'])].min())
                        if design.masked else None)
    classes_seen = {tuple(str(c) for c in predictions[p][s]['classes'])
                    for p in pipelines for s in subjects}
    if len(classes_seen) != 1:
        raise ValueError(f"subjects disagree on the class set: {classes_seen}")
    missing = {p: sorted(set(predictions[p]) - set(subjects)) for p in pipelines}
    print(f"  {len(subjects)} subject(s) with predictions for all of {pipelines}"
          + (f"; left out: {missing}" if any(missing.values()) else ''))

    window_rows, scalar_rows, curve_rows = [], [], []
    for pipeline in pipelines:
        for subject in subjects:
            w, s, c = _subject_realtime(subject, pipeline, predictions[pipeline][subject],
                                        n_perm, seed)
            window_rows += w
            scalar_rows.append(s)
            curve_rows += c
    windows, scalars = pd.DataFrame(window_rows), pd.DataFrame(scalar_rows)
    curves = pd.DataFrame(curve_rows)
    time_resolved, onsets = _time_tests(windows, pipelines, design)
    vs_null, contrasts = _scalar_tests(scalars, pipelines, design)

    out = paths.metrics_group
    for name, frame in (('per_subject_windows', windows), ('per_subject_scalars', scalars),
                        ('latency_curves', curves), ('time_resolved', time_resolved),
                        ('onsets', onsets), ('realtime_vs_null', vs_null),
                        ('pipeline_contrasts', contrasts)):
        frame.to_csv(out / f'{name}.csv', index=False)
        print(f"  saved {(out / f'{name}.csv').relative_to(paths.root)}")

    recorded = {}
    for pipeline in pipelines:
        summary = pipeline_paths(label, pipeline, root, task, analysis).out / SUMMARY_JSON_NAME
        if summary.exists():
            recorded[pipeline] = json.loads(summary.read_text()).get('run', {})
    caveats = _protocol_caveats(CAVEATS[-4:], protocol) + TIME_CAVEATS
    collapsed = 'classes_source' in first
    if task:
        idle = (IDLE_CAVEATS[1:] if collapsed else IDLE_CAVEATS) if design.idle else []
        if design.idle and design.masked:
            idle = idle[:-1] + MASKED_IDLE_CAVEATS    # replaces the unmasked alignment caveat
        caveats = caveats + TASK_CAVEATS + (COLLAPSED_IDLE_CAVEATS if collapsed else []) + idle
    if design.rest:
        caveats = caveats + REST_CLASS_CAVEATS
    if match_trials:
        caveats = caveats + [
            "MATCHED TRIALS. Every pipeline here is scored on the same trials: those all of "
            "them scored, matched by trial_id. A pipeline that holds trials out of scoring "
            "(a warm-up) sets the set, so these numbers differ from that pipeline's "
            "unmatched tables."]
    payload = {'label': label, 'mode': mode, 'pipelines': pipelines, 'subjects': subjects,
               **({'protocol': protocol['name'], 'cv': protocol['cv']} if protocol else {}),
               **({'matched_trials': True} if match_trials else {}),
               'task': task, 'classes': [str(c) for c in first['classes']],
               **({'classes_trained': [str(c) for c in first['classes_source']]}
                  if collapsed else {}),
               **({'analysis': analysis} if analysis != ANALYSIS else {}),
               'chance': design.chance, 'vote_period': list(design.vote_period),
               'rest_windows_masked': design.masked,
               'eval_window': list(EVAL_WINDOW), 'latency_runs': list(LATENCY_RUNS),
               'latency_permutations': n_perm, 'seed': seed,
               'runs': recorded,
               'onsets': onsets.to_dict('records'),
               'caveats': caveats}
    (paths.out / TIME_SUMMARY_NAME).write_text(json.dumps(payload, indent=1, default=str))
    print(f"  saved {(paths.out / TIME_SUMMARY_NAME).relative_to(paths.root)}")

    if save_figs:
        with _batch_backend():
            save_time_figures(windows, scalars, curves, time_resolved, onsets, pipelines, paths,
                              design)
    return {'windows': windows, 'scalars': scalars, 'curves': curves,
            'time_resolved': time_resolved, 'onsets': onsets, 'vs_null': vs_null,
            'contrasts': contrasts}


EARLY_WINDOWS = (0.0, 1.5)       # window END times: the first 1.5 s after the cue


def _short_label(label):
    """'MH_FR_LH_RH_fcz_interp_causal_ica80' -> 'causal_ica80', for tables and titles."""
    return label.replace('MH_FR_LH_RH_fcz_interp_', '').replace('MH_FR_LH_RH_fcz_interp', 'fir')


def _short_name(label, analysis=ANALYSIS):
    """``_short_label``, plus the analysis tree when it is not the default 2 s one:
    ('..._causal_ica90', 'Windowed_1s') -> 'causal_ica90_1s'. Keeps today's names for the
    default, and gives two runs of ONE label distinct column names and file tags."""
    name = _short_label(label)
    if analysis == ANALYSIS:
        return name
    return f"{name}_{analysis.replace(ANALYSIS + '_', '', 1)}"


def compare_windowed_labels(label_a, label_b, pipelines=None, root=None, save_figs=True,
                            task=None, analysis_a=ANALYSIS, analysis_b=ANALYSIS):
    """
    Label b minus label a, paired within subject, for every pipeline both labels ran -
    two preprocessings of the SAME trials (e.g. without and with ICA).

    Reads each label's ``summarize_windowed_time`` tables and writes, to label b's
    ``Windowed/Metrics/Group/``, files prefixed ``vs_<short a>_``:
        time.csv     per pipeline x measure x window: both means, the difference, its
                     95% t-interval, p_raw and p_tmax (exact sign-flip, tmax across the
                     windows of that one curve)
        curves.csv   per pipeline x measure: both onsets, the windows where the
                     difference is significant, and the early-window difference
        scalars.csv  paired differences of the per-subject summaries (eval window, early
                     window, vote, latency): paired_summary plus a sign-flip p
    and one figure to ``Windowed/Figures/``.

    ``analysis_a`` / ``analysis_b`` name each side's tree, so one label's 2 s and 1 s runs can
    be compared (``analysis_b='Windowed_1s'``): the output goes to side b's tree. Windows are
    matched by END time - the same decision time - and only end times present on both sides
    are compared.
    """
    from .benchmark_core import describe, paired_summary
    from .tfr_stats import exact_sign_flip_test
    pa = _task_outputs(project_paths(root=root, label=label_a, analysis=analysis_a), task)
    pb = _task_outputs(project_paths(root=root, label=label_b, analysis=analysis_b), task)
    a_name, b_name = _short_name(label_a, analysis_a), _short_name(label_b, analysis_b)
    if a_name == b_name:
        raise ValueError(f'both sides are {a_name!r}: nothing to compare')
    tag = f'vs_{a_name}'
    wa = pd.read_csv(pa.metrics_group / 'per_subject_windows.csv')
    wb = pd.read_csv(pb.metrics_group / 'per_subject_windows.csv')
    sa = pd.read_csv(pa.metrics_group / 'per_subject_scalars.csv')
    sb = pd.read_csv(pb.metrics_group / 'per_subject_scalars.csv')
    oa = pd.read_csv(pa.metrics_group / 'onsets.csv')
    ob = pd.read_csv(pb.metrics_group / 'onsets.csv')
    pipelines = [p for p in (pipelines or PIPELINES)
                 if p in set(wa['pipeline']) and p in set(wb['pipeline'])]

    def grid(frame, pipeline, measure):
        sub = frame[frame['pipeline'] == pipeline]
        return sub.pivot(index='subject', columns='window_end', values=measure)

    def onset_of(frame, pipeline, measure):
        row = frame[(frame['curve'] == pipeline) & (frame['measure'] == measure)]
        return float(row['onset_s'].iloc[0]) if len(row) and row['onset_s'].notna().iloc[0] else None

    time_rows, curve_rows, early = [], [], {}
    for pipeline in pipelines:
        tested = set(ob.loc[ob['curve'] == pipeline, 'measure'])
        for measure in [m for m in list(dict(TIME_MEASURES)) + sorted(tested)
                        if m in tested and m in wa.columns and m in wb.columns]:
            if (pipeline, measure) in early:
                continue
            A, B = grid(wa, pipeline, measure), grid(wb, pipeline, measure)
            common = A.index.intersection(B.index)
            ends = A.columns.intersection(B.columns)      # same decision times only
            A, B = A.loc[common, ends], B.loc[common, ends]
            D = (B - A).to_numpy(dtype=float)
            w_times = A.columns.to_numpy(dtype=float)
            res = exact_sign_flip_test(D)
            for j, t in enumerate(w_times):
                d = describe(D[:, j])
                time_rows.append({'pipeline': pipeline, 'measure': measure, 'window_end': t,
                                  'n': d['n'], f'mean_{a_name}': float(A.iloc[:, j].mean()),
                                  f'mean_{b_name}': float(B.iloc[:, j].mean()),
                                  'delta': d['mean'], 'ci95_low': d['ci95_low'],
                                  'ci95_high': d['ci95_high'], 'dz': res.dz[j],
                                  'p_raw': res.p_raw[j], 'p_tmax': res.p_tmax[j]})
            in_early = (w_times > EARLY_WINDOWS[0] + 1e-9) & (w_times <= EARLY_WINDOWS[1] + 1e-9)
            early[(pipeline, measure)] = pd.Series(D[:, in_early].mean(axis=1), index=common)
            sig = w_times[res.p_tmax < 0.05]
            curve_rows.append({'pipeline': pipeline, 'measure': measure, 'n': len(common),
                               f'onset_{a_name}': onset_of(oa, pipeline, measure),
                               f'onset_{b_name}': onset_of(ob, pipeline, measure),
                               'n_windows_delta_significant': int(len(sig)),
                               'delta_significant_windows': [float(t) for t in sig],
                               'early_delta_mean': float(early[(pipeline, measure)].mean()),
                               f'precue_mean_{a_name}': float(A.loc[:, w_times <= 0].to_numpy().mean()),
                               f'precue_mean_{b_name}': float(B.loc[:, w_times <= 0].to_numpy().mean())})

    def flip(values):
        return float(exact_sign_flip_test(np.asarray(values, dtype=float)[:, None]).p_raw[0])

    scalar_rows = []
    for pipeline in pipelines:
        A = sa[sa['pipeline'] == pipeline].set_index('subject')
        B = sb[sb['pipeline'] == pipeline].set_index('subject')
        for metric in [m for m in ('eval_bal_acc', 'vote_bal_acc', 'lat1_mean', 'lat3_mean')
                       if m in A.columns and m in B.columns]:
            delta = (B[metric] - A[metric]).dropna()
            scalar_rows.append({'pipeline': pipeline, 'metric': metric,
                                f'mean_{a_name}': float(A[metric].mean()),
                                f'mean_{b_name}': float(B[metric].mean()),
                                **paired_summary(delta), 'p_signflip': flip(delta)})
        for measure in [m for m in ('bal_acc', 'J_LH', 'J_RH', 'J_MH', 'J_FR')
                        if (pipeline, m) in early]:
            delta = early[(pipeline, measure)]
            scalar_rows.append({'pipeline': pipeline, 'metric': f'early_{measure}',
                                **paired_summary(delta), 'p_signflip': flip(delta)})

    times, curves, scalars = (pd.DataFrame(time_rows), pd.DataFrame(curve_rows),
                              pd.DataFrame(scalar_rows))
    out = pb.metrics_group
    for name, frame in (('time', times), ('curves', curves), ('scalars', scalars)):
        frame.to_csv(out / f'{tag}_{name}.csv', index=False)
        print(f"  saved {(out / f'{tag}_{name}.csv').relative_to(pb.root)}")
    if save_figs:
        with _batch_backend():
            k = sum(1 for c in wb.columns if c.startswith('recall_'))
            _save_comparison_figure(times, pipelines, a_name, b_name, pb,
                                    pb.figures / f'windowed_{tag}.png', chance=1.0 / k)
    return {'time': times, 'curves': curves, 'scalars': scalars}


TASK_CONTRASTS = (
    ('MH_RH', ('RH_LH',)),                # is MH as distinct from a hand as the hands are
    ('MH_LH', ('RH_LH',)),                # from each other?
    ('MH_FR', ('LH_FR', 'RH_FR')),        # does MH separate from rest as well as the hands?
    ('MH_Idle', ('LH_Idle', 'RH_Idle')),  # ... and from Idle (FixatedRest + Rest)?
)


def compare_windowed_tasks(label, pipeline, root=None, save_figs=True):
    """
    Across tasks, for one label and one pipeline: each MH task minus the mean of its
    reference tasks (TASK_CONTRASTS), paired within subject.

    Balanced accuracy by window, exact sign-flip with tmax across windows - restricted to
    the windows ending 2-5 s for the Idle contrast, the only ones free of overlapping
    epochs - and the eval-window and vote differences (paired_summary + sign-flip). Also a
    table of every task's balanced-accuracy onset, peak, eval-window and vote means.
    Writes ``Windowed/Metrics/Group/tasks/compare_tasks_<pipeline>_*.csv`` and a figure.
    """
    from .benchmark_core import describe, paired_summary
    from .tfr_stats import exact_sign_flip_test
    base = project_paths(root=root, label=label)
    grids, scalars, overview = {}, {}, []
    for task in WINDOWED_TASKS:
        group = _task_outputs(base, task).metrics_group
        if not (group / 'per_subject_windows.csv').exists():
            continue
        w = pd.read_csv(group / 'per_subject_windows.csv')
        w = w[w['pipeline'] == pipeline]
        if w.empty:
            continue
        grids[task] = w.pivot(index='subject', columns='window_end', values='bal_acc')
        s = pd.read_csv(group / 'per_subject_scalars.csv')
        scalars[task] = s[s['pipeline'] == pipeline].set_index('subject')
        o = pd.read_csv(group / 'onsets.csv')
        o = o[(o['curve'] == pipeline) & (o['measure'] == 'bal_acc')]
        k = len(WINDOWED_TASKS[task]['classes'])
        overview.append({'task': task, 'chance': 1.0 / k, 'n': len(scalars[task]),
                         'onset_s': (o['onset_s'].iloc[0] if len(o) else None),
                         'peak_mean': (o['peak_mean'].iloc[0] if len(o) else None),
                         'peak_at_s': (o['peak_at_s'].iloc[0] if len(o) else None),
                         'eval_bal_acc': float(scalars[task]['eval_bal_acc'].mean()),
                         'vote_bal_acc': float(scalars[task]['vote_bal_acc'].mean()),
                         'idle_task': is_idle_task(task)})

    def flip(values):
        return float(exact_sign_flip_test(np.asarray(values, dtype=float)[:, None]).p_raw[0])

    time_rows, summary_rows, plotted = [], [], []
    for task, refs in TASK_CONTRASTS:
        if task not in grids or any(r not in grids for r in refs):
            continue
        name = f"{task} - mean({', '.join(refs)})"
        subjects = grids[task].index
        for r in refs:
            subjects = subjects.intersection(grids[r].index)
        ref_mean = sum(grids[r].loc[subjects] for r in refs) / len(refs)
        D = grids[task].loc[subjects] - ref_mean
        if is_idle_task(task):
            keep = [c for c in D.columns if IDLE_EVAL_ONLY[0] - 1e-9 <= c <= IDLE_EVAL_ONLY[1] + 1e-9]
            D, ref_mean = D[keep], ref_mean[keep]
        res = exact_sign_flip_test(D.to_numpy(dtype=float))
        w_times = D.columns.to_numpy(dtype=float)
        for j, t in enumerate(w_times):
            d = describe(D.iloc[:, j])
            time_rows.append({'contrast': name, 'window_end': t, 'n': d['n'],
                              'mean_task': float(grids[task].loc[subjects, t].mean()),
                              'mean_reference': float(ref_mean.iloc[:, j].mean()),
                              'delta': d['mean'], 'ci95_low': d['ci95_low'],
                              'ci95_high': d['ci95_high'], 'dz': res.dz[j],
                              'p_raw': res.p_raw[j], 'p_tmax': res.p_tmax[j]})
        for metric in ('eval_bal_acc', 'vote_bal_acc'):
            ref = sum(scalars[r].loc[subjects, metric] for r in refs) / len(refs)
            delta = (scalars[task].loc[subjects, metric] - ref).dropna()
            summary_rows.append({'contrast': name, 'metric': metric,
                                 'mean_task': float(scalars[task].loc[subjects, metric].mean()),
                                 'mean_reference': float(ref.mean()),
                                 **paired_summary(delta), 'p_signflip': flip(delta),
                                 'significant_windows': [float(t) for t in
                                                         w_times[res.p_tmax < 0.05]]})
        plotted.append((name, task, refs))

    times, summary = pd.DataFrame(time_rows), pd.DataFrame(summary_rows)
    overview = pd.DataFrame(overview)
    out = base.metrics_group / 'tasks'
    out.mkdir(parents=True, exist_ok=True)
    safe = pipeline.replace('+', '_')
    for name, frame in (('time', times), ('summary', summary), ('overview', overview)):
        frame.to_csv(out / f'compare_tasks_{safe}_{name}.csv', index=False)
        print(f"  saved {(out / f'compare_tasks_{safe}_{name}.csv').relative_to(base.root)}")
    if save_figs and plotted:
        with _batch_backend():
            _save_task_contrast_figure(grids, times, plotted, pipeline, base,
                                       base.figures / 'tasks' / f'compare_tasks_{safe}.png')
    return {'time': times, 'summary': summary, 'overview': overview}


def save_task_confusions(label, pipelines=None, tasks=None, mode='u2u', root=None):
    """
    Group confusion matrices for every task, from the stored per-trial predictions.

    Two per task x pipeline, both mean-of-subjects over ROW-NORMALISED matrices
    (benchmark_core.group_cm, so every subject and every class weighs the same):
        eval   each subject's counts pooled over the eval windows (ending 2-5 s - also
               the only Idle windows free of overlapping epochs) and both CV repeats
        vote   each subject's per-trial votes (the task's vote period), both repeats
    Writes ``Windowed/Metrics/Group/tasks/confusion_tasks.csv`` (mean, sd per cell) and
    ``Windowed/Figures/tasks/confusion_tasks.png``.
    """
    from .benchmark_core import confusion_counts, group_cm
    base = project_paths(root=root, label=label)
    pipelines = list(pipelines or ('ts+FGDA+drct', 'csp+lda+drct'))
    tasks = [t for t in (tasks or WINDOWED_TASKS)]
    rows, panels = [], {}
    for task in tasks:
        for pipeline in pipelines:
            predictions = load_predictions(label, pipeline, mode, root, task)
            if not predictions:
                continue
            per_kind = {'eval': [], 'vote': []}
            classes = None
            for rec in predictions.values():
                classes = [str(c) for c in rec['classes']]
                design = _design(classes, task)
                y, pred, w = rec['y_true'].astype(str), rec['pred'].astype(str), rec['w_times']
                in_eval = (w >= EVAL_WINDOW[0] - 1e-9) & (w <= EVAL_WINDOW[1] + 1e-9)
                ok = rec.get('valid', np.ones(pred.shape[1:], dtype=bool))
                per_kind['eval'].append(sum(confusion_counts(y[ok[j]], pred[r, j][ok[j]], classes)
                                            for r in range(pred.shape[0])
                                            for j in np.flatnonzero(in_eval)))
                votes = WS.vote_metrics(y, pred, w, classes, period=design.vote_period,
                                        valid=rec.get('valid'))['votes']
                voted = votes[0] != ''
                per_kind['vote'].append(sum(confusion_counts(y[voted], votes[r][voted], classes)
                                            for r in range(len(votes))))
            for kind, cms in per_kind.items():
                mean, sd = group_cm(cms)
                panels[(task, pipeline, kind)] = (classes, mean, sd, len(cms))
                for i, t in enumerate(classes):
                    for j, p in enumerate(classes):
                        rows.append({'task': task, 'pipeline': pipeline, 'kind': kind,
                                     'true': t, 'predicted': p, 'mean': mean[i, j],
                                     'sd': sd[i, j], 'n_subjects': len(cms)})
    table = pd.DataFrame(rows)
    out = base.metrics_group / 'tasks'
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'confusion_tasks.csv', index=False)
    print(f"  saved {(out / 'confusion_tasks.csv').relative_to(base.root)}")
    with _batch_backend():
        _save_confusion_grid(panels, tasks, pipelines, label, base,
                             base.figures / 'tasks' / 'confusion_tasks.png')
    return table


def _save_confusion_grid(panels, tasks, pipelines, label, paths, path):
    from .analysis_common import _savefig
    from .benchmark import _INK, _SEQUENTIAL, _figure, _heatmap
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [(p, k) for p in pipelines for k in ('eval', 'vote')]
    tasks = [t for t in tasks if any((t, p, k) in panels for p, k in columns)]
    fig, axes = _figure(len(tasks), len(columns), figsize=(2.9 * len(columns), 2.35 * len(tasks)),
                        squeeze=False)
    norm = plt.Normalize(0.0, 1.0)
    for i, task in enumerate(tasks):
        for j, (pipeline, kind) in enumerate(columns):
            ax = axes[i, j]
            if (task, pipeline, kind) not in panels:
                ax.axis('off')
                continue
            classes, mean, sd, n = panels[(task, pipeline, kind)]
            names = [_abbrev(c) for c in classes]
            _heatmap(ax, mean, names, names, _SEQUENTIAL, norm,
                     annotations=[[f'±{v:.2f}' for v in row] for row in sd])
            what = 'eval windows (end 2-5 s)' if kind == 'eval' else 'trial vote'
            ax.set_title(f'{task}  |  {pipeline}\n{what}, n={n}', fontsize=8, color=_INK)
            if j == 0:
                ax.set_ylabel('true', fontsize=8)
            if i == len(tasks) - 1:
                ax.set_xlabel('predicted', fontsize=8)
    fig.suptitle(f'Windowed task confusion matrices - {_short_label(label)}\nmean of subjects '
                 f'of row-normalised matrices (± between-subject SD); rows = true class',
                 fontsize=10, color=_INK)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    _savefig(fig, path, paths)
    plt.close(fig)


def _save_task_contrast_figure(grids, times, plotted, pipeline, paths, path):
    """Per contrast: the task's and its references' balanced accuracy, then the difference."""
    from .analysis_common import _savefig
    from .benchmark import _INK, _INK_2, _MUTED, _figure
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = _figure(len(plotted), 2, figsize=(11, 3.2 * len(plotted)), squeeze=False)
    for i, (name, task, refs) in enumerate(plotted):
        ax = axes[i, 0]
        g = grids[task].mean()
        ax.plot(g.index, g.values, color=_INK, linewidth=2, label=task, zorder=3)
        for r, style in zip(refs, ('--', ':')):
            gr = grids[r].mean()
            ax.plot(gr.index, gr.values, color=_MUTED, linewidth=1.8, linestyle=style, label=r,
                    zorder=2)
        chance = 1.0 / len(WINDOWED_TASKS[task]['classes'])
        _time_axes(ax, 'balanced accuracy', chance=chance)
        ax.legend(fontsize=7.5, frameon=False, loc='upper left')
        ax.set_title(f'{task} vs {", ".join(refs)}  |  {pipeline}', fontsize=9, color=_INK)
        ax = axes[i, 1]
        c = times[times['contrast'] == name].sort_values('window_end')
        ax.fill_between(c['window_end'], c['ci95_low'], c['ci95_high'], color=_INK, alpha=0.10,
                        linewidth=0)
        ax.plot(c['window_end'], c['delta'], color=_INK, linewidth=2)
        _sig_bar(ax, c['window_end'].to_numpy(), c['p_tmax'].to_numpy(),
                 float(c['ci95_low'].min()) - 0.02, _INK)
        _time_axes(ax, 'difference', chance=0.0)
        ax.set_xlim(float(grids[task].columns.min()) - 0.2, float(grids[task].columns.max()) + 0.2)
        ax.set_title(name + ('  (Idle: windows ending 2-5 s only)' if is_idle_task(task) else '')
                     + '\nbars: tmax-corrected p < .05', fontsize=9, color=_INK)
        for a in axes[i]:
            a.set_xlabel('window end time (s from onset)' if i == len(plotted) - 1 else '',
                         fontsize=8, color=_INK_2)
    fig.tight_layout()
    _savefig(fig, path, paths)
    plt.close(fig)


def _save_comparison_figure(times, pipelines, a_name, b_name, paths, path, chance=0.25):
    """Balanced accuracy and each class's informedness by window, both labels overlaid,
    with bars where the paired difference is tmax-significant."""
    from .analysis_common import _savefig
    from .benchmark import _INK, _INK_2, _figure
    from .block_analysis import CLASS_COLORS
    colors = {**CLASS_COLORS, 'Idle': IDLE_COLOR}
    present = set(times['measure'])
    measures = [('bal_acc', 'balanced accuracy', _INK)] + [
        (f'J_{c}', f'J {c}', colors.get(c, _INK)) for c in ('LH', 'RH', 'MH', 'FR', 'Idle')
        if f'J_{c}' in present]
    fig, axes = _figure(len(pipelines), len(measures),
                        figsize=(3.6 * len(measures), 3.3 * len(pipelines)), squeeze=False)
    for i, pipeline in enumerate(pipelines):
        for j, (measure, title, color) in enumerate(measures):
            ax = axes[i, j]
            c = times[(times['pipeline'] == pipeline) & (times['measure'] == measure)]
            ax.plot(c['window_end'], c[f'mean_{a_name}'], color='#898781', linewidth=1.8,
                    label=a_name, zorder=3)
            ax.plot(c['window_end'], c[f'mean_{b_name}'], color=color, linewidth=2,
                    linestyle='--', label=b_name, zorder=4)
            _time_axes(ax, pipeline if j == 0 else '',
                       chance=chance if measure == 'bal_acc' else 0.0)
            lo = float(min(c[f'mean_{a_name}'].min(), c[f'mean_{b_name}'].min()))
            _sig_bar(ax, c['window_end'].to_numpy(), c['p_tmax'].to_numpy(), lo - 0.03, color)
            ax.set_title(title, fontsize=9, color=_INK)
            ax.set_xlabel('window end (s)' if i == len(pipelines) - 1 else '', fontsize=8,
                          color=_INK_2)
            if i == 0 and j == 0:
                ax.legend(fontsize=7.5, frameon=False, loc='upper left')
    fig.suptitle(f'{b_name} (dashed) vs {a_name} (grey), mean of subjects  |  bars: paired '
                 f'difference, tmax-corrected p < .05  |  grey band: eval windows',
                 fontsize=9.5, color=_INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _savefig(fig, path, paths)
    plt.close(fig)


def _sig_bar(ax, w_times, p_tmax, y, color, style='-'):
    """A short horizontal stroke under every window with tmax-corrected p < .05."""
    step = float(np.median(np.diff(w_times)))
    for t, p in zip(w_times, p_tmax):
        if p < 0.05:
            ax.plot([t - step / 2, t + step / 2], [y, y], color=color, linewidth=3,
                    linestyle='-', solid_capstyle='butt', zorder=4)


def _time_axes(ax, ylabel, chance=None):
    from .benchmark import _INK_2, _MUTED, _NEUTRAL, _tidy
    ax.axvspan(EVAL_WINDOW[0], EVAL_WINDOW[1], color=_NEUTRAL, zorder=0)
    ax.axvline(0, color=_MUTED, linewidth=1, zorder=1)
    if chance is not None:
        ax.axhline(chance, color=_MUTED, linestyle='--', linewidth=1, zorder=1)
    ax.set_xlabel('window end time (s from cue)', fontsize=9, color=_INK_2)
    ax.set_ylabel(ylabel, fontsize=9, color=_INK_2)
    _tidy(ax)


def _end_labels(ax, ends, x_pad=0.12, fontsize=8):
    """Direct labels at the right end of each line, pushed apart so none overlap.
    Call after the y-limits are final: the minimum gap is a fraction of that span."""
    from .benchmark import _INK
    from .block_analysis import _spread
    if not ends:
        return
    lo, hi = ax.get_ylim()
    ys = _spread([y for _, y, _ in ends], gap=0.05 * (hi - lo))
    for (x, _, text), y in zip(ends, ys):
        ax.text(x + x_pad, y, text, color=_INK, fontsize=fontsize, va='center')


def _curve(time_resolved, curve, measure):
    return (time_resolved[(time_resolved['curve'] == curve) & (time_resolved['measure'] == measure)]
            .sort_values('window_end'))


_K_NAMES = {2: 'binary', 3: 'three-class', 4: 'four-class', 5: 'five-class'}


def _idle_eval_only(frame):
    """The rows of windows ending in IDLE_EVAL_ONLY: all an Idle task can show."""
    t = frame['window_end']
    return frame[(t >= IDLE_EVAL_ONLY[0] - 1e-9) & (t <= IDLE_EVAL_ONLY[1] + 1e-9)]


def save_time_figures(windows, scalars, curves, time_resolved, onsets, pipelines, paths,
                      design=None):
    """The real-time figures, from the tables summarize_windowed_time just wrote."""
    from .analysis_common import _savefig
    from .benchmark import _INK, _INK_2, _MUTED, _figure, _tidy
    from .benchmark_core import t_ci95_halfwidth
    from .block_analysis import CLASS_COLORS
    design = design or _design(list(WS.CLASS_ORDER))
    # Rest on its own (five-class) takes the non-imagery neutral too: it never shares a
    # chart with Idle
    colors = {**CLASS_COLORS, 'Idle': IDLE_COLOR, 'Rest': IDLE_COLOR}
    out = paths.figures
    out.mkdir(parents=True, exist_ok=True)
    classes = tuple(design.abbrs)
    kname = _K_NAMES.get(design.k, f'{design.k}-class')
    idle_note = ''
    rest = getattr(design, 'rest', False)
    rest_from = getattr(design, 'rest_from', None) if (design.idle or rest) else None
    if rest_from is not None and rest:
        idle_note = (f'\nRest windows holding a neighbouring trial left out - before '
                     f'{rest_from:g} s (dotted line) there is no Rest class, so chance (thin '
                     f'dashes) follows the predictions')
    elif rest_from is not None:
        idle_note = (f'\nIdle: Rest windows holding a neighbouring trial left out - before '
                     f'{rest_from:g} s (dotted line) Idle is FixatedRest only')
    elif design.idle:
        # Predictions saved without window bounds: outside 2-5 s a Rest epoch's windows
        # hold the previous trial's imagery and an imagery epoch's hold the preceding Rest
        # interval, so those windows are not drawn at all. Rerun the task to get the mask.
        windows, time_resolved = _idle_eval_only(windows), _idle_eval_only(time_resolved)
        idle_note = ('\nIdle: only windows ending 2-5 s drawn (earlier ones hold the '
                     'neighbouring trial; see MH_FR for the pre-cue canary)')

    def mark_rest_entry(ax):
        if rest_from is not None:
            ax.axvline(rest_from, color=_MUTED, linestyle=':', linewidth=1, zorder=1)

    # 1. balanced accuracy over time, one line per pipeline
    fig, ax = _figure(figsize=(9, 4.6))
    # below chance is possible (Idle: a Rest epoch's pre-onset windows hold the previous
    # trial's imagery), so the floor follows the data rather than clipping it
    floor = float(time_resolved.loc[(time_resolved['measure'] == 'bal_acc')
                                    & time_resolved['curve'].isin(pipelines), 'mean'].min())
    lo, top, ends = min(design.chance - 0.09, floor - 0.08), 0.0, []
    for i, pipeline in enumerate(pipelines):
        color, style = PIPELINE_STYLE[pipeline]
        c = _curve(time_resolved, pipeline, 'bal_acc')
        ax.fill_between(c['window_end'], c['ci95_low'], c['ci95_high'], color=color,
                        alpha=0.10, linewidth=0, zorder=2)
        ax.plot(c['window_end'], c['mean'], color=color, linestyle=style, linewidth=2,
                label=pipeline, zorder=3)
        _sig_bar(ax, c['window_end'].to_numpy(), c['p_tmax'].to_numpy(), lo + 0.02 * i, color)
        top = max(top, float(c['ci95_high'].max()))
        ends.append((float(c['window_end'].iloc[-1]), float(c['mean'].iloc[-1]), pipeline))
    _time_axes(ax, f'balanced accuracy ({kname})', chance=design.chance)
    if rest and 'chance' in windows:
        g = windows.groupby('window_end')['chance'].mean()
        ax.plot(g.index, g.values, color=_MUTED, linestyle=(0, (2, 2)), linewidth=1, zorder=1)
    mark_rest_entry(ax)
    ax.set_ylim(lo - 0.01, max(design.chance + 0.5, top + 0.02))
    ax.set_xlim(float(windows['window_end'].min()) - 0.2, float(windows['window_end'].max()) + 1.3)
    _end_labels(ax, ends)
    ax.legend(fontsize=8, frameon=False, loc='upper left')
    ax.set_title(f'{kname.capitalize()} balanced accuracy by window, mean of subjects (95% '
                 f't-interval)\nbars: tmax-corrected p < .05 vs chance  |  grey band: eval '
                 f'windows (end 2-5 s){idle_note}', fontsize=9, color=_INK)
    fig.tight_layout()
    _savefig(fig, out / 'windowed_balanced_accuracy.png', paths)
    plt.close(fig)

    # 2. per-class recall (plotted) and informedness (tested - only above two classes)
    class_figures = [('recall', f'recall ({kname})', None, 'windowed_class_recall.png')]
    if design.k > 2:
        class_figures.append(('J', 'informedness J = recall - FPR', 0.0,
                              'windowed_class_informedness.png'))
    for measure, ylabel, chance, name in class_figures:
        fig, axes = _figure(1, len(pipelines), figsize=(5.2 * len(pipelines), 4.4),
                            sharey=True, squeeze=False)
        panel_ends = []
        for j, pipeline in enumerate(pipelines):
            ax = axes[0, j]
            sub = windows[windows['pipeline'] == pipeline]
            base = float(np.nanmin(sub[[f'{measure}_{c}' for c in classes]].groupby(
                sub['window_end']).mean().to_numpy())) - 0.06
            ends = []
            for k, c in enumerate(classes):
                g = sub.groupby('window_end')[f'{measure}_{c}'].mean()
                ax.plot(g.index, g.values, color=colors[c], linewidth=2, label=c, zorder=3)
                tested = _curve(time_resolved, pipeline, f'J_{c}')
                _sig_bar(ax, tested['window_end'].to_numpy(), tested['p_tmax'].to_numpy(),
                         base - 0.025 * k, colors[c])
                onset = onsets[(onsets['curve'] == pipeline) & (onsets['measure'] == f'J_{c}')]
                if len(onset) and onset['onset_s'].notna().iloc[0]:
                    t0 = float(onset['onset_s'].iloc[0])
                    ax.plot([t0], [g.loc[np.isclose(g.index, t0)].iloc[0]], marker='v',
                            color=colors[c], markersize=8, markeredgecolor='white',
                            zorder=5)
                ends.append((float(g.index[-1]), float(g.values[-1]), c))
            _time_axes(ax, ylabel if j == 0 else '', chance=chance)
            mark_rest_entry(ax)
            ax.set_xlim(float(sub['window_end'].min()) - 0.2, float(sub['window_end'].max()) + 0.9)
            ax.set_title(pipeline, fontsize=9, color=_INK)
            panel_ends.append(ends)
        for ax, ends in zip(axes[0], panel_ends):     # shared y: limits final only now
            _end_labels(ax, ends)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.955),
                   ncol=len(classes), fontsize=8, frameon=False)
        fig.suptitle(f'Per-class {measure} by window, mean of subjects  |  triangles: onset '
                     f'(first window after the cue with informedness p_tmax < .05)  |  bars: '
                     f'p_tmax < .05', fontsize=9, color=_INK)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        _savefig(fig, out / name, paths)
        plt.close(fig)

    # 3. MH vs the natural hands (informedness), and 4. pipeline differences
    line_figures = []
    if design.mh_hands:
        line_figures.append((
            'windowed_mh_vs_hands.png',
            [(p, PIPELINE_STYLE[p], 'J_MH_minus_hands') for p in pipelines],
            'J(MH) - mean J(LH, RH)',
            'Middle Hand minus the natural hands, informedness by window (95% t-interval)'))
    deltas = [(f'{a} - {b}', CONTRAST_STYLE[f'{a} - {b}'], 'bal_acc')
              for a, b in PIPELINE_CONTRASTS if a in pipelines and b in pipelines]
    if deltas:
        line_figures.append((
            'windowed_pipeline_deltas.png', deltas, 'difference in balanced accuracy',
            'Pipeline differences by window, paired within subject (95% t-interval)'))
    for name, entries, ylabel, title in line_figures:
        fig, ax = _figure(figsize=(9, 4.4))
        lows, ends = [], []
        for curve, (color, style), measure in entries:
            c = _curve(time_resolved, curve, measure)
            ax.fill_between(c['window_end'], c['ci95_low'], c['ci95_high'], color=color,
                            alpha=0.10, linewidth=0, zorder=2)
            ax.plot(c['window_end'], c['mean'], color=color, linestyle=style, linewidth=2,
                    label=curve, zorder=3)
            lows.append(float(c['ci95_low'].min()))
            ends.append((float(c['window_end'].iloc[-1]), float(c['mean'].iloc[-1]), curve))
        base = min(lows) - 0.02
        for i, (curve, (color, _), measure) in enumerate(entries):
            c = _curve(time_resolved, curve, measure)
            _sig_bar(ax, c['window_end'].to_numpy(), c['p_tmax'].to_numpy(), base - 0.015 * i,
                     color)
        _time_axes(ax, ylabel, chance=0.0)
        mark_rest_entry(ax)
        ax.set_xlim(float(windows['window_end'].min()) - 0.2,
                    float(windows['window_end'].max()) + 2.6)
        _end_labels(ax, ends)
        ax.legend(fontsize=8, frameon=False, loc='upper left')
        ax.set_title(title + '\nbars: tmax-corrected p < .05 vs 0', fontsize=9, color=_INK)
        fig.tight_layout()
        _savefig(fig, out / name, paths)
        plt.close(fig)

    # 5. trial vote: balanced accuracy per pipeline, and per-class vote recall
    fig, axes = _figure(1, 2, figsize=(10, 4.2), squeeze=False)
    ax = axes[0, 0]
    for i, pipeline in enumerate(pipelines):
        v = scalars[scalars['pipeline'] == pipeline]['vote_bal_acc'].to_numpy()
        e = scalars[scalars['pipeline'] == pipeline]['eval_bal_acc'].to_numpy()
        color = PIPELINE_STYLE[pipeline][0]
        jitter = np.linspace(-0.12, 0.12, len(v))
        ax.scatter(i + jitter, v, s=14, color=color, alpha=0.45, linewidths=0, zorder=2)
        for values, dx, marker, text in ((v, 0.25, 'o', 'vote'), (e, 0.42, 's', 'per window')):
            m, half = values.mean(), t_ci95_halfwidth(values)
            ax.errorbar(i + dx, m, yerr=half, fmt=marker, color=_INK if text == 'vote' else _MUTED,
                        markersize=6, capsize=3, zorder=4)
            ax.text(i + dx + 0.06, m, f'{m:.3f}', fontsize=7, color=_INK, va='center')
    ax.axhline(design.chance, color=_MUTED, linestyle='--', linewidth=1)
    ax.set_xticks(range(len(pipelines)))
    ax.set_xticklabels(pipelines, fontsize=8, color=_INK_2)
    ax.set_xlim(-0.5, len(pipelines) - 0.2)
    ax.set_ylabel('balanced accuracy', fontsize=9, color=_INK_2)
    vote_span = f'windows ending in ({design.vote_period[0]:g}, {design.vote_period[1]:g}] s'
    ax.set_title(f'Trial vote (circles, {vote_span}) vs mean per-window (squares, eval '
                 f'windows)\ndots: subjects\' vote; mean with 95% t-interval', fontsize=9,
                 color=_INK)
    _tidy(ax)
    ax = axes[0, 1]
    width = 0.8 / len(classes)
    for k, c in enumerate(classes):
        means = [scalars[scalars['pipeline'] == p][f'vote_recall_{c}'].mean() for p in pipelines]
        xs = np.arange(len(pipelines)) - 0.4 + width * (k + 0.5)
        ax.bar(xs, means, width=width * 0.9, color=colors[c], label=c, zorder=3)
        for x, m in zip(xs, means):
            ax.text(x, m + 0.01, f'{m:.2f}', ha='center', fontsize=6.5, color=_INK)
    ax.axhline(design.chance, color=_MUTED, linestyle='--', linewidth=1)
    ax.set_xticks(range(len(pipelines)))
    ax.set_xticklabels(pipelines, fontsize=8, color=_INK_2)
    ax.set_ylabel('vote recall', fontsize=9, color=_INK_2)
    ax.set_title('Per-class vote recall, mean of subjects', fontsize=9, color=_INK)
    ax.legend(fontsize=8, frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    _tidy(ax)
    fig.tight_layout()
    _savefig(fig, out / 'windowed_vote.png', paths)
    plt.close(fig)

    # 6. time to first correct: fraction of trials reached by t, observed vs null
    if not design.latency or curves.empty:
        return
    fig, axes = _figure(1, len(LATENCY_RUNS), figsize=(5.2 * len(LATENCY_RUNS), 4.2),
                        sharey=True, squeeze=False)
    for j, run in enumerate(LATENCY_RUNS):
        ax = axes[0, j]
        ends = []
        for pipeline in pipelines:
            color, style = PIPELINE_STYLE[pipeline]
            g = curves[(curves['pipeline'] == pipeline) & (curves['run'] == run)].groupby(
                'window_end')[['reached', 'reached_null']].mean()
            ax.plot(g.index, g['reached'], color=color, linestyle=style, linewidth=2,
                    label=f'{pipeline}', zorder=3)
            ax.plot(g.index, g['reached_null'], color=color, linestyle=style, linewidth=1,
                    alpha=0.45, zorder=2)
            ends.append((float(g.index[-1]), float(g['reached'].iloc[-1]), pipeline))
        _tidy(ax)
        ax.set_xlim(0, float(curves['window_end'].max()) + 1.6)
        ax.set_ylim(0, 1.02)
        _end_labels(ax, ends, x_pad=0.08, fontsize=7.5)
        ax.set_xlabel('window end time (s from cue)', fontsize=9, color=_INK_2)
        if j == 0:
            ax.set_ylabel('fraction of trials reached', fontsize=9, color=_INK_2)
        ax.set_title('first correct window' if run == 1 else f'first {run} consecutive correct '
                     f'windows', fontsize=9, color=_INK)
        ax.legend(fontsize=7.5, frameon=False, loc='lower right')
    fig.suptitle('Time to a correct decision, mean of subjects  |  thick: observed  |  thin: '
                 'label-permutation null (same predictions, labels shuffled)',
                 fontsize=9, color=_INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _savefig(fig, out / 'windowed_first_correct.png', paths)
    plt.close(fig)

