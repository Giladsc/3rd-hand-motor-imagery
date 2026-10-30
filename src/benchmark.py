#%%
"""
Classifier benchmark: the current decoder against a small set of complementary methods,
on identical trials, window and folds - with the interpretation organised around Middle
Hand (MH), Fixated Rest (FR) second, and the natural hands (LH, RH) as the conventional
motor-imagery reference.

    Stage 1  run_benchmark_batch()   every subject x task x method
             -> Analysis/<label>/Benchmark/Metrics/Individuals/<task>/<method>/<S>.json
    Stage 2  summarize_benchmark()   tables, paired statistics, figures
             -> Analysis/<label>/Benchmark/Metrics/Group/*.csv
             -> Analysis/<label>/Benchmark/benchmark_summary.json
             -> Analysis/<label>/Benchmark/Figures/*.png

Both stages take ``protocol='within'`` (the default, the main benchmark) or
``protocol='loro'`` (a whole recording held out; outputs under Individuals/_loro/, with a
``_loro`` suffix, and Figures/loro/).

WHAT THIS MEASURES
------------------
'within': generalisation to UNSEEN TRIALS of the same participant, within one sitting.
'loro': generalisation to an UNSEEN BLOCK later in the same sitting, after a 10-trial
unlabelled warm-up from it (see PROTOCOL_LORO). Every subject's recordings were made on
one day, 20-40 minutes apart, so neither protocol tests a new session (day), and no fold
tests a new participant. The statement ships inside every summary JSON with the numbers.

Per subject, a label-permutation test of the held-out predictions (chance_test) says
whether that participant's decoding beats chance; see the caveat on why it is liberal
and how the pre-cue canary calibrates it.

THE PROTOCOL
------------
- Data: the uncentered epochs of Analysis/MH_FR_LH_RH_fcz_interp/Cache - the tree
  behind the current headline (ts+FGDA+rct, 'single', u2u, N=21, 0.630). READ, never
  rebuilt: load_or_build_epochs would overwrite that cache, because bad-channel
  detection has changed since it was built.
- Window: one [0, 5) s window per trial (2500 samples), used for training AND testing
  by every method. Fixed by the paradigm (cue at 0, trial ends at 5).
- Folds: RepeatedStratifiedKFold(5, n_repeats=2, random_state=22) over the four-class
  labels - the repo's standard, identical to the stored full-epoch runs - and every
  binary task is that same assignment restricted to its classes. Folds index trials
  and the window is cut after the split, so no trial straddles train and test.
- Every learned step is fitted on the fold's training trials: spatial filters, feature
  selection, tangent-space reference, classifier, the hyperparameter search (inner
  StratifiedKFold) and the +drct references. The ONE exception is the baseline's own
  recentering, which is why it is flagged (next section).

THE METHODS (see METHODS for the rationale of each)
---------------------------------------------------
    ts+FGDA+rct   the BASELINE - the current pipeline, unchanged. TRANSDUCTIVE:
                  training.RiemannianRecentering whitens the test fold by that fold's
                  own (unlabelled) covariance mean, so it uses test data at predict time
    ts+FGDA       the same without recentering - the strictly train-only twin
    csp+lda       the textbook motor-imagery decoder
    fbcsp+lda     FBCSP, with per-class MIBIF selection
    ts+lr         tangent space + logistic regression, C tuned by inner CV

and every one of the last four again with +drct.

+drct - RECENTERING WITHOUT THE LEAK
------------------------------------
For each fold and each recording r, M_r is the Riemannian mean of the covariances of
the fold's TRAINING trials from r (all classes, no labels), and every trial of r - train
and test - is whitened by it at signal level, X -> M_r^-1/2 X. Test trials never enter a
reference; a test trial contributes only its recording id, which is acquisition metadata
a live system has. It is also a different operation from +rct, not merely a leak-free
copy of it: +rct recentres the whole (recording-mixed) training batch and the whole test
fold, so within-subject it never removes the drift BETWEEN recordings - its gain comes
from using the test fold's own statistics - whereas +drct aligns each recording onto a
common reference using training data only. The ts+FGDA+drct - ts+FGDA+rct row asks
whether it can replace the transductive step.

NOTE: under IPython, importing this module (through ``src.preprocessing``) switches
matplotlib to the Qt backend for interactive figures; a plain interpreter is fine too.
Driven from notebooks/Benchmark_Analysis.ipynb.
"""

import copy
import json
import time
from dataclasses import dataclass, replace
from datetime import datetime
from types import SimpleNamespace

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from .analysis_common import (CV_N_REPEATS, CV_N_SPLITS, CV_RANDOM_STATE, RANDOM_SEED,
                              _batch_backend, _cache_paths, _run_provenance, _savefig,
                              default_params)
from .analysis_common import project_paths as _common_paths
from pyriemann.utils.base import invsqrtm
from pyriemann.utils.mean import mean_riemann

from .benchmark_core import (ABBREV, CLASS_ORDER, IDLE, IDLE_SOURCES, IMAGERY,
                             MATCHED_FAMILIES, TASK_FAMILY, TASKS, align_by_recording,
                             assert_folds, assert_loro_folds, idle_selection, ordered,
                             task_labels,
                             bh_adjusted, calibrated_chance_threshold, confusion_counts,
                             describe, fingerprint,
                             fit_with_inner_search, fold_assignment, group_cm, loro_folds,
                             match_imagery_counts, metrics_from_cm, normalized_cm,
                             paired_summary, prediction_permutation_p,
                             recording_references, restrict_folds, restrict_loro,
                             trial_covariances)
from .training import build_classifier

#%%
# ============================================================
# Configuration
# ============================================================

LABEL = 'MH_FR_LH_RH_fcz_interp'
ANALYSIS = 'Benchmark'
VARIANT = 'uncentered'

WINDOW = (0.0, 5.0)             # fixed by the paradigm: cue at 0, trial ends at 5
CANARY_WINDOW = (-3.0, 0.0)     # fixation only: every method must sit at chance here
INNER_SPLITS = 5                # the hyperparameter search's StratifiedKFold
MIN_RECORDING_TRIALS = 10       # +drct: fewer training trials than this -> pooled mean

# Two protocols. 'within' is the main benchmark (unseen trials, recordings mixed in
# every fold); 'loro' holds out one whole RECORDING at a time. Under LORO every row is
# scored on the same trials - each held-out recording from trial LORO_SCORE_FROM + 1 on
# - and the rows that recentre take the held-out recording's reference from its first K
# trials (unlabelled, never scored), for each K in LORO_BUFFERS. A diagnostic on 7
# subjects (ts+FGDA) found a 10-trial reference costs ~0.04 balanced accuracy from
# estimation noise and a 20-trial one is neutral, so both are run: the pair shows how
# long a warm-up recentering needs.
PROTOCOLS = ('within', 'loro')
LORO_SCORE_FROM = 20            # trials before this, per held-out recording, are never scored
LORO_BUFFERS = (10, 20)         # warm-up lengths; each must be <= LORO_SCORE_FROM
MIN_SCORED_TRIALS = 10          # a recording with < LORO_SCORE_FROM + this is never held out
CHANCE_PERMUTATIONS = 10000     # per-subject above-chance test

# Bump when the evaluation logic changes. Part of every fingerprint, so a change here
# makes skip_done recompute rather than hand back results computed the old way.
BENCHMARK_VERSION = 1

BASELINE = 'ts+FGDA+rct'
STRICT_REFERENCE = 'ts+FGDA'
# Under LORO the current approach is its recentering with the neutral 20-trial warm-up.
BASELINE_LORO = f'{BASELINE}@K{max(LORO_BUFFERS)}'

# The params keys any method here reads. Recorded in every fingerprint so a changed
# default (n_components, the FBCSP bank...) is a different configuration on disk.
CLASSIFIER_KEYS = ('n_components', 'n_components_fbcsp', 'fbcsp_k', 'filters_bands',
                   'lda_shrinkage', 'lr_C', 'sfreq', 'LowPass', 'HighPass')

PROTOCOL = ("Within-subject, trial-level cross-validation: RepeatedStratifiedKFold(5, "
            "n_repeats=2, random_state=22) over each participant's trials, one window "
            f"[{WINDOW[0]}, {WINDOW[1]}) s per trial. It measures generalisation to UNSEEN "
            "TRIALS of the same participant within one sitting. All of a participant's "
            "recordings were made on one day, 20-40 min apart, so it does NOT measure "
            "cross-session (day-to-day) transfer, and no participant is ever held out, so "
            "it does NOT measure cross-participant transfer.")

PROTOCOL_LORO = (
    "Leave-one-recording-out (LORO): each recording of a participant is held out in turn "
    "and the model trains on the others. Every row is scored on the same trials: each "
    f"held-out recording from its trial {LORO_SCORE_FROM + 1} on. Rows that recentre take "
    "the held-out recording's reference from its first K trials in time - an unlabelled "
    f"warm-up, never scored - with K in {list(LORO_BUFFERS)} (row suffix @K<n>). It "
    "measures transfer to an UNSEEN BLOCK later in the same sitting (block-to-block "
    "drift). Recordings were made 20-40 min apart on one day, so it does NOT measure "
    "day-to-day transfer, and no participant is held out. Recordings with fewer than "
    f"{LORO_SCORE_FROM + MIN_SCORED_TRIALS} trials are never held out but still train the "
    "other folds.")

CAVEATS_LORO = [
    PROTOCOL_LORO,
    "Under LORO the baseline's recentering (ts+FGDA+rct@K) is NOT transductive: its "
    "test-side reference is the Riemannian mean of the K-trial warm-up (the fitted "
    "pipeline is split at its recentering step), so no scored trial contributes to any "
    "statistic before it is classified. Its training side is unchanged: the whole training "
    "batch is recentred by its own mean, pooled over the training recordings. The primary "
    f"LORO reference row is {BASELINE_LORO}.",
    "+drct@K under LORO: each training recording's reference is the Riemannian mean of all "
    "its trials; the held-out recording's is the mean of its first K trials. A training "
    f"recording with fewer than {MIN_RECORDING_TRIALS} trials falls back to the pooled "
    "training mean.",
    "ts+FGDA+drct@oracle is an UPPER BOUND, not a result: its held-out reference is the "
    "mean of the ENTIRE held-out recording, scored trials included (transductive). It "
    "shows the most per-recording recentering could gain on this data.",
    "Why two warm-up lengths: a diagnostic on 7 subjects (ts+FGDA, LORO, same scored "
    "trials) gave plain 0.555, 10-trial reference 0.515, 20-trial 0.551, whole-recording "
    "oracle 0.564. Making every recording's reference come from its first 10 trials "
    "(symmetric) did not help (0.511), so the 10-trial cost is estimation noise in a "
    "36-channel reference, not a train/test asymmetry.",
    "Each scored trial is scored once (one fold per held-out recording), against twice "
    "(ten folds, two repeats) in the within-subject protocol, and LORO never scores the "
    "first trials of a held-out recording. Comparisons with the within-subject protocol "
    "are therefore per subject and descriptive: the two protocols score overlapping but "
    "not identical trial sets.",
]

CAVEATS = [
    PROTOCOL,
    "The BASELINE ts+FGDA+rct is TRANSDUCTIVE: training.RiemannianRecentering whitens the "
    "test fold by that fold's own Riemannian mean at predict time - no labels, but test "
    "data. Every other row fits all its learned steps on training trials only; ts+FGDA is "
    "the baseline's strictly train-only twin, and the 'strict' rows of paired_deltas.csv "
    "repeat every comparison against it.",
    "+drct: per fold and per recording, the Riemannian mean of the fold's TRAINING trials "
    "from that recording (all classes, unlabelled; OAS covariances over the analysis "
    "window); every trial of the recording is whitened by it at signal level. Test trials "
    "never enter a reference; a test trial's recording id (acquisition metadata) selects "
    f"its reference. A recording with fewer than {MIN_RECORDING_TRIALS} training trials "
    "uses the pooled training mean; each entry lists its fallbacks.",
    "Every method is trained and tested on the same single window per trial, fixed a "
    "priori by the paradigm. These are offline single-trial decoding accuracies for these "
    "pipelines over this window, not upper bounds on decodability.",
    "Hyperparameters are tuned by GridSearchCV on the outer training fold only (inner "
    f"StratifiedKFold({INNER_SPLITS}), balanced accuracy): csp+lda n_components in "
    "{4, 6, 8}, ts+lr C in {1e-3, 1e-2, 1e-1, 1, 10}. fbcsp+lda keeps its defaults "
    "(4 components per band and class, k=4), which were chosen earlier by a sweep on S01 "
    "and S02 - both in this cohort - a mild bias in FBCSP's favour.",
    "Upstream preprocessing is label-free and was run per recording on the continuous "
    "data, test trials' samples included: 8-32 Hz band-pass, bad-channel "
    "interpolation (spherical spline), FCz reconstruction and average reference, and - "
    "only where the dataset caveat says so - ICA. Nothing in it is refitted per fold. No "
    "class-mean centering (the 'uncentered' cache). The dataset caveat states which cache, "
    "filter and ICA setting these results come from.",
    "Balanced accuracy is the headline: its chance level is exactly 1/K whatever the class "
    "imbalance (FixatedRest has two thirds of each hand class's trials). Accuracy is "
    "reported for continuity with earlier runs; its majority baseline is ~0.27-0.30 for "
    "the four-class task.",
    "Per-subject metrics come from the confusion matrix pooled over the 10 folds (each "
    "trial counted once per repeat). The subject is the unit of inference: group means, "
    "95% t-intervals and paired tests are over subjects. Group confusion matrices are the "
    "mean of per-subject row-normalised matrices, so every subject and class weighs the "
    "same.",
    "The imagery-vs-rest tasks are matched: identical FixatedRest trials and folds, and "
    "each imagery class subsampled (seeded, spread over recordings) to the subject's "
    "smallest imagery-class count - a no-op for most subjects.",
    "Paired tests: exact sign-flip permutation t-test (tfr_stats.exact_sign_flip_test; "
    "exact at N <= 22) with tmax correction across each comparison family, and an exact "
    "binomial sign test on the count of subjects improving. drop1_min is the mean "
    "difference with the most favourable subject removed.",
    f"Per-subject above-chance: the true labels are permuted {CHANCE_PERMUTATIONS} times "
    "against the fixed held-out predictions (balanced accuracy, averaged over repeats). It "
    "tests whether the predictions carry label information; it does not refit per "
    "permutation, so it ignores the dependence between CV folds and is somewhat liberal. "
    "Its false-positive rate where the null is true is measured on the pre-cue canary "
    "(canary_per_subject.csv): 9.4% at p < .05 over 117 null tests (21 subjects). "
    "above_chance_calibrated.csv therefore also counts at the canary-calibrated threshold "
    "p* (the largest p holding the canary's false-positive rate at 5%), besides p < .05 "
    "and Benjamini-Hochberg across subjects. The calibration comes from the four-class "
    "canary and is applied to every task - an approximation.",
]

CAVEAT_IDLE = (
    "Imagery vs Idle (LH/RH/MH_vs_Idle): Idle is FixatedRest plus the inter-trial Rest "
    "epochs, merged, as in the windowed analysis. Each imagery class is matched to the "
    "smallest one's count, and Idle is ONE seeded draw from the pool of every FixatedRest "
    "and Rest trial, down to that count - so the three tasks face the same Idle trials "
    "(each entry lists its FixatedRest/Rest split in 'idle_sources'). These tasks need a "
    "cache holding Rest epochs: their base folds are stratified on the five-class labels, "
    "so they are NOT the four-class folds, and +drct references use all of the fold's "
    "training trials, Rest included. A Rest epoch starts 5.0 s after the previous cue, so "
    "its [0, 5) s window is the inter-trial interval; there is no pre-cue canary for Idle.")


def dataset_caveat(label, meta):
    """One sentence on the data a summary comes from, read off the cache meta."""
    p = meta.get('params', {})
    ica = (f"ICA applied (continuous-session ICA, ICLabel auto-exclusion at p >= "
           f"{p.get('ica_threshold')})" if p.get('ApplyICA') else 'no ICA')
    csd = meta.get('csd')     # a csd_cache.build_csd_cache copy; absent everywhere else
    csd = (f"; current source density applied after the cache (as in the TFR pipeline) to "
           f"Analysis/{csd['source_label']}/Cache's {len(csd['source_ch_names'])} channels, "
           f"projected losslessly onto {csd['n_out']} virtual channels (the CSD null space "
           f"is the common mode)" if csd else '')
    return (f"Dataset: Analysis/{label}/Cache ({VARIANT}); band-pass "
            f"{p.get('HighPass')}-{p.get('LowPass')} Hz, filter "
            f"{p.get('filter_method', 'fir')}; {ica}{csd}; classes in the cache: "
            f"{', '.join(p.get('desired_events') or [])}.")


#%%
# ============================================================
# Methods
# ============================================================

@dataclass(frozen=True)
class Method:
    """One row of the benchmark: a registry pipeline plus how it is fitted."""
    name: str
    pipeline_name: str          # routed through training.build_classifier
    align: bool = False         # +drct
    param_grid: tuple = ()      # ((param, (values...)), ...); hashable for frozen
    transductive: bool = False  # uses the unlabelled test batch at predict time
    rationale: str = ''
    # LORO only: where the held-out recording's reference comes from - K (its first K
    # trials) or 'oracle' (the whole recording, transductive). None for every
    # within-subject row and for rows that do not recentre.
    buffer: object = None

    def grid(self):
        return {key: list(values) for key, values in self.param_grid}

    def spec(self):
        spec = {'name': self.name, 'pipeline_name': self.pipeline_name,
                'align': self.align, 'param_grid': self.grid(),
                'transductive': self.transductive}
        # Only when set: the within-subject rows' spec - and so their stored
        # fingerprints - must stay exactly what it was before LORO existed.
        if self.buffer is not None:
            spec['buffer'] = self.buffer
        return spec


_CSP_GRID = (('csp__n_components', (4, 6, 8)),)
_LR_GRID = (('lr__C', (0.001, 0.01, 0.1, 1.0, 10.0)),)
_DRCT_NOTE = (' +drct: each recording whitened by the Riemannian mean of its training '
              'trials in the fold (leak-free).')


def _with_and_without_drct(name, pipeline_name, grid, rationale):
    return (Method(name, pipeline_name, False, grid, False, rationale),
            Method(f'{name}+drct', pipeline_name, True, grid, False, rationale + _DRCT_NOTE))


METHODS = {m.name: m for m in (
    Method(BASELINE, 'ts+FGDA+rct', transductive=True, rationale=(
        'The current pipeline, unchanged: OAS covariances, Riemannian recentering, FGDA, '
        'tangent space, LDA. The reference for every paired difference. Transductive: '
        'the test fold is recentred on its own mean.')),
    *_with_and_without_drct('ts+FGDA', 'ts+FGDA', (), (
        'The baseline without recentering: its strictly train-only twin, which sizes '
        'what the baseline gains from seeing the test batch.')),
    *_with_and_without_drct('csp+lda', 'csp+lda', _CSP_GRID, (
        'CSP log-variance features with LDA: the textbook motor-imagery decoder and the '
        'literature anchor for left-vs-right hand. Its features are band-power changes '
        'over spatial filters, the most interpretable of the set.')),
    *_with_and_without_drct('fbcsp+lda', 'fbcsp+lda', (), (
        'Filter-bank CSP (Ang et al. 2008) with per-class MIBIF selection: adds '
        'frequency specificity, testing whether MH or FR information lives in bands '
        'the broadband 8-32 Hz covariance dilutes.')),
    *_with_and_without_drct('ts+lr', 'ts+lr', _LR_GRID, (
        "Tangent space with L2 logistic regression, C tuned by inner CV: MOABB's "
        'strongest general-purpose Riemannian baseline. The same features as the '
        'baseline with a different, tuned classifier, which separates the feature '
        'space from the classifier.')),
)}

METHOD_ORDER = tuple(METHODS)
TASK_ORDER = tuple(TASKS)


def _loro_rows():
    """
    The LORO registry, and one display order covering both registries.

    A row that recentres (the baseline's +rct, every +drct) needs a held-out reference,
    so it appears once per warm-up length as '<name>@K<n>'; a row that does not is
    independent of the warm-up and appears once, under its own name. The oracle row
    bounds what recentering could gain and is flagged transductive.
    """
    rows, order = {}, []
    for method in METHODS.values():
        order.append(method.name)
        if method.align or method.transductive:
            for k in LORO_BUFFERS:
                variant = replace(method, name=f'{method.name}@K{k}', buffer=k,
                                  transductive=False,
                                  rationale=method.rationale + f' LORO: the held-out '
                                  f"recording's reference is its first {k} trials.")
                rows[variant.name] = variant
                order.append(variant.name)
        else:
            rows[method.name] = method
        if method.name == 'ts+FGDA+drct':
            oracle = replace(method, name='ts+FGDA+drct@oracle', buffer='oracle',
                             transductive=True,
                             rationale='UPPER BOUND, not deployable: the held-out '
                             "recording's reference is the mean of ALL its trials, "
                             'scored ones included.')
            rows[oracle.name] = oracle
            order.append(oracle.name)
    return rows, tuple(order)


LORO_METHODS, ALL_ORDER = _loro_rows()


def _registry(protocol):
    return METHODS if protocol == 'within' else LORO_METHODS


def _baseline(protocol):
    return BASELINE if protocol == 'within' else BASELINE_LORO


def _order(names):
    """``names`` in the display order: each base row followed by its variants."""
    present = set(names)
    return [m for m in ALL_ORDER if m in present]


def _select(names, registry, what):
    """Resolve a selection against a registry; None means all of it, in its order."""
    if names is None:
        return list(registry)
    names = [names] if isinstance(names, str) else list(names)
    unknown = [n for n in names if n not in registry]
    if unknown:
        raise ValueError(f'unknown {what} {unknown}; choose from {list(registry)}')
    return names


#%%
# ============================================================
# Paths and data
# ============================================================

def benchmark_paths(root=None, label=LABEL):
    """``Analysis/<label>/Benchmark/`` plus the label's (read-only) cache directory."""
    return _common_paths(root, label, None, analysis=ANALYSIS)


def cached_subjects(paths=None):
    """Every subject with an uncentered epoch file in the label's cache."""
    paths = paths or benchmark_paths()
    suffix = f'_{VARIANT}-epo.fif'
    return sorted(p.name[:-len(suffix)] for p in paths.cache.glob(f'*{suffix}'))


def load_subject(subject, paths=None, window=WINDOW):
    """
    One subject's trials, READ from the cache - never built, never written.

    Returns a namespace with ``X`` (trials, channels, samples) over ``[window)``, the
    string labels ``y``, the event ``codes`` (what the stored runs stratified on), each
    trial's ``recording``, ``sfreq``, ``ch_names`` and the cache ``meta``.
    """
    paths = paths or benchmark_paths()
    cache = _cache_paths(subject, VARIANT, paths)
    if not (cache.epochs.exists() and cache.meta.exists()):
        raise FileNotFoundError(f'{subject}: no {VARIANT} cache at {cache.epochs} - '
                                f'this module reads the cache and never builds it')
    meta = json.loads(cache.meta.read_text())
    if meta['params'].get('CenterByClass'):
        raise ValueError(f'{subject}: the {VARIANT} cache says CenterByClass=True')
    epochs = mne.read_epochs(cache.epochs, preload=True, verbose='error')
    if epochs.metadata is None or 'recording' not in epochs.metadata:
        raise ValueError(f"{subject}: cached epochs carry no 'recording' column")
    names = {code: name for name, code in epochs.event_id.items()}
    y = np.array([names[code] for code in epochs.events[:, 2]])
    sfreq = float(epochs.info['sfreq'])
    X = epochs.copy().crop(window[0], window[1], include_tmax=False).get_data()
    expected = int(round((window[1] - window[0]) * sfreq))
    if X.shape[2] != expected:
        raise ValueError(f'{subject}: window {window} gave {X.shape[2]} samples, '
                         f'expected {expected}')
    return SimpleNamespace(subject=subject, X=np.asarray(X, dtype=float), y=y,
                           codes=epochs.events[:, 2].copy(),
                           onsets=epochs.events[:, 0].copy(),
                           recording=epochs.metadata['recording'].to_numpy(),
                           sfreq=sfreq, ch_names=list(epochs.ch_names), meta=meta)


def base_params(meta, sfreq):
    """
    The classifier params: library defaults, overridden by what built the cache.

    Starting from default_params() is safe HERE because this dict never reaches
    load_or_build_epochs - it only configures the classifiers. The cache's own params
    win for every preprocessing key, so the provenance records what the data really is.
    """
    params = default_params()
    params.update(copy.deepcopy(meta['params']))
    params['sfreq'] = float(sfreq)
    return params


#%%
# ============================================================
# Stage 1: fit and predict
# ============================================================

def fit_predict(method, X_train, y_train, X_test, params, X_buffer=None):
    """
    Fit ``method`` on the training fold and predict the test fold in one batch.

    One batch matters for the baseline only: its recentering reads the mean of whatever
    it is handed at predict time, which is the whole test fold - the same batch the
    stored full-epoch runs gave it.

    ``X_buffer`` (LORO only) replaces that: the fitted pipeline is split at its
    'recenter' step, the test covariances are whitened by the Riemannian mean of the
    BUFFER's covariances, and the rest of the pipeline classifies them. The training
    side is exactly as fitted. So the reference comes from unlabelled trials that are
    never scored, and no scored trial influences another's prediction.
    """
    estimator, _, _ = build_classifier(dict(params, pipeline_name=method.pipeline_name))
    # MNE's CSP logs every covariance it estimates - thousands of lines per subject
    # once the inner search multiplies the fits. Scoped, so the session's level stands.
    with mne.utils.use_log_level('WARNING'):
        model, best = fit_with_inner_search(estimator, X_train, y_train, method.grid(),
                                            INNER_SPLITS, CV_RANDOM_STATE)
        if X_buffer is not None and 'recenter' in getattr(model, 'named_steps', {}):
            split = [name for name, _ in model.steps].index('recenter')
            head, tail = model[:split], model[split + 1:]
            whitener = invsqrtm(mean_riemann(head.transform(X_buffer)))
            covs = head.transform(X_test)
            y_pred = tail.predict(np.array([whitener @ c @ whitener for c in covs]))
        else:
            y_pred = model.predict(X_test)
    return np.asarray(y_pred).astype(str), best


def _individual_dir(paths, canary=False, protocol='within'):
    """Individuals/ for the main run, Individuals/_canary/ and Individuals/_loro/ else."""
    if protocol not in PROTOCOLS:
        raise ValueError(f'protocol must be one of {PROTOCOLS}, got {protocol!r}')
    base = paths.metrics_individual / ('_canary' if canary else '')
    return base / '_loro' if protocol == 'loro' else base


def _entry_path(paths, task, method_name, subject, canary=False, protocol='within'):
    return (_individual_dir(paths, canary, protocol) / task / method_name /
            f'{subject}.json')


def _stored_fingerprint(path):
    try:
        return json.loads(path.read_text()).get('fingerprint')
    except (OSError, ValueError):
        return None


def _stratified_on(y):
    """What the base folds were stratified on. The four-class wording is kept verbatim:
    it is part of every stored four-class-cache fingerprint."""
    present = set(np.asarray(y))
    if present == set(CLASS_ORDER):
        return 'four-class labels, restricted per task'
    return f"{len(present)}-class labels ({', '.join(ordered(present))}), restricted per task"


def _cell_config(method, task, matched, window, meta, params, protocol='within',
                 label=LABEL, stratified_on='four-class labels, restricted per task'):
    """
    Everything a result depends on - hashed into the entry's fingerprint.

    The within-subject config carries no protocol key ON PURPOSE: it predates LORO, and
    adding one would change every stored fingerprint and make skip_done recompute ~60
    core-hours of identical results. LORO configs add theirs, and Idle tasks theirs.
    ``label`` is the cache actually read (the default is the benchmark's own, so its
    stored fingerprints are unchanged).
    """
    config = {
        'benchmark_version': BENCHMARK_VERSION,
        'method': method.spec(),
        'task': task, 'classes': list(TASKS[task]), 'matched': bool(matched),
        'window_s': list(window),
        'cv': {'scheme': 'RepeatedStratifiedKFold', 'n_splits': CV_N_SPLITS,
               'n_repeats': CV_N_REPEATS, 'random_state': CV_RANDOM_STATE,
               'stratified_on': stratified_on},
        'inner_splits': INNER_SPLITS if method.param_grid else None,
        'min_recording_trials': MIN_RECORDING_TRIALS if method.align else None,
        'match_seed': RANDOM_SEED if matched else None,
        'cache': {'label': label, 'variant': VARIANT, 'built': meta.get('built'),
                  'files': meta.get('files'), 'n_epochs': meta.get('n_epochs')},
        'classifier_params': {k: params.get(k) for k in CLASSIFIER_KEYS},
    }
    if TASK_FAMILY[task] == 'idle':
        config['idle'] = {'merged': list(IDLE_SOURCES), 'seed': RANDOM_SEED,
                          'balanced_to': 'the matched imagery count, one shared draw'}
    if protocol == 'loro':
        config['protocol'] = 'loro'
        config['cv'] = {'scheme': 'leave-one-recording-out',
                        'score_from': LORO_SCORE_FROM,
                        'min_scored_trials': MIN_SCORED_TRIALS,
                        'scored': "each held-out recording's trials after its first "
                                  f"{LORO_SCORE_FROM}, the same for every row"}
        config['test_reference'] = (None if method.buffer is None
                                    else 'whole held-out recording (transductive)'
                                    if method.buffer == 'oracle'
                                    else f'first {method.buffer} trials, unlabelled')
    return config


def _fold_plan(data, protocol):
    """
    ``(plan, loro_raw)``: the protocol's base folds over ALL trials, before any task
    restriction. Each plan entry says what trains, what is scored and the CV repeat;
    under LORO also the held-out recording's first LORO_SCORE_FROM trials in time
    (``warmup``, never scored) and all of its trials (``held_rows``, for the oracle).
    """
    if protocol == 'within':
        folds = fold_assignment(data.codes, CV_N_SPLITS, CV_N_REPEATS, CV_RANDOM_STATE)
        return [SimpleNamespace(train=tr, test=te, warmup=None, held_rows=None,
                                repeat=k // CV_N_SPLITS, held_out=None)
                for k, (tr, te) in enumerate(folds)], None
    raw = loro_folds(data.recording, data.onsets, LORO_SCORE_FROM, MIN_SCORED_TRIALS)
    assert_loro_folds(raw, data.recording, data.onsets, where=f'[{data.subject}/loro] ')
    if len(raw) < 2:
        raise ValueError(f'{data.subject}: only {len(raw)} recording(s) have the '
                         f'{LORO_SCORE_FROM + MIN_SCORED_TRIALS} trials needed to hold out')
    return [SimpleNamespace(train=f['train'], test=f['score'], warmup=f['buffer'],
                            held_rows=np.flatnonzero(data.recording == f['held_out']),
                            repeat=0, held_out=f['held_out'])
            for f in raw], raw


def _reference_source(fold, method):
    """
    The trials whose covariances may set the +drct references in this fold, and the
    warm-up the baseline's +rct takes its held-out reference from (or None).

    Within-subject: the fold's training trials. LORO: the training trials plus the
    held-out recording's first K trials (unlabelled, never scored) - or, for the oracle,
    ALL of its trials, which is exactly what makes that row transductive.
    """
    if method.buffer is None:
        return fold.train, None
    held = fold.held_rows if method.buffer == 'oracle' else fold.warmup[:method.buffer]
    return np.concatenate([fold.train, held]), held


def _task_folds(data, y, plan, loro_raw, classes, keep, protocol, where):
    """The plan restricted to one task, validated. ``[(train_idx, test_idx)]``.
    ``y`` is the task's labels (task_labels: Idle merged for the Idle family)."""
    if protocol == 'within':
        pairs = restrict_folds([(f.train, f.test) for f in plan], keep)
        assert_folds(pairs, y, classes, CV_N_REPEATS, keep=keep, where=where)
        return pairs
    restricted = restrict_loro(loro_raw, keep)
    assert_loro_folds(restricted, data.recording, data.onsets, keep=keep, where=where)
    pairs = [(f['train'], f['score']) for f in restricted]
    for f, (tr, _) in zip(restricted, pairs):
        missing = set(classes) - set(y[tr])
        if missing:
            raise AssertionError(f"{where}holding out {f['held_out']} leaves no "
                                 f"training trials of {sorted(missing)}")
    scored = np.concatenate([te for _, te in pairs])
    missing = set(classes) - set(y[scored])
    if missing:
        raise AssertionError(f'{where}no scored trials of {sorted(missing)} in any fold')
    return pairs


def run_subject(subject, tasks=None, methods=None, paths=None, skip_done=True,
                canary=False, protocol='within'):
    """
    Every requested (task, method) cell for one subject. Returns
    ``{(task, method): balanced accuracy}`` for the cells computed this call.

    The loop is fold-outermost so the +drct references - one set per fold - are
    computed once and shared by every task and method in the fold. A cell whose stored
    fingerprint matches is skipped. ``protocol`` is 'within' (the main benchmark) or
    'loro' (a recording held out behind a calibration buffer; see PROTOCOL_LORO).
    """
    paths = paths or benchmark_paths()
    registry = _registry(protocol)
    tasks = _select(tasks, TASKS, 'tasks')
    methods = _select(methods, registry, f'{protocol} methods')
    window = CANARY_WINDOW if canary else WINDOW
    started = time.perf_counter()

    data = load_subject(subject, paths, window)
    params = base_params(data.meta, data.sfreq)
    plan, loro_raw = _fold_plan(data, protocol)
    matched_keep = match_imagery_counts(data.y, data.recording, IMAGERY, RANDOM_SEED)
    idle_keep = idle_selection(data.y, matched_keep, RANDOM_SEED)
    has_rest = 'Rest' in set(data.y)
    stratified_on = _stratified_on(data.y)

    cells = []
    for task in tasks:
        classes = TASKS[task]
        family = TASK_FAMILY[task]
        if family == 'idle' and (canary or not has_rest):
            # A Rest epoch starts 5 s after the previous cue, so its pre-onset seconds
            # are the previous trial's imagery: there is no pre-cue canary for Idle.
            print(f'  [{subject}] {task}: '
                  + ('no pre-cue canary for Idle tasks' if canary
                     else 'this cache holds no Rest epochs') + ', skipped')
            continue
        labels = task_labels(data.y, task)
        if not set(classes) <= set(labels):
            print(f'  [{subject}] {task}: missing {sorted(set(classes) - set(labels))}, '
                  f'skipped')
            continue
        matched = family in MATCHED_FAMILIES
        keep = np.isin(labels, classes) & (matched_keep if matched else True)
        if family == 'idle':
            keep &= (labels != IDLE) | idle_keep
        task_folds = _task_folds(data, labels, plan, loro_raw, classes, keep, protocol,
                                 where=f'[{subject}/{task}/{protocol}] ')
        for name in methods:
            method = registry[name]
            config = _cell_config(method, task, matched, window, data.meta, params,
                                  protocol, paths.label, stratified_on)
            fp = fingerprint(config)
            path = _entry_path(paths, task, name, subject, canary, protocol)
            if skip_done and _stored_fingerprint(path) == fp:
                continue
            cells.append(SimpleNamespace(task=task, method=method, keep=keep, y=labels,
                                         folds=task_folds, config=config, fp=fp,
                                         path=path, records=[], seconds=0.0))
    if not cells:
        print(f'  [{subject}] every requested cell is up to date')
        return {}
    print(f'  [{subject}] {len(data.y)} trials, {data.X.shape[1]} channels, '
          f'{len(np.unique(data.recording))} recordings; {len(cells)} cell(s) to run',
          flush=True)

    covs = trial_covariances(data.X) if any(c.method.align for c in cells) else None
    for k, fold in enumerate(plan):
        aligned = {}          # one aligned copy per reference source in this fold
        for cell in cells:
            tr, te = cell.folds[k]
            if len(te) == 0:        # LORO: this recording scores none of the task's trials
                continue
            source, held = _reference_source(fold, cell.method)
            X, reference_log = data.X, None
            if cell.method.align:
                key = cell.method.buffer
                if key not in aligned:
                    refs, log = recording_references(covs, data.recording, source,
                                                     MIN_RECORDING_TRIALS)
                    aligned[key] = (align_by_recording(data.X, data.recording, refs), log)
                X, reference_log = aligned[key]
            # The baseline's own recentering reads the warm-up directly (LORO only);
            # +drct took its held-out reference from it through `source` above.
            X_buffer = (X[held] if held is not None and not cell.method.align
                        and cell.method.pipeline_name.endswith('+rct') else None)
            t0 = time.perf_counter()
            y_pred, best = fit_predict(cell.method, X[tr], cell.y[tr], X[te], params,
                                       X_buffer)
            elapsed = time.perf_counter() - t0
            cell.seconds += elapsed
            record = {'fold': k, 'repeat': fold.repeat, 'n_train': int(len(tr)),
                      'test_idx': te.tolist(), 'y_true': cell.y[te].tolist(),
                      'y_pred': y_pred.tolist(), 'best_params': best,
                      'fit_s': round(elapsed, 2)}
            if fold.held_out is not None:
                record['held_out'] = str(fold.held_out)
                record['reference_idx'] = held.tolist() if held is not None else None
            if cell.method.align:
                record['drct_reference_trials'] = {str(r): v
                                                   for r, v in reference_log.items()}
            cell.records.append(record)

    results = {}
    for cell in cells:
        classes = list(TASKS[cell.task])
        # the trials actually scored: every kept trial within-subject; under LORO the
        # held-out recordings' non-buffer trials
        scored = np.unique(np.concatenate([r['test_idx'] for r in cell.records]))
        counts = {c: int((cell.y[scored] == c).sum()) for c in classes}
        fallbacks = sorted({r for rec in cell.records
                            for r, v in rec.get('drct_reference_trials', {}).items()
                            if isinstance(v, str)})
        entry = {
            'subject': subject, 'task': cell.task, 'family': TASK_FAMILY[cell.task],
            'classes': classes, 'method': cell.method.name,
            'method_spec': cell.method.spec(), 'canary': bool(canary),
            'protocol': protocol,
            'window_s': list(window), 'fingerprint': cell.fp, 'config': cell.config,
            'n_trials': int(len(scored)), 'class_counts': counts,
            'n_channels': int(data.X.shape[1]), 'sfreq': data.sfreq,
            'drct_fallback_recordings': fallbacks,
            'runtime_s': round(cell.seconds, 1),
            'timestamp': datetime.now().isoformat(timespec='seconds'),
            'folds': cell.records,
        }
        if TASK_FAMILY[cell.task] == 'idle':
            # what the Idle class is made of, for this subject
            entry['idle_sources'] = {s: int(((data.y == s) & cell.keep).sum())
                                     for s in IDLE_SOURCES}
        cell.path.parent.mkdir(parents=True, exist_ok=True)
        cell.path.write_text(json.dumps(entry, indent=1, default=str))
        y_true = np.concatenate([r['y_true'] for r in cell.records])
        y_pred = np.concatenate([r['y_pred'] for r in cell.records])
        score = metrics_from_cm(confusion_counts(y_true, y_pred, classes),
                                classes)['balanced_accuracy']
        results[(cell.task, cell.method.name)] = score
    print(f'  [{subject}] ' + '  '.join(
        f'{t}/{m}:{s:.3f}' for (t, m), s in results.items() if t == '4class')
        + f'  ({time.perf_counter() - started:.0f}s)', flush=True)
    return results


def run_benchmark_batch(subjects=None, tasks=None, methods=None, paths=None,
                        skip_done=True, canary=False, protocol='within'):
    """
    Stage 1 for every subject. Resumable: each (subject, task, method) cell is its own
    file, and a cell whose configuration fingerprint is unchanged is not recomputed.
    A subject that fails is reported and skipped, never fatal. Returns the failures.
    """
    paths = paths or benchmark_paths()
    subjects = list(subjects) if subjects is not None else cached_subjects(paths)
    print(f'output: {_individual_dir(paths, canary, protocol).relative_to(paths.root)}  '
          f'({len(subjects)} subjects, protocol {protocol}'
          f'{", PRE-CUE CANARY" if canary else ""})', flush=True)
    failures = {}
    started = time.perf_counter()
    for i, subject in enumerate(subjects, 1):
        print(f'[{i}/{len(subjects)}] {subject}', flush=True)
        try:
            run_subject(subject, tasks, methods, paths, skip_done, canary, protocol)
        except Exception as err:                       # one bad subject is not fatal
            failures[subject] = f'{type(err).__name__}: {err}'
            print(f'  [{subject}] FAILED: {failures[subject]}', flush=True)
    print(f'done in {(time.perf_counter() - started) / 60:.1f} min; '
          f'{len(failures)} failure(s)' + (f': {sorted(failures)}' if failures else ''))
    return failures


def compare_with_full_epoch(subject, method_name=BASELINE, paths=None):
    """
    Fold-by-fold check of this module's four-class result against the stored
    full-epoch 'single' / u2u run it should reproduce.

    The folds are the same assignment, so the test-fold sizes must match exactly.
    Accuracies can differ only through the crop: the stored run trained on crop(0, 5)
    (2501 samples, t=5.000 included) and tested on 2500; this module uses [0, 5) for
    both.
    """
    paths = paths or benchmark_paths()
    stored_path = (paths.analysis_root / 'FullEpoch' / 'Metrics' / 'Individuals' /
                   'single' / 'u2u' / f'{subject}_FR_LH_MH_RH_{method_name}_full_epoch.json')
    stored = json.loads(stored_path.read_text())
    mine = json.loads(_entry_path(paths, '4class', method_name, subject).read_text())
    rows = []
    for k, (acc, record) in enumerate(zip(stored['fold_accuracies'], mine['folds'])):
        y_true, y_pred = np.array(record['y_true']), np.array(record['y_pred'])
        stored_n = int(np.asarray(stored['fold_confusion_matrices'][k]['cm']).sum())
        rows.append({'fold': k, 'stored_n_test': stored_n, 'n_test': len(y_true),
                     'stored_acc': acc, 'acc': float(np.mean(y_true == y_pred))})
    frame = pd.DataFrame(rows)
    frame['diff'] = frame['acc'] - frame['stored_acc']
    return frame


#%%
# ============================================================
# Stage 2: metrics
# ============================================================

def load_entries(paths=None, canary=False, protocol='within'):
    """Every stored entry for the registered tasks and methods."""
    paths = paths or benchmark_paths()
    base = _individual_dir(paths, canary, protocol)
    entries = []
    for task in TASK_ORDER:
        for method in _order(_registry(protocol)):
            for path in sorted((base / task / method).glob('*.json')):
                entries.append(json.loads(path.read_text()))
    return entries


def _fold_balanced_accuracy(fold):
    """One fold's balanced accuracy over the classes it actually scored.

    A LORO fold is one recording, which need not hold every class after its buffer is
    removed; averaging recall over only the classes present keeps the fold value
    defined. The subject's headline metrics come from the pooled matrix regardless.
    """
    y_true, y_pred = np.asarray(fold['y_true']), np.asarray(fold['y_pred'])
    return float(np.mean([np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)]))


def chance_test(entry, n_perm=CHANCE_PERMUTATIONS):
    """``(observed, p)`` for one entry: prediction_permutation_p over its CV repeats.

    Each repeat scores every trial once; the trials are aligned by index across repeats
    so one label permutation applies to all of them.
    """
    classes = entry['classes']
    by_repeat = {}
    truth = {}
    for f in entry['folds']:
        for idx, t, p in zip(f['test_idx'], f['y_true'], f['y_pred']):
            by_repeat.setdefault(f['repeat'], {})[idx] = p
            truth[idx] = t
    trials = sorted(truth)
    for repeat, preds in by_repeat.items():
        if sorted(preds) != trials:
            raise ValueError(f"{entry['subject']}/{entry['task']}/{entry['method']}: "
                             f"repeat {repeat} does not score every trial once")
    y_true = [truth[i] for i in trials]
    preds = [[by_repeat[r][i] for i in trials] for r in sorted(by_repeat)]
    seed = int(fingerprint([entry['subject'], entry['task'], entry['method']])[:8], 16)
    return prediction_permutation_p(y_true, preds, classes, n_perm=n_perm, seed=seed)


def entry_row(entry):
    """``(row, cm)``: one subject x task x method, from its fold-pooled confusion matrix."""
    classes = entry['classes']
    y_true = np.concatenate([f['y_true'] for f in entry['folds']])
    y_pred = np.concatenate([f['y_pred'] for f in entry['folds']])
    cm = confusion_counts(y_true, y_pred, classes)
    m = metrics_from_cm(cm, classes)
    fold_bal = [_fold_balanced_accuracy(f) for f in entry['folds']]
    row = {'subject': entry['subject'], 'task': entry['task'], 'family': entry['family'],
           'method': entry['method'], 'n_trials': entry['n_trials'],
           'n_folds': len(entry['folds']),
           'balanced_accuracy': m['balanced_accuracy'], 'accuracy': m['accuracy'],
           'f1_macro': m['f1_macro'],
           'balanced_accuracy_fold_sd': (float(np.std(fold_bal, ddof=1))
                                         if len(fold_bal) > 1 else np.nan),
           'n_never_predicted': len(m['never_predicted']),
           'drct_fallbacks': ';'.join(entry.get('drct_fallback_recordings') or [])}
    for c in classes:
        ab = ABBREV[c]
        row[f'precision_{ab}'] = m['precision'][c]
        row[f'recall_{ab}'] = m['recall'][c]
        row[f'f1_{ab}'] = m['f1'][c]
        row[f'support_{ab}'] = m['support'][c]
    normed = normalized_cm(cm)
    for i, t in enumerate(classes):
        for j, p in enumerate(classes):
            if i != j:
                row[f'conf_{ABBREV[t]}_to_{ABBREV[p]}'] = float(normed[i, j])
    return row, cm


def per_subject_frame(entries, n_perm=CHANCE_PERMUTATIONS):
    """
    ``(frame, cms)``: one row per subject x task x method, and the raw matrices.

    Each row carries ``p_chance`` from chance_test (``n_perm=0`` skips it) and
    ``q_chance``, its Benjamini-Hochberg adjustment across the subjects of the same
    task x method.
    """
    rows, cms = [], {}
    for entry in entries:
        row, cm = entry_row(entry)
        row['p_chance'] = chance_test(entry, n_perm)[1] if n_perm else np.nan
        rows.append(row)
        cms[(entry['task'], entry['method'], entry['subject'])] = (cm, entry['classes'])
    if rows and n_perm:
        frame = pd.DataFrame(rows)
        frame['q_chance'] = frame.groupby(['task', 'method'])['p_chance'].transform(
            lambda p: bh_adjusted(p.to_numpy()))
        rows = frame.to_dict('records')
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, cms
    frame['task'] = pd.Categorical(frame['task'], TASK_ORDER, ordered=True)
    frame['method'] = pd.Categorical(frame['method'], ALL_ORDER, ordered=True)
    frame = frame.sort_values(['task', 'method', 'subject']).reset_index(drop=True)
    frame['task'] = frame['task'].astype(str)
    frame['method'] = frame['method'].astype(str)
    return frame, cms


def _class_metric_columns(task, prefix):
    return [f'{prefix}_{ABBREV[c]}' for c in TASKS[task]]


def group_table(frame):
    """One row per task x method: the group mean, SD and 95% t-interval of each metric."""
    rows = []
    for (task, method), sub in frame.groupby(['task', 'method'], sort=False):
        stats = describe(sub['balanced_accuracy'])
        row = {'task': task, 'family': TASK_FAMILY[task], 'method': method,
               'n_subjects': stats['n'], 'chance': 1.0 / len(TASKS[task]),
               'balanced_accuracy': stats['mean'], 'balanced_accuracy_sd': stats['sd'],
               'balanced_accuracy_ci95_low': stats['ci95_low'],
               'balanced_accuracy_ci95_high': stats['ci95_high'],
               'balanced_accuracy_min': stats['min'],
               'balanced_accuracy_max': stats['max'],
               'accuracy': float(sub['accuracy'].mean()),
               'f1_macro': float(sub['f1_macro'].mean())}
        if 'p_chance' in sub and sub['p_chance'].notna().any():
            row['n_above_chance_p05'] = int((sub['p_chance'] < 0.05).sum())
            row['n_above_chance_fdr05'] = int((sub['q_chance'] < 0.05).sum())
        for prefix in ('precision', 'recall', 'f1'):
            for col in _class_metric_columns(task, prefix):
                row[col] = float(sub[col].mean())
                row[f'{col}_sd'] = float(sub[col].std(ddof=1)) if len(sub) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def confusion_table(cms):
    """Group row-normalised confusion matrices, long format: task, method, true, pred."""
    by_cell = {}
    for (task, method, _subject), (cm, classes) in cms.items():
        by_cell.setdefault((task, method), (classes, []))[1].append(cm)
    rows = []
    for task in TASK_ORDER:
        for method in ALL_ORDER:
            if (task, method) not in by_cell:
                continue
            classes, matrices = by_cell[(task, method)]
            mean, sd = group_cm(matrices)
            for i, t in enumerate(classes):
                for j, p in enumerate(classes):
                    rows.append({'task': task, 'method': method, 'true': t,
                                 'predicted': p, 'rate_mean': float(mean[i, j]),
                                 'rate_sd': float(sd[i, j]), 'n_subjects': len(matrices)})
    return pd.DataFrame(rows)


#%%
# ============================================================
# Stage 2: paired statistics
# ============================================================

def _sign_flip(D, n_permutations):
    """``(p_raw, p_tmax)`` per column of D (subjects x cells); NaN below two subjects."""
    if len(D) < 2:
        return np.full(D.shape[1], np.nan), np.full(D.shape[1], np.nan)
    from .tfr_stats import exact_sign_flip_test
    test = exact_sign_flip_test(D.to_numpy(dtype=float), n_permutations=n_permutations)
    return test.p_raw, test.p_tmax


_ALIGNABLE = ('ts+FGDA', 'csp+lda', 'fbcsp+lda', 'ts+lr')


def _comparison_sets(methods_present, protocol='within'):
    """
    {kind: [(method, reference)]} for the methods actually on disk.

    The oracle row never enters 'primary' or 'strict': it is an upper bound, not a
    competitor, and in a tmax family it would change every other row's correction.
    It gets its own 'bound' set.
    """
    have = set(methods_present)
    if protocol == 'within':
        sets = {
            'primary': [(m, BASELINE) for m in METHOD_ORDER if m != BASELINE],
            'strict': [(m, STRICT_REFERENCE) for m in METHOD_ORDER
                       if m != STRICT_REFERENCE],
            'alignment': ([(f'{b}+drct', b) for b in _ALIGNABLE]
                          + [('ts+FGDA+drct', BASELINE)]),
        }
    else:
        rows = [m for m in _order(LORO_METHODS) if LORO_METHODS[m].buffer != 'oracle']
        recentring = [BASELINE] + [f'{b}+drct' for b in _ALIGNABLE]
        sets = {
            'primary': [(m, BASELINE_LORO) for m in rows if m != BASELINE_LORO],
            'strict': [(m, STRICT_REFERENCE) for m in rows if m != STRICT_REFERENCE],
            'alignment': ([(f'{b}+drct@K{k}', b) for b in _ALIGNABLE for k in LORO_BUFFERS]
                          + [(f'{BASELINE}@K{k}', 'ts+FGDA') for k in LORO_BUFFERS]),
            'buffer': [(f'{r}@K{max(LORO_BUFFERS)}', f'{r}@K{min(LORO_BUFFERS)}')
                       for r in recentring],
            'bound': [('ts+FGDA+drct@oracle', 'ts+FGDA'),
                      ('ts+FGDA+drct@oracle', f'ts+FGDA+drct@K{max(LORO_BUFFERS)}')],
        }
    return {kind: [(a, b) for a, b in pairs if a in have and b in have]
            for kind, pairs in sets.items()}


def paired_deltas(frame, n_permutations='all', protocol='within'):
    """
    Per-subject differences, summarised, for the comparison sets of the protocol:

        primary    every row minus the baseline (ts+FGDA+rct; under LORO its @K20 form)
        strict     every row minus its train-only twin (ts+FGDA)
        alignment  each method's +drct minus its plain form, and the recentered
                   baseline against ts+FGDA (within: can leak-free recentering replace
                   the transductive step?)
        buffer     LORO: each recentering row with a 20- vs a 10-trial warm-up
        bound      LORO: the transductive oracle against ts+FGDA and ts+FGDA+drct@K20

    Each set is tested per task in three families: balanced accuracy alone; recall of
    every class; F1 of every class. p_tmax is corrected over the family, so for the
    per-class families it spans methods x classes - which is what "is the gain general
    or concentrated in one class" needs.
    """
    rows = []
    for task in TASK_ORDER:
        sub = frame[frame['task'] == task]
        if sub.empty:
            continue
        for kind, pairs in _comparison_sets(sub['method'].unique(), protocol).items():
            if not pairs:
                continue
            for metric_family in (['balanced_accuracy'],
                                  _class_metric_columns(task, 'recall'),
                                  _class_metric_columns(task, 'f1')):
                columns, cells = {}, []
                for method, reference in pairs:
                    for metric in metric_family:
                        wide = sub.pivot(index='subject', columns='method', values=metric)
                        columns[(method, reference, metric)] = wide[method] - wide[reference]
                        cells.append((method, reference, metric))
                D = pd.DataFrame(columns).dropna()
                p_raw, p_tmax = _sign_flip(D, n_permutations)
                for j, (method, reference, metric) in enumerate(cells):
                    stats = paired_summary(D.iloc[:, j])
                    rows.append({'comparison': kind, 'task': task,
                                 'family': TASK_FAMILY[task], 'method': method,
                                 'reference': reference, 'metric': metric, **stats,
                                 'p_signflip': float(p_raw[j]), 'p_tmax': float(p_tmax[j]),
                                 'tmax_family_size': len(cells)})
    # A single-method run has no pairs; keep the columns so callers' filters still work.
    return pd.DataFrame(rows, columns=None if rows else
                        ['comparison', 'task', 'family', 'method', 'reference', 'metric'])


# Within-method contrasts that answer "how does Middle Hand compare with the natural
# hands under the same conditions". Each maps a subject's rows (one per task) to one
# number; positive means MH is BETTER than the natural-hand reference, except the last,
# which is a confusion asymmetry.
def _task_value(rows, task, column):
    return rows.get(task, {}).get(column, np.nan)


CONTRASTS = {
    'MH_minus_hands_F1': (
        'four-class F1(MH) - mean(F1(LH), F1(RH))',
        lambda r: _task_value(r, '4class', 'f1_MH')
        - (_task_value(r, '4class', 'f1_LH') + _task_value(r, '4class', 'f1_RH')) / 2),
    'MH_minus_hands_recall': (
        'four-class recall(MH) - mean(recall(LH), recall(RH))',
        lambda r: _task_value(r, '4class', 'recall_MH')
        - (_task_value(r, '4class', 'recall_LH')
           + _task_value(r, '4class', 'recall_RH')) / 2),
    'MHvsFR_minus_handsvsFR': (
        'bal(MH vs FR) - mean(bal(LH vs FR), bal(RH vs FR)); matched rest trials',
        lambda r: _task_value(r, 'MH_vs_FR', 'balanced_accuracy')
        - (_task_value(r, 'LH_vs_FR', 'balanced_accuracy')
           + _task_value(r, 'RH_vs_FR', 'balanced_accuracy')) / 2),
    'MHvsLH_minus_LHvsRH': (
        'bal(MH vs LH) - bal(LH vs RH): is MH as separable from LH as the hands are',
        lambda r: _task_value(r, 'MH_vs_LH', 'balanced_accuracy')
        - _task_value(r, 'LH_vs_RH', 'balanced_accuracy')),
    'MHvsRH_minus_LHvsRH': (
        'bal(MH vs RH) - bal(LH vs RH): is MH as separable from RH as the hands are',
        lambda r: _task_value(r, 'MH_vs_RH', 'balanced_accuracy')
        - _task_value(r, 'LH_vs_RH', 'balanced_accuracy')),
    'MH_confused_LH_minus_RH': (
        'four-class P(pred LH | MH) - P(pred RH | MH): does MH lean towards one hand',
        lambda r: _task_value(r, '4class', 'conf_MH_to_LH')
        - _task_value(r, '4class', 'conf_MH_to_RH')),
    'MHvsIdle_minus_handsvsIdle': (
        'bal(MH vs Idle) - mean(bal(LH vs Idle), bal(RH vs Idle)); shared Idle trials',
        lambda r: _task_value(r, 'MH_vs_Idle', 'balanced_accuracy')
        - (_task_value(r, 'LH_vs_Idle', 'balanced_accuracy')
           + _task_value(r, 'RH_vs_Idle', 'balanced_accuracy')) / 2),
}


def contrast_values(frame):
    """Per-subject contrast values: DataFrame indexed by (method, subject)."""
    records = {}
    for (method, subject), sub in frame.groupby(['method', 'subject'], sort=False):
        by_task = {row['task']: row for row in sub.to_dict('records')}
        records[(method, subject)] = {name: fn(by_task)
                                      for name, (_, fn) in CONTRASTS.items()}
    values = pd.DataFrame.from_dict(records, orient='index')
    values.index = pd.MultiIndex.from_tuples(values.index, names=['method', 'subject'])
    return values


def contrast_table(frame, n_permutations='all'):
    """Each contrast, per method, summarised; tmax-corrected across methods."""
    values = contrast_values(frame)
    rows = []
    for name, (description, _) in CONTRASTS.items():
        wide = values[name].unstack('method')
        # the oracle is an upper bound on recentering, not a method; keep it out of
        # the tmax family
        methods = [m for m in _order(wide.columns) if not m.endswith('@oracle')]
        D = wide[methods].dropna()
        if D.empty:
            continue
        p_raw, p_tmax = _sign_flip(D, n_permutations)
        for j, method in enumerate(methods):
            rows.append({'contrast': name, 'description': description, 'method': method,
                         **paired_summary(D[method]),
                         'p_signflip': float(p_raw[j]), 'p_tmax': float(p_tmax[j]),
                         'tmax_family_size': len(methods)})
    return pd.DataFrame(rows)


def calibrated_chance_table(paths=None, protocol='within', target=0.05):
    """
    Participants above chance per task x method, at the nominal .05, after
    Benjamini-Hochberg, and at the canary-calibrated threshold. Writes
    above_chance_calibrated[_<protocol>].csv and returns ``(table, threshold, null_fpr)``.

    Reads per_subject[_<protocol>].csv and canary_per_subject.csv, so it needs both
    summaries to have run; nothing is refitted. The calibration comes from the
    four-class canary and is applied to every task, which assumes the binary tasks'
    fold dependence is similar - an approximation, stated with the numbers.
    """
    paths = paths or benchmark_paths()
    out = paths.metrics_group
    suffix = '' if protocol == 'within' else f'_{protocol}'
    canary = pd.read_csv(out / 'canary_per_subject.csv')
    threshold = calibrated_chance_threshold(canary['p_chance'], target)
    null_fpr = {'nominal_0.05': float((canary['p_chance'] < 0.05).mean()),
                'calibrated': float((canary['p_chance'] < threshold).mean()),
                'n_null_tests': int(len(canary))}
    per = pd.read_csv(out / f'per_subject{suffix}.csv')
    rows = []
    for (task, method), sub in per.groupby(['task', 'method'], sort=False):
        rows.append({'task': task, 'method': method, 'n_subjects': len(sub),
                     'above_chance_p05': int((sub['p_chance'] < 0.05).sum()),
                     'above_chance_bh05': int((sub['q_chance'] < 0.05).sum()),
                     'above_chance_calibrated': int((sub['p_chance'] < threshold).sum()),
                     'calibrated_threshold': threshold,
                     'not_above_chance_calibrated': ';'.join(
                         sub.loc[sub['p_chance'] >= threshold, 'subject'])})
    table = pd.DataFrame(rows)
    table.to_csv(out / f'above_chance_calibrated{suffix}.csv', index=False)
    return table, threshold, null_fpr


#%%
# ============================================================
# Stage 2: the summary
# ============================================================

def protocol_comparison(within, loro):
    """
    Per task x method: the within-subject and LORO group means, and the per-subject
    change (loro - within) summarised - how much each method loses when the test trials
    come from a block it never trained on. Descriptive: the two protocols score
    overlapping but not identical trials (LORO never scores a recording's first trials).

    A recentering row is matched to its LORO form with the 20-trial warm-up (the one
    the diagnostic found neutral): ts+FGDA+rct <-> ts+FGDA+rct@K20, and likewise for
    every +drct. The @K10 forms and the oracle have no within-subject counterpart.
    """
    rows = []
    matched = f'@K{max(LORO_BUFFERS)}'
    loro = loro[~loro['method'].str.contains('@') | loro['method'].str.endswith(matched)]
    loro = loro.assign(method=loro['method'].str.replace(matched, '', regex=False))
    both = within.merge(loro, on=['subject', 'task', 'method'],
                        suffixes=('_within', '_loro'))
    for (task, method), sub in both.groupby(['task', 'method'], sort=False):
        delta = pd.Series((sub['balanced_accuracy_loro']
                           - sub['balanced_accuracy_within']).to_numpy(),
                          index=sub['subject'].to_numpy())
        rows.append({'task': task, 'family': TASK_FAMILY[task], 'method': method,
                     'within': float(sub['balanced_accuracy_within'].mean()),
                     'loro': float(sub['balanced_accuracy_loro'].mean()),
                     **{f'change_{k}': v for k, v in paired_summary(delta).items()}})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame['task'] = pd.Categorical(frame['task'], TASK_ORDER, ordered=True)
    frame['method'] = pd.Categorical(frame['method'], METHOD_ORDER, ordered=True)
    return frame.sort_values(['task', 'method']).astype({'task': str, 'method': str})


def summarize_benchmark(paths=None, n_permutations='all', save_figs=True, canary=False,
                        protocol='within', chance_permutations=CHANCE_PERMUTATIONS):
    """
    Stage 2: tables, paired statistics, figures and a summary JSON, from the per-subject
    entries on disk. Cheap to rerun - nothing is refitted.

    ``protocol='loro'`` summarises the held-out-recording run: every output gets a
    ``_loro`` suffix (figures go to Figures/loro/), and if the within-subject entries
    exist, protocol_comparison_loro.csv sets the two side by side.
    ``canary=True`` summarises the pre-cue run instead, where every method's balanced
    accuracy must sit at chance - and where the per-subject chance test's false-positive
    rate is measured; it writes only canary_group.csv.
    """
    paths = paths or benchmark_paths()
    entries = load_entries(paths, canary, protocol)
    if not entries:
        raise FileNotFoundError(f'no entries under '
                                f'{_individual_dir(paths, canary, protocol)}')
    started = time.perf_counter()
    frame, cms = per_subject_frame(entries, chance_permutations)
    print(f'  per-subject metrics and chance tests in {time.perf_counter() - started:.0f}s')
    group = group_table(frame)
    out = paths.metrics_group
    out.mkdir(parents=True, exist_ok=True)
    suffix = '' if protocol == 'within' else f'_{protocol}'

    if canary:
        group.to_csv(out / f'canary_group{suffix}.csv', index=False)
        frame.to_csv(out / f'canary_per_subject{suffix}.csv', index=False)
        cols = ['task', 'method', 'n_subjects', 'chance', 'balanced_accuracy',
                'balanced_accuracy_ci95_low', 'balanced_accuracy_ci95_high',
                'n_above_chance_p05']
        print(group[[c for c in cols if c in group]].to_string(index=False))
        if chance_permutations:
            rate = float((frame['p_chance'] < 0.05).mean())
            print(f'\n  chance test false-positive rate where the null holds: '
                  f'{rate:.3f} ({int((frame["p_chance"] < 0.05).sum())}/{len(frame)} '
                  f'at p < .05; nominal 0.05)')
        return SimpleNamespace(frame=frame, group=group)

    started = time.perf_counter()
    deltas = paired_deltas(frame, n_permutations, protocol)
    contrasts = contrast_table(frame, n_permutations)
    confusion = confusion_table(cms)
    print(f'  paired statistics in {time.perf_counter() - started:.0f}s')

    frame.to_csv(out / f'per_subject{suffix}.csv', index=False)
    group[group['family'] == 'multiclass'].to_csv(out / f'group_multiclass{suffix}.csv',
                                                  index=False)
    group[group['family'] != 'multiclass'].to_csv(out / f'group_binary{suffix}.csv',
                                                  index=False)
    deltas.to_csv(out / f'paired_deltas{suffix}.csv', index=False)
    contrasts.to_csv(out / f'contrasts{suffix}.csv', index=False)
    confusion.to_csv(out / f'confusion_group{suffix}.csv', index=False)

    comparison = None
    if protocol == 'loro':
        within_entries = load_entries(paths, False, 'within')
        if within_entries:
            within_frame, _ = per_subject_frame(within_entries, n_perm=0)
            comparison = protocol_comparison(within_frame, frame)
            comparison.to_csv(out / 'protocol_comparison_loro.csv', index=False)

    subjects = sorted(frame['subject'].unique())
    first = entries[0]
    meta = json.loads(_cache_paths(first['subject'], VARIANT, paths).meta.read_text())
    params = base_params(meta, first['sfreq'])
    statement = PROTOCOL if protocol == 'within' else PROTOCOL_LORO
    caveats = list(CAVEATS if protocol == 'within' else CAVEATS_LORO + CAVEATS[1:])
    caveats.append(dataset_caveat(paths.label, meta))
    if (frame['family'] == 'idle').any():
        caveats.append(CAVEAT_IDLE)
    payload = {
        'run': _run_provenance(
            params, subjects, paths, analysis=ANALYSIS, label=paths.label, variant=VARIANT,
            protocol=statement, protocol_name=protocol, window_s=list(WINDOW),
            inner_splits=INNER_SPLITS, min_recording_trials=MIN_RECORDING_TRIALS,
            loro_score_from=LORO_SCORE_FROM if protocol == 'loro' else None,
            loro_buffers=list(LORO_BUFFERS) if protocol == 'loro' else None,
            benchmark_version=BENCHMARK_VERSION, baseline=_baseline(protocol),
            strict_reference=STRICT_REFERENCE,
            methods={m.name: dict(m.spec(), rationale=m.rationale)
                     for m in _registry(protocol).values()},
            tasks={t: {'classes': list(c), 'family': TASK_FAMILY[t]}
                   for t, c in TASKS.items()},
            n_permutations=n_permutations, chance_permutations=chance_permutations),
        'protocol': statement,
        'caveats': caveats,
        'group_multiclass': group[group['family'] == 'multiclass'].to_dict('records'),
        'group_binary': group[group['family'] != 'multiclass'].to_dict('records'),
        'paired_balanced_accuracy': deltas[deltas['metric'] == 'balanced_accuracy']
        .to_dict('records'),
        'contrasts': contrasts.to_dict('records'),
        'protocol_comparison': (comparison.to_dict('records')
                                if comparison is not None else None),
        'drct_fallbacks': sorted({f"{r['subject']}: {r['drct_fallbacks']}"
                                  for r in frame.to_dict('records') if r['drct_fallbacks']}),
    }
    summary_path = paths.out / f'benchmark_summary{suffix}.json'
    summary_path.write_text(json.dumps(payload, indent=1, default=str))
    print(f'  wrote {summary_path.relative_to(paths.root)} and '
          f'{out.relative_to(paths.root)}/*{suffix}.csv')

    if save_figs:
        with _batch_backend('Agg'):
            save_figures(frame, cms, deltas, paths, protocol, comparison)

    if (out / 'canary_per_subject.csv').exists():
        _, threshold, null_fpr = calibrated_chance_table(paths, protocol)
        print(f'  above-chance counts calibrated on the canary: p* = {threshold:.4f} '
              f"(null false-positive rate {null_fpr['nominal_0.05']:.3f} at .05, "
              f"{null_fpr['calibrated']:.3f} at p*)")

    _print_headline(group, deltas, _baseline(protocol))
    return SimpleNamespace(frame=frame, group=group, deltas=deltas, contrasts=contrasts,
                           confusion=confusion, cms=cms, comparison=comparison)


def _same_trials(entry_a, entry_b):
    """True when two entries scored the same trials with the same labels, fold for fold."""
    folds_a, folds_b = entry_a['folds'], entry_b['folds']
    return len(folds_a) == len(folds_b) and all(
        a['test_idx'] == b['test_idx'] and a['y_true'] == b['y_true']
        and a['n_train'] == b['n_train'] for a, b in zip(folds_a, folds_b))


def compare_labels(label_a, label_b, methods=None, tasks=None, root=None,
                   n_permutations='all', save_figs=True):
    """
    The same benchmark cells on two datasets (cache labels), paired per subject:
    ``label_b`` minus ``label_a``, for every subject x task x method both hold - e.g. a
    dataset with ICA against the same data without it.

    A pair counts only if both entries scored the SAME trials in the same folds (the
    caches hold the same epochs, so the fold assignment is identical); any pair that did
    not is an error, not a silent mismatch. Per task, balanced accuracy is tested across
    methods (tmax over methods) and per-class recall across methods x classes.

    Writes ``Analysis/<label_b>/Benchmark/Metrics/Group/vs_<label_a>.csv`` and, with
    ``save_figs``, ``Figures/vs_<label_a>.png``. Returns the table.
    """
    paths_a, paths_b = benchmark_paths(root, label_a), benchmark_paths(root, label_b)
    entries_a = {(e['subject'], e['task'], e['method']): e for e in load_entries(paths_a)}
    entries_b = {(e['subject'], e['task'], e['method']): e for e in load_entries(paths_b)}
    keys = sorted(k for k in set(entries_a) & set(entries_b)
                  if (tasks is None or k[1] in tasks) and (methods is None or k[2] in methods))
    if not keys:
        raise ValueError(f'no subject x task x method cell is in both {label_a} and {label_b}')
    mismatched = [k for k in keys if not _same_trials(entries_a[k], entries_b[k])]
    if mismatched:
        raise ValueError(f'{len(mismatched)} cell(s) did not score the same trials in both '
                         f'datasets, e.g. {mismatched[:3]}')
    frame_a = pd.DataFrame([entry_row(entries_a[k])[0] for k in keys])
    frame_b = pd.DataFrame([entry_row(entries_b[k])[0] for k in keys])
    both = frame_a.merge(frame_b, on=['subject', 'task', 'method'], suffixes=('_a', '_b'))

    rows = []
    for task in TASK_ORDER:
        sub = both[both['task'] == task]
        if sub.empty:
            continue
        task_methods = _order(sub['method'].unique())
        for metric_family in (['balanced_accuracy'], _class_metric_columns(task, 'recall')):
            columns, cells = {}, []
            for method in task_methods:
                rows_m = sub[sub['method'] == method].set_index('subject')
                for metric in metric_family:
                    columns[(method, metric)] = rows_m[f'{metric}_b'] - rows_m[f'{metric}_a']
                    cells.append((method, metric))
            D = pd.DataFrame(columns).dropna()
            p_raw, p_tmax = _sign_flip(D, n_permutations)
            for j, (method, metric) in enumerate(cells):
                rows_m = sub[sub['method'] == method]
                rows.append({'task': task, 'family': TASK_FAMILY[task], 'method': method,
                             'metric': metric,
                             f'mean_{label_a}': float(rows_m[f'{metric}_a'].mean()),
                             f'mean_{label_b}': float(rows_m[f'{metric}_b'].mean()),
                             **paired_summary(D.iloc[:, j]),
                             'p_signflip': float(p_raw[j]), 'p_tmax': float(p_tmax[j]),
                             'tmax_family_size': len(cells)})
    table = pd.DataFrame(rows)
    out = paths_b.metrics_group
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f'vs_{label_a}.csv', index=False)
    print(f'  wrote {(out / f"vs_{label_a}.csv").relative_to(paths_b.root)} '
          f'({len(keys)} paired cells)')
    if save_figs:
        with _batch_backend('Agg'):
            _save_label_comparison_figure(table, label_a, label_b, paths_b)
    return table


def _save_label_comparison_figure(table, label_a, label_b, paths):
    """Mean balanced-accuracy difference per method x task, with k/N and tmax stars."""
    bal = table[table['metric'] == 'balanced_accuracy']
    tasks = [t for t in TASK_ORDER if t in set(bal['task'])]
    methods = _order(bal['method'].unique())
    values = np.full((len(methods), len(tasks)), np.nan)
    notes = [['' for _ in tasks] for _ in methods]
    for r in bal.to_dict('records'):
        i, j = methods.index(r['method']), tasks.index(r['task'])
        values[i, j] = r['mean']
        notes[i][j] = f"{r['k_pos']}/{r['n']}" + ('*' if r['p_tmax'] < 0.05 else '')
    bound = max(0.02, float(np.nanmax(np.abs(values))))
    fig, ax = _figure(figsize=(max(8.0, 1.25 * len(tasks) + 2.5), 0.6 * len(methods) + 1.9))
    im = _heatmap(ax, values, methods, [t.replace('_vs_', ' vs ') for t in tasks],
                  _DIVERGING, TwoSlopeNorm(0, -bound, bound), fmt='{:+.3f}',
                  annotations=notes)
    fig.colorbar(im, ax=ax, fraction=0.03).ax.tick_params(labelsize=7, colors=_INK_2)
    ax.set_title(f'{label_b}  minus  {label_a}\nbalanced accuracy, mean of subjects '
                 '(k/N subjects higher; * p_tmax < .05 across methods, per task)',
                 fontsize=8, color=_INK)
    fig.tight_layout()
    paths.figures.mkdir(parents=True, exist_ok=True)
    _savefig(fig, paths.figures / f'vs_{label_a}.png', paths)
    plt.close(fig)


def _print_headline(group, deltas, baseline=BASELINE):
    """The four-class table and the balanced-accuracy deltas against the baseline."""
    cols = ['method', 'n_subjects', 'balanced_accuracy', 'balanced_accuracy_ci95_low',
            'balanced_accuracy_ci95_high', 'recall_LH', 'recall_RH', 'recall_MH',
            'recall_FR']
    four = group[group['task'] == '4class']
    if not four.empty:
        print('\nFOUR-CLASS (balanced accuracy, chance 0.25)')
        print(four[[c for c in cols if c in four]].round(3).to_string(index=False))
    primary = deltas[(deltas['comparison'] == 'primary')
                     & (deltas['metric'] == 'balanced_accuracy')]
    if not primary.empty:
        print(f'\nPAIRED vs {baseline} (balanced accuracy)')
        print(primary[['task', 'method', 'n', 'mean', 'ci95_low', 'ci95_high', 'k_pos',
                       'k_neg', 'sign_test_p', 'p_tmax', 'drop1_min']]
              .round(3).to_string(index=False))


#%%
# ============================================================
# Figures
# ============================================================
# Static PNGs, like every other figure in Analysis/. Colours follow the reference
# palette: one blue for data marks, a blue ramp for magnitudes (confusion rates,
# accuracies), blue <-> red around a neutral grey for signed differences, and neutral
# ink for text, axes and grid. Method identity is carried by the axis labels, never by
# colour alone.

_SURFACE = '#fcfcfb'
_INK = '#0b0b0b'
_INK_2 = '#52514e'
_MUTED = '#898781'
_GRID = '#e1e0d9'
_AXIS = '#c3c2b7'
_BLUE = '#2a78d6'
_RED = '#e34948'
_NEUTRAL = '#f0efec'
_SEQUENTIAL = LinearSegmentedColormap.from_list(
    'bench_blue', ['#fcfcfb', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
_DIVERGING = LinearSegmentedColormap.from_list(
    'bench_div', ['#a8302f', _RED, _NEUTRAL, _BLUE, '#184f95'])


def _figure(*args, **kwargs):
    fig, axes = plt.subplots(*args, **kwargs)
    fig.patch.set_facecolor(_SURFACE)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_facecolor(_SURFACE)
    return fig, axes


def _tidy(ax, grid_axis='y'):
    """Recessive chrome: hairline grid, no top/right spines, muted ticks."""
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(_AXIS)
    ax.tick_params(colors=_INK_2, labelsize=8)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=_GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _method_label(method):
    if method == BASELINE:
        return f'{method}\n(baseline,\ntransductive)'
    if method == BASELINE_LORO:
        return f'{method}\n(baseline)'
    if method.endswith('@oracle'):
        return f'{method}\n(upper bound,\ntransductive)'
    return method


def _strip(ax, x, values, rng, signed=False, label=None):
    """
    One column of a strip plot: every subject as a jittered dot, then the group mean
    with its 95% t-interval to the right, and ``label`` beside the mean marker.

    ``signed`` colours dots by sign (blue above zero, red below) for paired
    differences; otherwise every dot is the one data blue. The label sits next to the
    marker rather than above the interval, so a wide interval (few subjects) cannot
    push text off the axes.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if signed:
        colors = np.where(values > 0, _BLUE, np.where(values < 0, _RED, _MUTED))
    else:
        colors = _BLUE
    ax.scatter(x + rng.uniform(-0.18, 0.18, len(values)), values, s=16, c=colors,
               alpha=0.6, linewidths=0, zorder=2)
    stats = describe(values)
    if len(values) > 1:
        ax.errorbar(x + 0.3, stats['mean'], yerr=stats['mean'] - stats['ci95_low'],
                    fmt='o', color=_INK, markersize=5, capsize=3, linewidth=1.5,
                    zorder=3)
    elif len(values):
        ax.plot(x + 0.3, stats['mean'], 'o', color=_INK, markersize=5, zorder=3)
    if label:
        ax.text(x + 0.38, stats['mean'], label, ha='left', va='center', fontsize=7,
                color=_INK, clip_on=True, zorder=4)
    return stats


def plot_scores(frame, task, ax, metric='balanced_accuracy', baseline=BASELINE):
    """Every subject as a dot per method, with the group mean and its 95% t-interval."""
    sub = frame[frame['task'] == task]
    methods = _order(sub['method'])
    rng = np.random.default_rng(0)                   # seeded jitter: identical rebuilds
    for x, method in enumerate(methods):
        values = sub.loc[sub['method'] == method, metric].to_numpy()
        if method == baseline:
            ax.axvspan(x - 0.45, x + 0.55, color=_NEUTRAL, zorder=0)
        mean = float(np.mean(values))
        _strip(ax, x, values, rng, label=f'{mean:.3f}')
    chance = 1.0 / len(TASKS[task])
    ax.axhline(chance, color=_MUTED, linestyle='--', linewidth=1, zorder=1)
    ax.text(len(methods) - 0.5, chance + 0.01, f'chance {chance:.2f}', ha='right',
            va='bottom', fontsize=7, color=_MUTED)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([_method_label(m) for m in methods], rotation=35, ha='right',
                       fontsize=7)
    ax.set_xlim(-0.6, len(methods) - 0.1)       # room for the mean labels at x + 0.38
    ax.set_ylim(min(chance - 0.1, float(sub[metric].min()) - 0.03), 1.0)
    _tidy(ax)


def plot_deltas(frame, task, ax, reference=BASELINE, metric='balanced_accuracy',
                methods=None):
    """Per-subject paired differences from ``reference``: blue = better, red = worse."""
    sub = frame[frame['task'] == task]
    wide = sub.pivot(index='subject', columns='method', values=metric)
    methods = [m for m in (methods or _order(wide.columns))
               if m in wide.columns and m != reference and reference in wide.columns]
    rng = np.random.default_rng(1)
    for x, method in enumerate(methods):
        d = (wide[method] - wide[reference]).dropna().to_numpy()
        stats = paired_summary(d)
        _strip(ax, x, d, rng, signed=True, label=f"{stats['mean']:+.3f}")
        # x in data units, y in axes units: sits just above the plot whatever the range
        ax.text(x, 1.01, f"{stats['k_pos']}/{stats['n']}", ha='center', va='bottom',
                fontsize=7, color=_INK_2, transform=ax.get_xaxis_transform())
    ax.axhline(0, color=_AXIS, linewidth=1, zorder=1)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=35, ha='right', fontsize=7)
    ax.set_xlim(-0.6, len(methods) - 0.1)       # room for the mean labels at x + 0.38
    _tidy(ax)
    return methods


def _heatmap(ax, values, row_labels, col_labels, cmap, norm, fmt='{:.2f}',
             annotations=None):
    """An annotated heatmap. Cell text is ink, or white where the fill is dark: the
    top of the sequential ramp, or either pole of the diverging one."""
    values = np.asarray(values, dtype=float)
    im = ax.imshow(values, cmap=cmap, norm=norm, aspect='auto')
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=8, color=_INK_2)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8, color=_INK_2)
    diverging = cmap is _DIVERGING
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if not np.isfinite(v):
                continue
            shade = float(np.clip(norm(v), 0, 1))
            dark = abs(shade - 0.5) > 0.35 if diverging else shade > 0.55
            text = fmt.format(v) + (f'\n{annotations[i][j]}' if annotations else '')
            ax.text(j, i, text, ha='center', va='center', fontsize=7,
                    color='white' if dark else _INK)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    return im


def plot_confusion_grid(cms, task, fig_title):
    """One row-normalised group confusion matrix per method (mean of subjects)."""
    methods = _order({k[1] for k in cms if k[0] == task})
    n_cols = 3
    n_rows = int(np.ceil(len(methods) / n_cols))
    fig, axes = _figure(n_rows, n_cols, figsize=(3.4 * n_cols, 3.2 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    norm = plt.Normalize(0, 1)
    for ax, method in zip(axes, methods):
        matrices = [cm for (t, m, _), (cm, classes) in cms.items()
                    if t == task and m == method]
        classes = next(classes for (t, m, _), (cm, classes) in cms.items()
                       if t == task and m == method)
        mean, _ = group_cm(matrices)
        labels = [ABBREV[c] for c in classes]
        _heatmap(ax, mean, labels, labels, _SEQUENTIAL, norm)
        ax.set_title(f'{method}  (n={len(matrices)})', fontsize=8, color=_INK)
        ax.set_xlabel('predicted', fontsize=7, color=_MUTED)
        ax.set_ylabel('true', fontsize=7, color=_MUTED)
    for ax in axes[len(methods):]:
        ax.axis('off')
    fig.suptitle(fig_title, fontsize=10, color=_INK)
    fig.tight_layout()
    return fig


_PROTOCOL_TITLES = {'within': 'unseen trials, same sitting',
                    'loro': 'held-out recording, scored from its trial '
                            f'{LORO_SCORE_FROM + 1}'}


def save_figures(frame, cms, deltas, paths, protocol='within', comparison=None):
    """Every benchmark figure, under Analysis/<label>/Benchmark/Figures/ (loro/ for LORO)."""
    out = paths.figures / ('' if protocol == 'within' else protocol)
    out.mkdir(parents=True, exist_ok=True)
    n_subj = frame['subject'].nunique()
    where = _PROTOCOL_TITLES[protocol]
    baseline = _baseline(protocol)
    n_rows = frame['method'].nunique()
    wide_fig = max(13.0, 1.05 * n_rows * 2)       # 9 rows within, 15 under LORO
    if '4class' in set(frame['task']):
        _save_multiclass_figures(frame, cms, deltas, paths, out, n_subj, where, baseline,
                                 n_rows, wide_fig, protocol)
    _save_binary_figures(frame, paths, out, where, baseline, wide_fig, protocol,
                         comparison)


_FAMILY_TITLES = {'hands': 'hand discrimination',
                  'rest': 'imagery vs Fixated Rest (matched)',
                  'idle': 'imagery vs Idle = FR + Rest (matched, shared Idle draw)'}


def _save_multiclass_figures(frame, cms, deltas, paths, out, n_subj, where, baseline,
                             n_rows, wide_fig, protocol):
    """The four-class figures (sections 1-5 of save_figures)."""
    # 1. four-class: scores and paired differences from the baseline. Side by side for
    # the 9 within-subject rows; stacked for LORO's 15, which would otherwise be a strip
    # several screens wide.
    if n_rows > 10:
        fig, axes = _figure(2, 1, figsize=(max(13.0, 1.1 * n_rows), 10))
    else:
        fig, axes = _figure(1, 2, figsize=(wide_fig, 4.8),
                            gridspec_kw={'width_ratios': [1, 1]})
    plot_scores(frame, '4class', axes[0], baseline=baseline)
    axes[0].set_ylabel('balanced accuracy', fontsize=9, color=_INK_2)
    axes[0].set_title('Four-class balanced accuracy, per subject', fontsize=9, color=_INK)
    plot_deltas(frame, '4class', axes[1], reference=baseline)
    axes[1].set_ylabel(f'difference from {baseline}', fontsize=9, color=_INK_2)
    axes[1].set_title('Paired difference from the baseline (k/N improving above)',
                      fontsize=9, color=_INK, pad=16)
    fig.suptitle(f'Four-class task  |  {n_subj} subjects  |  {where}',
                 fontsize=10, color=_INK)
    fig.tight_layout()
    _savefig(fig, out / 'multiclass_balanced_accuracy.png', paths)
    plt.close(fig)

    # 2. four-class confusion matrices
    fig = plot_confusion_grid(cms, '4class', 'Four-class confusion, row-normalised, '
                              f'mean of subjects (rows: true class)  |  {where}')
    _savefig(fig, out / 'multiclass_confusion.png', paths)
    plt.close(fig)

    # 3. per-class paired differences from the baseline, recall and F1
    for prefix in ('recall', 'f1'):
        sub = deltas[(deltas['comparison'] == 'primary') & (deltas['task'] == '4class')
                     & deltas['metric'].str.startswith(prefix + '_')]
        if sub.empty:
            continue
        methods = _order(sub['method'])
        cols = _class_metric_columns('4class', prefix)
        values = np.full((len(methods), len(cols)), np.nan)
        notes = [['' for _ in cols] for _ in methods]
        for r in sub.to_dict('records'):
            i, j = methods.index(r['method']), cols.index(r['metric'])
            values[i, j] = r['mean']
            star = '*' if r['p_tmax'] < 0.05 else ''
            notes[i][j] = f"{r['k_pos']}/{r['n']}{star}"
        bound = max(0.05, float(np.nanmax(np.abs(values))))
        fig, ax = _figure(figsize=(6.2, 0.5 * len(methods) + 1.6))
        im = _heatmap(ax, values, methods, [c.split('_')[1] for c in cols], _DIVERGING,
                      TwoSlopeNorm(0, -bound, bound), fmt='{:+.3f}', annotations=notes)
        fig.colorbar(im, ax=ax, fraction=0.04).ax.tick_params(labelsize=7, colors=_INK_2)
        ax.set_title(f'Four-class {prefix} per class: mean difference from {baseline}\n'
                     f'(k/N subjects improving; * p_tmax < .05 over methods x classes)',
                     fontsize=8, color=_INK)
        fig.tight_layout()
        _savefig(fig, out / f'multiclass_{prefix}_delta_by_class.png', paths)
        plt.close(fig)

    # 4. the confusions the study turns on
    pairs = [('MH', 'LH'), ('MH', 'RH'), ('MH', 'FR'), ('LH', 'MH'), ('RH', 'MH'),
             ('FR', 'MH'), ('LH', 'RH'), ('RH', 'LH')]
    four = frame[frame['task'] == '4class']
    methods = _order(four['method'])
    values = np.array([[four.loc[four['method'] == m, f'conf_{t}_to_{p}'].mean()
                        for t, p in pairs] for m in methods])
    fig, ax = _figure(figsize=(8.4, 0.5 * len(methods) + 1.6))
    im = _heatmap(ax, values, methods, [f'{t}→{p}' for t, p in pairs], _SEQUENTIAL,
                  plt.Normalize(0, max(0.3, float(np.nanmax(values)))))
    fig.colorbar(im, ax=ax, fraction=0.03).ax.tick_params(labelsize=7, colors=_INK_2)
    ax.set_title('Four-class confusion rates P(predicted | true), mean of subjects',
                 fontsize=8, color=_INK)
    fig.tight_layout()
    _savefig(fig, out / 'multiclass_key_confusions.png', paths)
    plt.close(fig)

    # 5. the recentering question: +drct against plain, and against the baseline
    sets = _comparison_sets(four['method'].unique(), protocol)
    alignment = sets['alignment'] + sets.get('bound', [])
    if alignment:
        fig, ax = _figure(figsize=(max(9.0, 1.3 * len(alignment)), 4.4))
        wide = four.pivot(index='subject', columns='method', values='balanced_accuracy')
        rng = np.random.default_rng(2)
        labels = []
        for x, (method, reference) in enumerate(alignment):
            d = (wide[method] - wide[reference]).dropna().to_numpy()
            stats = paired_summary(d)
            _strip(ax, x, d, rng, signed=True, label=f"{stats['mean']:+.3f}")
            labels.append(f'{method}\nminus {reference}\n{stats["k_pos"]}/{stats["n"]} up')
        ax.axhline(0, color=_AXIS, linewidth=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_xlim(-0.6, len(labels) - 0.2)
        ax.set_ylabel('difference in balanced accuracy', fontsize=9, color=_INK_2)
        ax.set_title(f'Leak-free per-recording recentering (+drct), four-class  |  {where}',
                     fontsize=9, color=_INK)
        _tidy(ax)
        fig.tight_layout()
        _savefig(fig, out / 'drct_effect.png', paths)
        plt.close(fig)

def _save_binary_figures(frame, paths, out, where, baseline, wide_fig, protocol,
                         comparison):
    """The binary-task, contrast and LORO figures (sections 6-8 of save_figures)."""
    # 6. binary tasks: scores per task, and the group means as one grid. One row of
    # panels per three tasks, so the families present decide the layout.
    binary = [t for t in TASK_ORDER if t != '4class' and t in set(frame['task'])]
    if binary:
        families = list(dict.fromkeys(TASK_FAMILY[t] for t in binary))
        n_grid_rows = int(np.ceil(len(binary) / 3))
        if families == ['hands', 'rest']:
            layout = ('top: hand discrimination  |  bottom: imagery vs Fixated Rest '
                      '(matched)')
        else:
            layout = '  |  '.join(_FAMILY_TITLES[f] for f in families)
        fig, axes = _figure(n_grid_rows, 3, figsize=(max(15.0, 1.1 * wide_fig),
                                                     4.25 * n_grid_rows), sharey=True,
                            squeeze=False)
        for ax, task in zip(axes.ravel(), binary):
            plot_scores(frame, task, ax, baseline=baseline)
            ax.set_title(task.replace('_', ' '), fontsize=9, color=_INK)
        for ax in axes.ravel()[len(binary):]:
            ax.axis('off')
        for row in axes:
            row[0].set_ylabel('balanced accuracy', fontsize=9, color=_INK_2)
        fig.suptitle(f'Binary tasks  |  {layout}  |  chance 0.50  |  {where}', fontsize=10,
                     color=_INK)
        fig.tight_layout()
        _savefig(fig, out / 'binary_balanced_accuracy.png', paths)
        plt.close(fig)

        grid = frame[frame['task'].isin(binary)].groupby(['method', 'task'])[
            'balanced_accuracy'].mean().unstack('task')
        grid = grid.reindex(index=_order(grid.index), columns=binary)
        fig, ax = _figure(figsize=(max(8.4, 1.2 * len(binary) + 1.2), 0.5 * len(grid) + 1.6))
        im = _heatmap(ax, grid.to_numpy(), list(grid.index),
                      [t.replace('_vs_', ' vs ') for t in binary], _SEQUENTIAL,
                      plt.Normalize(0.5, 1.0), fmt='{:.3f}')
        fig.colorbar(im, ax=ax, fraction=0.03).ax.tick_params(labelsize=7, colors=_INK_2)
        for j in range(1, len(binary)):          # a gap between task families
            if TASK_FAMILY[binary[j]] != TASK_FAMILY[binary[j - 1]]:
                ax.axvline(j - 0.5, color=_SURFACE, linewidth=4)
        ax.set_title('Binary balanced accuracy, mean of subjects (chance 0.50)',
                     fontsize=8, color=_INK)
        fig.tight_layout()
        _savefig(fig, out / 'binary_grid.png', paths)
        plt.close(fig)

        fig, axes = _figure(n_grid_rows, 3, figsize=(max(15.0, 1.1 * wide_fig),
                                                     4.0 * n_grid_rows), sharey=True,
                            squeeze=False)
        for ax, task in zip(axes.ravel(), binary):
            plot_deltas(frame, task, ax, reference=baseline)
            ax.set_title(f'{task.replace("_", " ")}: difference from {baseline}',
                         fontsize=9, color=_INK, pad=16)
        for ax in axes.ravel()[len(binary):]:
            ax.axis('off')
        fig.tight_layout()
        _savefig(fig, out / 'binary_deltas.png', paths)
        plt.close(fig)

    # 7. Middle Hand against the natural hands, within each method
    values = contrast_values(frame)
    names = [n for n in CONTRASTS if values[n].notna().any()]
    if names:
        n_panel_rows = int(np.ceil(len(names) / 3))
        fig, axes = _figure(n_panel_rows, 3, figsize=(max(15.0, 1.1 * wide_fig),
                                                      4.25 * n_panel_rows), sharey=False,
                            squeeze=False)
        for ax, name in zip(axes.ravel(), names):
            wide = values[name].unstack('method')
            methods = _order(wide.columns)
            rng = np.random.default_rng(3)
            for x, method in enumerate(methods):
                d = wide[method].dropna().to_numpy()
                _strip(ax, x, d, rng, signed=True, label=f'{np.mean(d):+.3f}')
            ax.axhline(0, color=_AXIS, linewidth=1)
            ax.set_xticks(range(len(methods)))
            ax.set_xticklabels(methods, rotation=35, ha='right', fontsize=7)
            ax.set_xlim(-0.6, len(methods) + 0.15)   # the last column's label must fit
            ax.set_title(CONTRASTS[name][0], fontsize=8, color=_INK)
            _tidy(ax)
        for ax in axes.ravel()[len(names):]:
            ax.axis('off')
        fig.suptitle('Middle Hand against the natural hands, within each method '
                     '(per subject; positive = MH higher)', fontsize=10, color=_INK)
        fig.tight_layout()
        _savefig(fig, out / 'mh_vs_hands_contrasts.png', paths)
        plt.close(fig)

    # 8. LORO only: what each method loses when the test block is one it never saw
    if comparison is not None and not comparison.empty:
        tasks = [t for t in TASK_ORDER if t in set(comparison['task'])]
        fig, ax = _figure(figsize=(1.3 * len(tasks) + 4, 0.42 * len(METHOD_ORDER) + 1.8))
        grid = comparison.pivot(index='method', columns='task', values='change_mean')
        grid = grid.reindex(index=_order(grid.index), columns=tasks)
        k_pos = comparison.pivot(index='method', columns='task', values='change_k_pos')
        k_pos = k_pos.reindex(index=grid.index, columns=tasks)
        n = comparison.pivot(index='method', columns='task', values='change_n')
        n = n.reindex(index=grid.index, columns=tasks)
        notes = [[f'{int(k_pos.iat[i, j])}/{int(n.iat[i, j])} up'
                  if np.isfinite(grid.iat[i, j]) else '' for j in range(len(tasks))]
                 for i in range(len(grid))]
        bound = max(0.05, float(np.nanmax(np.abs(grid.to_numpy()))))
        im = _heatmap(ax, grid.to_numpy(), list(grid.index),
                      [t.replace('_vs_', ' vs ') for t in tasks], _DIVERGING,
                      TwoSlopeNorm(0, -bound, bound), fmt='{:+.3f}', annotations=notes)
        fig.colorbar(im, ax=ax, fraction=0.03).ax.tick_params(labelsize=7, colors=_INK_2)
        ax.set_title('Balanced accuracy, held-out recording minus unseen trials '
                     '(mean over subjects; k/N subjects better under LORO)',
                     fontsize=8, color=_INK)
        fig.tight_layout()
        _savefig(fig, out / 'within_vs_loro.png', paths)
        plt.close(fig)
