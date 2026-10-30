#%%
"""
One decoder, four evaluation protocols, and the confusion matrices behind each.

WHY THIS EXISTS. "Cross-validated accuracy" means four different things here, and the
differences are larger than the differences between classifiers. A model tested on
trials drawn from the same recordings it trained on sees roughly 0.66; hold out a whole
recording and it sees 0.58; hold out the person entirely and it sees 0.44. Quoting one
number without saying which protocol produced it is the easiest way to overstate what
the system does, so this module computes all four the same way, from the same epochs,
changing only the fold structure.

    within-10       10 folds (RepeatedStratifiedKFold 5x2), trials held out
    within-matched  n_recordings folds, trials held out
    cross           n_recordings folds, a whole RECORDING held out
    loso            n_subjects folds, a whole SUBJECT held out - never trained on

`within-10` is the repo's standard CV (analysis_common.CV_N_SPLITS / CV_N_REPEATS), so
it is comparable with everything else in Analysis/. `within-matched` exists because
`cross` cannot have ten folds - a subject only has three to five recordings - and a
comparison between schemes with different training-set sizes would confound session
shift with data volume. Matched fold counts are what make `cross` minus `within-matched`
attributable to session shift, and that pairing is `session_batch.make_split`'s own
design, reused here rather than reinvented.

EVERYTHING RUNS IN THE c2u MODE: trained on per-class-centred epochs, tested on
uncentered ones. CenterByClass needs a trial's label, so the live loop cannot centre
what it receives; a mode whose TEST data is centred is a ceiling, not an option.

Reads no cache and writes no cache: both epoch variants are rebuilt in memory, because
the on-disk centered/uncentered caches were built with different AddRefChannel settings
and `load_or_build_epochs` would silently overwrite the shared tree to reconcile them.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import confusion_matrix

from .analysis_common import (CV_N_SPLITS, CV_N_REPEATS, CV_RANDOM_STATE,
                              default_params, subject_params, project_paths,
                              resolve_subject_events, _savefig, _batch_backend)
from .cross_subject import common_channels
from .full_epoch_batch import _sum_fold_cms
from .session_batch import make_split, recording_groups
from .tfr_batch import build_subject_epochs
from .training import classifier_training

PROTOCOLS = ('within-10', 'within-matched', 'cross', 'loso')

PIPELINES = ('ts+FGDA', 'ts+FGDA+rct', 'ts+lda+slda', 'ts+lda+slda+rct')

# Per-subject confusion grids are written only for these: one figure per subject per
# pipeline per protocol would be hundreds of files, and the pair below is the one
# comparison the grids are actually read for.
PER_SUBJECT_PIPELINES = ('ts+lda+slda', 'ts+lda+slda+rct')

CHANCE = 0.25


#%%
# ============================================================
# Data
# ============================================================

def load_subject_variants(subject, params_dict=None, paths=None):
    """
    Both epoch variants for one subject, cropped to the classifier window.

    Returns ``(X_centered, X_uncentered, y, epochs_centered)`` with the arrays as
    float32 - the cohort is sixteen subjects times two variants, and float64 would be
    several GB held at once for no precision that survives the covariance step.

    Built rather than read. ``load_or_build_epochs`` rebuilds AND OVERWRITES the shared
    cache whenever the params it is handed differ from the cached meta, and
    ``default_params`` disagrees with the notebooks on AddRefChannel - which cost this
    cohort's cache once already. Nothing here touches disk.

    Only the two class-centering variants: this comparison is about the protocol
    (within -> cross-recording -> LOSO), and 'trial'/'grand' are a separate question
    that full_epoch_batch's t2t/r2r modes answer. Their omission is deliberate.
    """
    params_dict = params_dict or default_params()
    paths = paths or project_paths()
    tmin = params_dict['classifier_window_s']
    tmax = params_dict['classifier_window_e']

    arrays, reference = {}, None
    for variant, key in (('centered', 'c'), ('uncentered', 'u')):
        subject_p = subject_params(subject, variant, params_dict, paths)
        subject_p['desired_events'] = resolve_subject_events(subject, subject_p, paths)
        epochs = build_subject_epochs(subject, subject_p, paths)
        arrays[key] = epochs.copy().crop(tmin, tmax).get_data().astype(np.float32)
        if reference is None:
            reference = epochs
        else:
            # The two variants are separate preprocessing runs over the same files. If
            # their trial order ever diverged, every cross-variant score would be
            # comparing one trial's features against another's label, silently.
            assert np.array_equal(reference.events[:, 2], epochs.events[:, 2]), \
                f"{subject}: centered and uncentered variants are not trial-aligned"

    labels = {code: name for name, code in reference.event_id.items()}
    y = np.array([labels[code] for code in reference.events[:, 2]])
    return arrays['c'], arrays['u'], y, reference


def load_cohort_variants(subjects, params_dict=None, paths=None):
    """Both variants for every subject, built once. ``{subject: (X_c, X_u, y, epochs)}``.

    Preprocessing a subject costs about fifteen seconds per variant, so the within-subject
    protocols and LOSO sharing one dict is the difference between one pass over the cohort
    and two. A subject that fails to build is reported and omitted rather than aborting the
    batch - the same contract the batch modules use.
    """
    loaded = {}
    for subject in subjects:
        try:
            loaded[subject] = load_subject_variants(subject, params_dict, paths)
        except Exception as err:
            print(f"  [{subject}] SKIPPED: {type(err).__name__}: {err}", flush=True)
    return loaded


#%%
# ============================================================
# Folds
# ============================================================

def subject_folds(protocol, epochs, subject=''):
    """
    ``(folds, n_expected)`` for one subject under one within-subject protocol.

    ``n_expected`` is what the fold count MUST be, and is asserted by the caller: a
    silently short fold list would look like a slightly noisier result rather than a
    broken protocol.
    """
    events = epochs.events
    n_recordings = len(np.unique(recording_groups(epochs, subject)))
    if protocol == 'within-10':
        cv = RepeatedStratifiedKFold(n_splits=CV_N_SPLITS, n_repeats=CV_N_REPEATS,
                                     random_state=CV_RANDOM_STATE)
        folds = list(cv.split(np.zeros((len(events), 1)), events[:, 2]))
        return folds, CV_N_SPLITS * CV_N_REPEATS
    if protocol == 'within-matched':
        folds, _ = make_split('within', epochs, events, subject)
        return folds, n_recordings
    if protocol == 'cross':
        folds, _ = make_split('cross', epochs, events, subject)
        return folds, n_recordings
    raise ValueError(f"{protocol!r} is not a within-subject protocol; "
                     f"'loso' is built across subjects by run_loso")


def _assert_cross_folds(folds, groups, subject):
    """A cross fold must hold out exactly one recording, and not train on it."""
    for train_idx, test_idx in folds:
        held = set(groups[test_idx])
        assert len(held) == 1, f"{subject}: a cross fold spans recordings {held}"
        assert not (held & set(groups[train_idx])), \
            f"{subject}: held-out recording {held} also appears in training"


#%%
# ============================================================
# Evaluation
# ============================================================

def _score_fold(X_train, y_train, X_test, y_test, pipeline, params_dict):
    """Fit one fold and return ``(accuracy, (cm, classes))``."""
    fold_params = dict(params_dict, pipeline_name=pipeline,
                       events_trigger_dict={name: name for name in np.unique(y_train)})
    clf, _, _ = classifier_training(X_train, y_train, fold_params)
    predicted = clf.predict(X_test)
    classes = list(clf.classes_)
    cm = confusion_matrix(y_test, predicted, labels=classes)
    assert cm.sum() == len(y_test), 'confusion matrix lost trials'
    return float(np.mean(predicted == y_test)), (cm, classes)


def run_within_subject(subjects=None, protocols=('within-10', 'within-matched', 'cross'),
                       pipelines=PIPELINES, params_dict=None, paths=None,
                       variants=None):
    """
    Every within-subject protocol x pipeline, per subject. Returns a list of entries.

    Trained on the centred variant and tested on the uncentered one (c2u) - see the
    module docstring for why the alternative is a ceiling rather than an option.
    """
    params_dict = params_dict or default_params()
    paths = paths or project_paths()
    subjects = list(subjects)
    entries = []

    for subject in subjects:
        try:
            X_c, X_u, y, epochs = (variants[subject] if variants is not None
                                   else load_subject_variants(subject, params_dict, paths))
        except Exception as err:                     # a bad subject is skipped, never fatal
            print(f"  [{subject}] SKIPPED: {type(err).__name__}: {err}")
            continue
        groups = recording_groups(epochs, subject)
        print(f"\n[{subject}] {len(y)} trials, {len(epochs.ch_names)} channels, "
              f"{len(np.unique(groups))} recordings", flush=True)

        for protocol in protocols:
            folds, n_expected = subject_folds(protocol, epochs, subject)
            assert len(folds) == n_expected, \
                f"{subject}/{protocol}: {len(folds)} folds, expected {n_expected}"
            if protocol == 'cross':
                _assert_cross_folds(folds, groups, subject)

            for pipeline in pipelines:
                accs, cms = [], []
                for train_idx, test_idx in folds:
                    acc, cm = _score_fold(X_c[train_idx], y[train_idx],
                                          X_u[test_idx], y[test_idx],
                                          pipeline, params_dict)
                    accs.append(acc)
                    cms.append(cm)
                entries.append({'subject': subject, 'protocol': protocol,
                                'pipeline': pipeline, 'fold_accuracies': accs,
                                'fold_confusion_matrices': cms,
                                'n_trials': int(len(y)),
                                'n_channels': int(len(epochs.ch_names))})
            print(f"  {protocol:<15} " + '  '.join(
                f"{p.split('+', 1)[-1]}:{np.mean(entries[-len(pipelines) + i]['fold_accuracies']):.3f}"
                for i, p in enumerate(pipelines)), flush=True)
    return entries


def run_loso(subjects, pipelines=PIPELINES, params_dict=None, paths=None,
             held_out=None, variants=None):
    """
    Leave-one-SUBJECT-out: the held-out subject contributes nothing to training.

    This is the protocol that answers "what does a new user get before any calibration",
    and the only one here whose training set never contains the person being scored -
    a distinction worth keeping sharp, since `cross` also reads as "cross-something".

    Pooling needs one more reconciliation than the within-subject protocols: subjects
    drop different bad electrodes, so only the channels common to all of them are
    usable, taken in a fixed order because features are positional.
    """
    params_dict = params_dict or default_params()
    paths = paths or project_paths()
    per_subject, epochs_by_subject = {}, {}
    for subject in subjects:
        try:
            X_c, X_u, y, epochs = (variants[subject] if variants is not None
                                   else load_subject_variants(subject, params_dict, paths))
        except Exception as err:
            print(f"  [{subject}] SKIPPED: {type(err).__name__}: {err}")
            continue
        per_subject[subject] = (X_c, X_u, y)
        epochs_by_subject[subject] = epochs

    channels = common_channels(epochs_by_subject)
    print(f"\n[loso] {len(per_subject)} subjects, {len(channels)} shared channels",
          flush=True)
    picks = {s: [epochs_by_subject[s].ch_names.index(ch) for ch in channels]
             for s in per_subject}

    X_c = np.concatenate([per_subject[s][0][:, picks[s], :] for s in per_subject])
    X_u = np.concatenate([per_subject[s][1][:, picks[s], :] for s in per_subject])
    y = np.concatenate([per_subject[s][2] for s in per_subject])
    ids = np.concatenate([np.full(len(per_subject[s][2]), s) for s in per_subject])
    print(f"[loso] {len(y)} pooled trials, {X_c.shape[1]} channels", flush=True)

    entries = []
    for subject in (held_out if held_out is not None else list(per_subject)):
        test = ids == subject
        assert test.sum() and not np.array_equal(test, np.ones_like(test, dtype=bool)), \
            f"loso fold for {subject} is empty or the whole cohort"
        assert subject not in set(ids[~test]), \
            f"{subject} appears in its own LOSO training set"
        for pipeline in pipelines:
            acc, cm = _score_fold(X_c[~test], y[~test], X_u[test], y[test],
                                  pipeline, params_dict)
            entries.append({'subject': subject, 'protocol': 'loso',
                            'pipeline': pipeline, 'fold_accuracies': [acc],
                            'fold_confusion_matrices': [cm],
                            'n_trials': int(test.sum()),
                            'n_channels': int(X_c.shape[1])})
        print(f"  [{subject}] trained on {(~test).sum()} trials from "
              f"{len(set(ids[~test]))} other subjects  " + '  '.join(
                  f"{p.split('+', 1)[-1]}:{entries[-len(pipelines) + i]['fold_accuracies'][0]:.3f}"
                  for i, p in enumerate(pipelines)), flush=True)
    return entries


#%%
# ============================================================
# Metrics
# ============================================================

def entry_metrics(entry):
    """Accuracy, macro F1 and balanced accuracy for one entry.

    The F1 and balanced accuracy come from the POOLED confusion matrix rather than an
    average of per-fold scores: a fold holding one recording can miss a class entirely,
    and averaging an undefined per-fold F1 is worse than computing one from the summed
    counts. Same convention as full_epoch_batch._entry_metrics.
    """
    accs = np.asarray(entry['fold_accuracies'], dtype=float)
    metrics = {'acc_mean': float(accs.mean()),
               'acc_sd': float(accs.std(ddof=1)) if len(accs) > 1 else float('nan'),
               'n_folds': int(len(accs))}
    summed = _sum_fold_cms(entry['fold_confusion_matrices'])
    if summed is not None:
        cm, _ = summed
        with np.errstate(invalid='ignore', divide='ignore'):
            precision = np.diag(cm) / cm.sum(axis=0)
            recall = np.diag(cm) / cm.sum(axis=1)
            f1 = 2 * precision * recall / (precision + recall)
        metrics['f1_macro'] = float(np.nanmean(np.where(np.isnan(f1), 0.0, f1)))
        metrics['bal_acc'] = float(np.nanmean(recall))
    return metrics


def pooled_confusion(entries):
    """Sum every entry's fold confusion matrices into one ``(cm, classes)``."""
    cms = [cm for entry in entries for cm in entry['fold_confusion_matrices']]
    return _sum_fold_cms(cms)


#%%
# ============================================================
# Figures
# ============================================================

def _draw_confusion(ax, cm, classes, title, annotate=True, show_y=True):
    """One row-normalised confusion matrix on a given axis.

    Row-normalised on purpose: FixatedRest has about half the trials of each hand
    class, so a raw-count matrix reads as a picture of the class distribution rather
    than of the confusions.
    """
    cm = np.asarray(cm, dtype=float)
    normed = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(normed, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(classes)))
    # them puts each panel's labels on top of its neighbour's cells.
    ax.set_yticklabels(classes if show_y else [], fontsize=8)
    # Only the leftmost panel of a row gets class names down the side; repeating
    if annotate:
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f'{normed[i, j]:.2f}', ha='center', va='center',
                        fontsize=7,
                        color='white' if normed[i, j] > 0.5 else 'black')
    ax.set_title(title, fontsize=9)
    return im


def save_protocol_confusion(entries, protocol, out_dir, pipelines=PIPELINES,
                            paths=None):
    """One figure per protocol: a panel per pipeline, pooled over subjects and folds."""
    paths = paths or project_paths()
    panels = [(p, [e for e in entries
                   if e['protocol'] == protocol and e['pipeline'] == p])
              for p in pipelines]
    panels = [(p, es) for p, es in panels if es]
    if not panels:
        return None

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4))
    axes = np.atleast_1d(axes)
    im = None
    for column, (ax, (pipeline, subset)) in enumerate(zip(axes, panels)):
        cm, classes = pooled_confusion(subset)
        # One value per SUBJECT, not one per fold: subjects have three to five
        # recordings, so pooling folds would weight them unequally and the figure
        # would disagree with protocols_summary.csv for exactly those protocols.
        accs = np.array([np.mean(e['fold_accuracies']) for e in subset])
        merged = {'fold_accuracies': accs,
                  'fold_confusion_matrices': [(cm, classes)]}
        stats = entry_metrics(merged)
        im = _draw_confusion(ax, cm, classes,
                             f"{pipeline}\nacc {stats['acc_mean']:.3f}  "
                             f"F1 {stats['f1_macro']:.3f}", show_y=(column == 0))
    axes[0].set_ylabel('True label')
    for ax in axes:
        ax.set_xlabel('Predicted label')
    n_subjects = len({e['subject'] for e in entries if e['protocol'] == protocol})
    fig.suptitle(f"{protocol}  |  {n_subjects} subjects  |  "
                 f"row-normalised, chance {CHANCE:.2f}", fontsize=11)
    fig.colorbar(im, ax=list(axes), fraction=0.025)
    _savefig(fig, out_dir / f'confusion_{protocol}.png', paths)
    plt.close(fig)
    return out_dir / f'confusion_{protocol}.png'


def save_per_subject_confusion(entries, protocol, pipeline, out_dir, paths=None):
    """A grid of per-subject confusion matrices for one protocol and pipeline."""
    paths = paths or project_paths()
    subset = sorted((e for e in entries
                     if e['protocol'] == protocol and e['pipeline'] == pipeline),
                    key=lambda e: e['subject'])
    if not subset:
        return None
    n_cols = min(4, len(subset))
    n_rows = int(np.ceil(len(subset) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.4 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for position, (ax, entry) in enumerate(zip(axes, subset)):
        cm, classes = _sum_fold_cms(entry['fold_confusion_matrices'])
        stats = entry_metrics(entry)
        _draw_confusion(ax, cm, classes,
                        f"{entry['subject']}  {stats['acc_mean']:.3f}",
                        annotate=False, show_y=(position % n_cols == 0))
    for ax in axes[len(subset):]:
        ax.axis('off')
    fig.suptitle(f"{protocol}  |  {pipeline}  |  per subject, row-normalised, "
                 f"chance {CHANCE:.2f}", fontsize=11)
    fig.tight_layout()
    name = f"confusion_{protocol}_{pipeline.replace('+', '-')}.png"
    _savefig(fig, out_dir / name, paths)
    plt.close(fig)
    return out_dir / name


#%%
# ============================================================
# Batch
# ============================================================

def _serialize(entries):
    """Entries as JSON-safe dicts, confusion matrices included."""
    out = []
    for entry in entries:
        record = {k: v for k, v in entry.items() if k != 'fold_confusion_matrices'}
        record['fold_accuracies'] = [float(a) for a in entry['fold_accuracies']]
        record['fold_confusion_matrices'] = [
            {'cm': np.asarray(cm).tolist(), 'classes': list(classes)}
            for cm, classes in entry['fold_confusion_matrices']]
        record.update(entry_metrics(entry))
        out.append(record)
    return out


def load_entries(path):
    """Entries back from ``protocols_entries.json``, ready for the figure functions.

    Redrawing is then free: the fits are the expensive part and they are already in
    the file, so a change to a figure does not mean re-running the cohort.
    """
    import json as _json
    raw = _json.loads(Path(path).read_text())
    for record in raw:
        record['fold_confusion_matrices'] = [
            (np.asarray(item['cm']), item['classes'])
            for item in record['fold_confusion_matrices']]
    return raw


def summarize(entries, pipelines=PIPELINES):
    """A tidy frame, one row per protocol x pipeline, with the per-subject spread."""
    rows = []
    by_cell = defaultdict(list)
    for entry in entries:
        by_cell[(entry['protocol'], entry['pipeline'])].append(entry)
    for (protocol, pipeline), subset in by_cell.items():
        per_subject = np.array([np.mean(e['fold_accuracies']) for e in subset])
        cm, classes = pooled_confusion(subset)
        stats = entry_metrics({'fold_accuracies': per_subject,
                               'fold_confusion_matrices': [(cm, classes)]})
        rows.append({'protocol': protocol, 'pipeline': pipeline,
                     'n_subjects': len(subset),
                     'acc_mean': stats['acc_mean'],
                     'acc_sd_across_subjects': stats['acc_sd'],
                     'f1_macro': stats['f1_macro'],
                     'bal_acc': stats['bal_acc'],
                     'acc_min': float(per_subject.min()),
                     'acc_max': float(per_subject.max())})
    order = {p: i for i, p in enumerate(PROTOCOLS)}
    frame = pd.DataFrame(rows)
    return frame.sort_values(['protocol', 'pipeline'],
                             key=lambda col: col.map(order) if col.name == 'protocol'
                             else col).reset_index(drop=True)


def run_protocol_batch(subjects, pipelines=PIPELINES, protocols=PROTOCOLS,
                       params_dict=None, paths=None, label=None, save_figs=True,
                       per_subject_pipelines=PER_SUBJECT_PIPELINES):
    """
    Every protocol for every subject, then the figures and the summary.

    Writes only under ``Analysis/<label>/Protocols/`` - a new subtree that shares the
    epoch cache with nothing and overwrites no existing summary.
    """
    params_dict = params_dict or default_params()
    paths = paths or project_paths(label=label, params_dict=params_dict,
                                   analysis='Protocols')
    print(f"output: {paths.out.relative_to(paths.root)}")

    within = [p for p in protocols if p != 'loso']
    entries = []
    # One pass over the cohort; both phases read the same arrays.
    variants = load_cohort_variants(subjects, params_dict, paths)
    if within:
        entries += run_within_subject(subjects, within, pipelines, params_dict, paths,
                                      variants=variants)
    if 'loso' in protocols:
        entries += run_loso(subjects, pipelines, params_dict, paths, variants=variants)

    (paths.metrics_group).mkdir(parents=True, exist_ok=True)
    json_path = paths.metrics_group / 'protocols_entries.json'
    json_path.write_text(json.dumps(_serialize(entries), indent=1))
    frame = summarize(entries, pipelines)
    frame.to_csv(paths.metrics_group / 'protocols_summary.csv', index=False)
    print(f"  wrote {json_path.relative_to(paths.root)} and protocols_summary.csv")

    if save_figs:
        with _batch_backend('Agg'):
            by_subject_dir = paths.figures / 'by_subject'
            by_subject_dir.mkdir(parents=True, exist_ok=True)
            for protocol in protocols:
                save_protocol_confusion(entries, protocol, paths.figures,
                                        pipelines, paths)
                for pipeline in per_subject_pipelines:
                    save_per_subject_confusion(entries, protocol, pipeline,
                                               by_subject_dir, paths)

    print('\n' + frame.to_string(index=False))
    return entries, frame


#%%
# ============================================================
# Calibration sweep
# ============================================================

# Calibration sizes, PER CLASS: 0, 2, 5, 10 and 20 trials of each of the four classes.
# Per class rather than in total because cal-only at five trials TOTAL cannot fit a
# four-class model at all, and a curve whose first points are undefined is worse than
# one that starts later.
K_PER_CLASS = (0, 2, 3, 5, 10, 20)

CALIBRATION_PIPELINES = ('ts+lda+slda', 'ts+lda+slda+rct')


def chronological_calibration(y, k_per_class):
    """The earliest ``k_per_class`` trials of each class, in recording order.

    A PREFIX PER CLASS, not a global prefix. Trials are stored chronologically -
    recordings contiguous, onsets increasing within each - so walking rows in order is
    walking time in order. A strict global prefix would instead inherit whatever class
    order the paradigm happened to use and hand the curve a class imbalance to explain
    away; a real calibration block cycles through the classes, which is what this is.

    Returns fewer than the quota when the subject lacks the trials; the caller checks.
    """
    counts, chosen = defaultdict(int), []
    for index, label in enumerate(y):
        if counts[label] < k_per_class:
            counts[label] += 1
            chosen.append(index)
    return np.array(chosen, dtype=int)


def random_calibration(y, k_per_class, rng):
    """``k_per_class`` trials of each class, drawn at random.

    The optimistic counterpart of the chronological selection: it can pick trials
    recorded AFTER the ones it is later tested on, which no real session can do. Kept
    as a sensitivity check on how much that flatters the result.
    """
    chosen = []
    for label in np.unique(y):
        candidates = np.where(y == label)[0]
        take = min(k_per_class, len(candidates))
        chosen.extend(rng.choice(candidates, size=take, replace=False))
    return np.array(sorted(chosen), dtype=int)


def _pooled_plus_calibration(X_pool, y_pool, X_cal, y_cal, n_donors, random_state,
                             weight_ratio=1.0):
    """Pool and calibration as one training set, with calibration upweighted.

    Twenty calibration trials against 2600 pooled ones is 0.8% of the data and would
    change nothing, so the calibration set is given the total mass of one average donor
    subject - the target counts for as much as any single person in the pool.

    Weighting is by DUPLICATION (``resample_by_weights``) because TangentSpace and FGDA
    accept no sample_weight. That helper normalises back to roughly the original size,
    so upweighting calibration displaces pooled trials rather than adding to them; the
    pool keeps about (n_donors - 1) / n_donors of its mass.
    """
    from .training import resample_by_weights
    X = np.concatenate([X_pool, X_cal])
    y = np.concatenate([y_pool, y_cal])
    # weight_ratio is in units of "one average donor subject": 1.0 gives the target
    # the same mass as any single donor, n_donors gives it the mass of the entire pool.
    cal_mass = weight_ratio * len(X_pool) / max(n_donors, 1)
    weights = np.concatenate([np.ones(len(X_pool)),
                              np.full(len(X_cal), cal_mass / len(X_cal))])
    return resample_by_weights(X, y, weights, random_state=random_state)


def run_calibration_sweep(subjects, pipelines=CALIBRATION_PIPELINES,
                          k_per_class=K_PER_CLASS, params_dict=None, paths=None,
                          variants=None, n_random_repeats=3,
                          random_pipelines=('ts+lda+slda+rct',), random_state=22,
                          weight_ratio=1.0):
    """
    How many of the target subject's own trials are worth borrowing fifteen others for?

    Three conditions per (subject, K, draw), all scored on the SAME held-out trials:

        pooled-only  the donors alone, target unseen - the K=0 reference
        cal-only     the K calibration trials alone
        pooled+cal   both, with calibration upweighted

    ``pooled-only`` is fitted once per subject and pipeline rather than once per cell:
    its model depends on neither K nor the draw, only the test set does. That is most
    of what keeps this run near two hours instead of six.

    The chronological scheme runs one deterministic draw per K for every pipeline; the
    random scheme runs ``n_random_repeats`` draws for ``random_pipelines`` only.

    Training data is the CENTRED variant and test data the UNCENTERED one (c2u), as
    everywhere else in this module - including the calibration trials, which are
    training data.
    """
    from .training import classifier_training as _train
    params_dict = params_dict or default_params()
    paths = paths or project_paths()
    variants = variants or load_cohort_variants(subjects, params_dict, paths)
    available = [s for s in subjects if s in variants]

    channels = common_channels({s: variants[s][3] for s in available})
    picks = {s: [variants[s][3].ch_names.index(ch) for ch in channels]
             for s in available}
    print(f"\n[calibration] {len(available)} subjects, {len(channels)} shared channels",
          flush=True)

    entries = []
    for target in available:
        donors = [s for s in available if s != target]
        X_pool = np.concatenate([variants[s][0][:, picks[s], :] for s in donors])
        y_pool = np.concatenate([variants[s][2] for s in donors])
        assert target not in set(donors), 'the target subject is in its own pool'

        X_target_c = variants[target][0][:, picks[target], :]   # centred: for training
        X_target_u = variants[target][1][:, picks[target], :]   # uncentered: for testing
        y_target = variants[target][2]
        classes = sorted(np.unique(y_target))
        print(f"\n[{target}] {len(y_target)} own trials, pool {len(y_pool)} from "
              f"{len(donors)} donors", flush=True)

        # One pooled fit per pipeline, reused for every K and every draw.
        pooled_models = {}
        for pipeline in pipelines:
            pool_params = dict(params_dict, pipeline_name=pipeline,
                               events_trigger_dict={n: n for n in np.unique(y_pool)})
            pooled_models[pipeline], _, _ = _train(X_pool, y_pool, pool_params)

        draws = [('chronological', 0, tuple(pipelines))]
        draws += [('random', r, tuple(random_pipelines)) for r in range(n_random_repeats)]

        for scheme, repeat, scheme_pipelines in draws:
            rng = np.random.RandomState(random_state + repeat)
            for k in k_per_class:
                if k == 0:
                    cal_idx = np.array([], dtype=int)
                elif scheme == 'chronological':
                    cal_idx = chronological_calibration(y_target, k)
                else:
                    cal_idx = random_calibration(y_target, k, rng)
                if k and len(cal_idx) < k * len(classes):
                    continue                    # subject lacks the quota for this K
                test_idx = np.setdiff1d(np.arange(len(y_target)), cal_idx)
                assert not (set(cal_idx.tolist()) & set(test_idx.tolist())), \
                    'calibration leaked into the test set'
                assert len(test_idx) > 0, 'calibration consumed every trial'
                y_test = y_target[test_idx]

                for pipeline in scheme_pipelines:
                    cal_params = dict(params_dict, pipeline_name=pipeline,
                                      events_trigger_dict={n: n for n in classes})
                    predictions = {
                        'pooled-only': pooled_models[pipeline].predict(X_target_u[test_idx])}
                    if k:
                        cal_only, _, _ = _train(X_target_c[cal_idx], y_target[cal_idx],
                                                cal_params)
                        predictions['cal-only'] = cal_only.predict(X_target_u[test_idx])
                        X_mix, y_mix = _pooled_plus_calibration(
                            X_pool, y_pool, X_target_c[cal_idx], y_target[cal_idx],
                            len(donors), random_state + repeat,
                            weight_ratio=weight_ratio)
                        mixed, _, _ = _train(X_mix, y_mix, cal_params)
                        predictions['pooled+cal'] = mixed.predict(X_target_u[test_idx])
                    else:
                        # Nothing to add, so the mixture IS the pool. Recorded rather
                        # than skipped so the curve has a K=0 point in every condition.
                        predictions['pooled+cal'] = predictions['pooled-only']

                    for condition, predicted in predictions.items():
                        entries.append({
                            'subject': target, 'pipeline': pipeline, 'scheme': scheme,
                            'repeat': int(repeat), 'k_per_class': int(k),
                            'condition': condition,
                            'weight_ratio': float(weight_ratio),
                            'n_calibration': int(len(cal_idx)),
                            'n_test': int(len(test_idx)),
                            'fold_accuracies': [float(np.mean(predicted == y_test))],
                            'fold_confusion_matrices': [
                                (confusion_matrix(y_test, predicted, labels=classes),
                                 list(classes))]})

                if scheme == 'chronological':
                    shown = {e['condition']: e['fold_accuracies'][0] for e in entries
                             if e['subject'] == target and e['k_per_class'] == k
                             and e['scheme'] == scheme
                             and e['pipeline'] == scheme_pipelines[-1]}
                    print(f"  k={k:<3} n_cal={len(cal_idx):<3} n_test={len(test_idx):<4} "
                          + '  '.join(f'{c}:{a:.3f}' for c, a in shown.items()),
                          flush=True)
    return entries


def summarize_calibration(entries):
    """One row per scheme x pipeline x condition x K, averaged over subjects.

    Per-subject means first, then the average over subjects: repeats and unequal test
    sizes must not let one subject count more than another.
    """
    per_subject = defaultdict(list)
    for entry in entries:
        key = (entry['scheme'], entry['pipeline'], entry['condition'],
               entry['k_per_class'], entry['subject'])
        per_subject[key].append(np.mean(entry['fold_accuracies']))

    by_cell = defaultdict(list)
    for (scheme, pipeline, condition, k, _subject), accs in per_subject.items():
        by_cell[(scheme, pipeline, condition, k)].append(float(np.mean(accs)))

    rows = []
    for (scheme, pipeline, condition, k), accs in by_cell.items():
        accs = np.asarray(accs)
        rows.append({'scheme': scheme, 'pipeline': pipeline, 'condition': condition,
                     'k_per_class': k, 'n_subjects': len(accs),
                     'acc_mean': float(accs.mean()),
                     'acc_sem': float(accs.std(ddof=1) / np.sqrt(len(accs)))
                     if len(accs) > 1 else float('nan')})
    return (pd.DataFrame(rows)
            .sort_values(['scheme', 'pipeline', 'condition', 'k_per_class'])
            .reset_index(drop=True))


CONDITION_STYLE = {'pooled-only': ('tab:gray', 'o', '--'),
                   'cal-only': ('tab:orange', 's', '-'),
                   'pooled+cal': ('tab:blue', '^', '-')}


def save_calibration_curve(entries, pipeline, out_dir, paths=None,
                           within_reference=None):
    """Accuracy against calibration size, one panel per selection scheme."""
    paths = paths or project_paths()
    frame = summarize_calibration([e for e in entries if e['pipeline'] == pipeline])
    schemes = [s for s in ('chronological', 'random') if s in set(frame['scheme'])]
    if not schemes:
        return None

    fig, axes = plt.subplots(1, len(schemes), figsize=(6.0 * len(schemes), 4.6),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, scheme in zip(axes, schemes):
        panel = frame[frame['scheme'] == scheme]
        for condition, (colour, marker, style) in CONDITION_STYLE.items():
            line = panel[panel['condition'] == condition].sort_values('k_per_class')
            if line.empty:
                continue
            ax.plot(line['k_per_class'], line['acc_mean'], marker=marker,
                    linestyle=style, color=colour, label=condition)
            ax.fill_between(line['k_per_class'],
                            line['acc_mean'] - line['acc_sem'],
                            line['acc_mean'] + line['acc_sem'],
                            color=colour, alpha=0.15)
        ax.axhline(CHANCE, color='black', linewidth=0.8, linestyle=':')
        ax.text(0.02, CHANCE + 0.008, f'chance {CHANCE:.2f}', fontsize=7,
                transform=ax.get_yaxis_transform())
        if within_reference is not None:
            ax.axhline(within_reference, color='tab:green', linewidth=0.8,
                       linestyle='-.')
            ax.text(0.02, within_reference + 0.008,
                    f'within-subject {within_reference:.3f}', fontsize=7,
                    color='tab:green', transform=ax.get_yaxis_transform())
        ax.set_title(f'{scheme} calibration', fontsize=10)
        ax.set_xlabel('labelled calibration trials per class')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('accuracy on the held-out trials')
    axes[0].legend(fontsize=8, loc='lower right')
    n_subjects = len({e['subject'] for e in entries})
    fig.suptitle(f'{pipeline}  |  {n_subjects} subjects  |  '
                 f'shaded band is SEM across subjects', fontsize=11)
    fig.tight_layout()
    name = f"calibration_curve_{pipeline.replace('+', '-')}.png"
    _savefig(fig, out_dir / name, paths)
    plt.close(fig)
    return out_dir / name


def save_calibration_confusion(entries, pipeline, out_dir, paths=None, scheme='chronological'):
    """Confusion at the largest K: which classes the calibration trials actually buy."""
    paths = paths or project_paths()
    subset = [e for e in entries if e['pipeline'] == pipeline and e['scheme'] == scheme]
    if not subset:
        return None
    k_max = max(e['k_per_class'] for e in subset)
    panels = []
    for condition in ('pooled-only', 'cal-only', 'pooled+cal'):
        cells = [e for e in subset
                 if e['condition'] == condition and e['k_per_class'] == k_max]
        if cells:
            panels.append((condition, cells))
    if not panels:
        return None

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4))
    axes = np.atleast_1d(axes)
    im = None
    for column, (ax, (condition, cells)) in enumerate(zip(axes, panels)):
        cm, classes = pooled_confusion(cells)
        acc = np.mean([np.mean(e['fold_accuracies']) for e in cells])
        im = _draw_confusion(ax, cm, classes, f'{condition}\nacc {acc:.3f}',
                             show_y=(column == 0))
        ax.set_xlabel('Predicted label')
    axes[0].set_ylabel('True label')
    fig.suptitle(f'{pipeline}  |  {scheme}, {k_max} calibration trials per class  |  '
                 f'row-normalised, chance {CHANCE:.2f}', fontsize=11)
    fig.colorbar(im, ax=list(axes), fraction=0.025)
    name = f"calibration_confusion_{pipeline.replace('+', '-')}.png"
    _savefig(fig, out_dir / name, paths)
    plt.close(fig)
    return out_dir / name


def run_calibration_batch(subjects, params_dict=None, paths=None, label=None,
                          save_figs=True, within_reference=0.670, **sweep_kwargs):
    """The sweep, then its summary and figures. Writes beside the protocol outputs."""
    params_dict = params_dict or default_params()
    paths = paths or project_paths(label=label, params_dict=params_dict,
                                   analysis='Protocols')
    entries = run_calibration_sweep(subjects, params_dict=params_dict, paths=paths,
                                    **sweep_kwargs)
    paths.metrics_group.mkdir(parents=True, exist_ok=True)
    (paths.metrics_group / 'calibration_entries.json').write_text(
        json.dumps(_serialize(entries), indent=1))
    frame = summarize_calibration(entries)
    frame.to_csv(paths.metrics_group / 'calibration_summary.csv', index=False)

    if save_figs:
        with _batch_backend('Agg'):
            for pipeline in sorted({e['pipeline'] for e in entries}):
                save_calibration_curve(entries, pipeline, paths.figures, paths,
                                       within_reference=within_reference)
                save_calibration_confusion(entries, pipeline, paths.figures, paths)

    print('\n' + frame.to_string(index=False))
    return entries, frame
