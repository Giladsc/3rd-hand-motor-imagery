#%%
"""
Cross-subject decoding: pool every reviewed subject and test on a held-out one.

WHY THIS EXISTS. Every other analysis here trains within a subject, which at this
paradigm's trial count means about 130 trials per fold against a 666-dimensional
tangent vector. The cohort as a whole holds an order of magnitude more data, and the
question this module answers is whether a model trained on OTHER people beats a model
trained on 130 of your own trials - the difference between a system that needs a long
calibration session and one that works out of the box.

WHAT MAKES POOLING POSSIBLE. Two things have to be reconciled before subjects can be
concatenated:

  - CHANNELS. Every subject drops a different set of bad electrodes, so the cached
    epochs are 30 to 36 channels wide. Only their intersection is usable, and it must
    be taken in one fixed order, because a classifier's features are positional.
  - COVARIANCE ORIGIN. Different caps, impedances and days put each subject's
    covariances in a different region of the manifold. Concatenating them raw asks the
    classifier to average over that spread. ``RiemannianRecentering`` applied PER
    SUBJECT maps every subject's cloud to the same origin first, which is the step
    that makes pooled training work at all rather than merely run.

Evaluation is leave-one-subject-out: the held-out subject contributes nothing to
training, so the score is what a new user would get before any calibration.
"""

import numpy as np
import mne

from .analysis_common import (default_params, project_paths, _cache_paths,
                              DESIRED_EVENTS)
from .training import classifier_training
from .preprocessing import augment_data


def common_channels(epochs_by_subject):
    """
    The channels every subject has, in a fixed order.

    Ordered by the first subject's channel order rather than by ``set`` iteration:
    set order varies between interpreter runs, and a silently permuted feature axis
    would be invisible in the accuracy and wrong in every saved model.
    """
    subjects = list(epochs_by_subject)
    shared = set.intersection(*(set(ep.ch_names) for ep in epochs_by_subject.values()))
    return [ch for ch in epochs_by_subject[subjects[0]].ch_names if ch in shared]


def load_cohort(subjects, params_dict=None, paths=None, variant='centered',
                tmin=None, tmax=None):
    """
    Every subject's epochs, cropped to the classifier window and reduced to the
    channels they all share. Returns ``(X, y, subject_ids, channels)``.

    ``X`` is (trials, common channels, times); ``y`` holds the string class labels,
    which is what ``classifier_training`` builds its label space from; ``subject_ids``
    says which subject each trial came from, and is what the leave-one-subject-out
    folds and the per-subject recentring both key on.
    """
    params_dict = params_dict or default_params()
    paths = paths or project_paths(params_dict=params_dict)
    tmin = params_dict['classifier_window_s'] if tmin is None else tmin
    tmax = params_dict['classifier_window_e'] if tmax is None else tmax

    # READ-ONLY, deliberately. The obvious thing here is load_or_build_epochs, and it
    # is the wrong thing: it rebuilds and OVERWRITES the shared cache whenever the
    # params it is handed differ from the ones the cache was built with - which cost
    # this cohort's 16 centered .fif files once already, because default_params sets
    # AddRefChannel=True while the notebooks build with False. An evaluation script
    # has no business rewriting several GB of someone else's cache as a side effect,
    # so this reads what is on disk and refuses when it is absent.
    #
    # Cropped as each subject is read, never all-at-once at full length: sixteen
    # subjects of -5..6 s epochs is several GB, the same sixteen cropped to the
    # classifier window is a third of that.
    epochs_by_subject = {}
    missing = []
    for subject in subjects:
        cache = _cache_paths(subject, variant, paths)
        if not cache.epochs.exists():
            missing.append(subject)
            continue
        epochs = mne.read_epochs(cache.epochs, preload=True, verbose='error')
        epochs_by_subject[subject] = epochs.crop(tmin, tmax)
    if missing:
        raise FileNotFoundError(
            f"no cached {variant} epochs for {missing} under {paths.cache}. Build them "
            f"through the normal batch path (run_windowed_batch / run_tfr_batch), which "
            f"owns that cache; this module only reads it.")

    channels = common_channels(epochs_by_subject)
    print(f"[cohort] {len(epochs_by_subject)} subjects, "
          f"{len(channels)} shared channels of "
          f"{sorted({len(ep.ch_names) for ep in epochs_by_subject.values()})}")

    X_parts, y_parts, id_parts = [], [], []
    for subject in list(epochs_by_subject):
        picked = epochs_by_subject.pop(subject).pick(channels)
        labels = {code: name for name, code in picked.event_id.items()}
        X_parts.append(picked.get_data())
        y_parts.append(np.array([labels[c] for c in picked.events[:, 2]]))
        id_parts.append(np.full(len(picked), subject))
        del picked

    X = np.concatenate(X_parts)
    y = np.concatenate(y_parts)
    subject_ids = np.concatenate(id_parts)
    print(f"[cohort] {len(y)} trials, {X.shape[1]} channels, {X.shape[2]} samples; "
          f"classes {dict(zip(*np.unique(y, return_counts=True)))}")
    return X, y, subject_ids, channels


def leave_one_subject_out(X, y, subject_ids, params_dict, held_out=None,
                          augment=False):
    """
    Train on every other subject, score the held-out one. Returns {subject: accuracy}.

    ``held_out`` limits which subjects are scored (all of them by default) - the whole
    cohort still trains each fold either way, so restricting it only saves time, it
    does not change what any reported number means.

    The classifier is whatever ``params_dict['pipeline_name']`` names, so this measures
    pipelines against each other on identical folds. Recentring, if the pipeline has it
    on, happens inside the pipeline per fit and per transform - and because a fold's
    test set is exactly one subject, that transform centres on that subject alone,
    which is the intended per-domain behaviour.
    """
    sfreq = float(params_dict.get('sfreq') or 500.0)
    scores = {}
    for subject in (held_out if held_out is not None else np.unique(subject_ids)):
        test = subject_ids == subject
        X_train, y_train = X[~test], y[~test]
        if augment:
            X_train, y_train = augment_data(params_dict['augmentation_params'],
                                            X_train, y_train, sfreq)
        # classifier_training maps integer trigger codes to names; here the labels are
        # already names, so hand it an identity mapping over the classes present.
        p = dict(params_dict,
                 events_trigger_dict={name: name for name in np.unique(y)})
        clf, _, _ = classifier_training(X_train, y_train, p)
        scores[subject] = float(np.mean(clf.predict(X[test]) == y[test]))
        print(f"  [{subject}] trained on {len(y_train)} trials from "
              f"{len(np.unique(subject_ids[~test]))} subjects -> "
              f"{scores[subject]:.3f} on {test.sum()} held-out trials", flush=True)
    return scores
