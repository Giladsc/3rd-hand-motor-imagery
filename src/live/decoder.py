"""Loading the trained decoder, and enforcing its channel contract.

A trained model is not usable on its own. It is only meaningful together with
the channel list it was fit on and the ``params_dict`` that produced those
channels, because the pipeline that feeds it online must reproduce the offline
one exactly. The three are therefore loaded and validated as one bundle.

WHY THE CONTRACT CHECK EXISTS. A classifier fed the right number of channels in
the wrong order, or with a different montage subset, does not fail - it returns
confident nonsense. The mismatch is silent, and online there is no ground truth
to catch it. So the check runs once, on the first chunk, and raises.
"""

import pickle
from dataclasses import dataclass



@dataclass
class Decoder:
    """A trained classifier together with everything needed to feed it."""

    classifier: object
    picks: list
    """Channel names, IN ORDER, that the classifier was fit on."""
    params_dict: dict
    """The preprocessing parameters used for training - filter band, CSD flag,
    electrode group, reference handling."""
    name: str = ''

    def predict(self, data):
        """Label for one window, shape (1, n_channels, n_samples)."""
        return self.classifier.predict(data)

    @property
    def classes(self):
        """Labels this model can emit, or ``None`` if it does not say.

        Scoring a session against classes the model was never trained on adds
        empty rows that read as failures rather than as absences, so the
        model's own vocabulary is the honest set to score over.
        """
        found = getattr(self.classifier, 'classes_', None)
        return None if found is None else [str(label) for label in found]

    def decision_function(self, data):
        return self.classifier.decision_function(data)

    def predict_proba(self, data):
        return self.classifier.predict_proba(data)

    def assert_channel_contract(self, live_channel_names):
        """Raise unless the live montage matches the trained one exactly.

        Order matters as much as membership: the classifier's spatial filters
        are indexed positionally.
        """
        live = list(live_channel_names)
        trained = list(self.picks)
        if live != trained:
            missing = [c for c in trained if c not in live]
            extra = [c for c in live if c not in trained]
            detail = ''
            if missing:
                detail += '\n  missing online : %s' % missing
            if extra:
                detail += '\n  unexpected     : %s' % extra
            if not missing and not extra:
                detail = '\n  same channels, different ORDER'
            raise RuntimeError(
                'Live channel set does not match the trained model.%s'
                '\n  live  (%d): %s\n  model (%d): %s'
                % (detail, len(live), live, len(trained), trained))
        return True


def _load_artifact(path):
    """Load one artefact, whichever way it was written.

    Training has used both ``pickle.dump`` and ``joblib.dump`` over the
    project's life, and the extension does not always say which. joblib reads
    plain pickles too, so it is tried first and pickle is the fallback.
    """
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        with open(path, 'rb') as handle:
            return pickle.load(handle)


def load_decoder(model_path, picks_path, params_path, name=''):
    """Load the three artefacts that together define a deployable decoder.

    They are separate files because that is how ``Main_Experiment.ipynb`` writes
    them at the end of training. They must be re-dumped TOGETHER: a model paired
    with a stale channel list is exactly the silent failure
    ``assert_channel_contract`` exists to catch.
    """
    decoder = Decoder(
        classifier=_load_artifact(model_path),
        picks=list(_load_artifact(picks_path)),
        params_dict=_load_artifact(params_path),
        name=name or str(model_path),
    )
    if not decoder.picks:
        raise ValueError('Channel list at %s is empty.' % picks_path)
    return decoder


def resolve_bundle(models_dir, stem):
    """Locate a decoder bundle from a run stem (typically the training date).

    Training has written these artefacts under several naming schemes over the
    project's life, so each role is looked up against the patterns actually in
    use, newest first::

        model   ts_model_<stem>.joblib
        picks   channels_list_<stem>.pkl  |  electrode_picks-<stem>
        params  params_dict-<stem>        |  params_dict_<stem>

    Anything not found raises here, listing what was tried, rather than at the
    first prediction. A bundle is only meaningful complete: a model paired with
    a stale channel list is exactly the silent failure
    ``Decoder.assert_channel_contract`` exists to catch.
    """
    patterns = {
        'model': ['ts_model_%s.joblib' % stem,
                  '%s.joblib' % stem,
                  stem],
        'picks': ['channels_list_%s.pkl' % stem,
                  'electrode_picks-%s' % stem,
                  'electrode_picks-%s.pkl' % stem],
        'params': ['params_dict-%s' % stem,
                   'params_dict_%s' % stem,
                   'params_dict-%s.pkl' % stem],
    }
    resolved, tried = {}, {}
    for role, names in patterns.items():
        found = next((models_dir / n for n in names if (models_dir / n).exists()), None)
        if found is None:
            tried[role] = names
        else:
            resolved[role] = found
    if tried:
        detail = ''.join(
            '\n  no %s - tried: %s' % (role, ', '.join(names))
            for role, names in sorted(tried.items()))
        raise FileNotFoundError(
            'Incomplete decoder bundle for stem %r in %s.%s'
            % (stem, models_dir, detail))
    return resolved


def available_bundles(models_dir):
    """Stems in ``models_dir`` that resolve to a complete bundle, newest first."""
    stems = set()
    for path in models_dir.glob('ts_model_*.joblib'):
        stems.add(path.name[len('ts_model_'):-len('.joblib')])
    complete = []
    for stem in stems:
        try:
            resolve_bundle(models_dir, stem)
        except FileNotFoundError:
            continue
        complete.append(stem)
    return sorted(complete,
                  key=lambda s: (models_dir / ('ts_model_%s.joblib' % s)).stat().st_mtime,
                  reverse=True)
