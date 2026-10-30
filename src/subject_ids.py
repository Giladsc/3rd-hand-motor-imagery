#%%
"""
Pseudonymous participant identifiers.

Every participant is referred to as ``S01``, ``S02``, ... throughout the code,
the notebooks and any output this project writes. The mapping from a pseudonym
to the identifier that actually names files in ``Recordings/`` lives in
``configs/subjects.local.json``, which is gitignored and never leaves the
acquisition machine. Nothing in the repository, and nothing the pipeline
writes, carries a real identifier.

This module deliberately imports nothing from the rest of the package - it sits
below everything, because ``preprocessing`` needs it and everything needs
``preprocessing``.

REGISTRY FORMAT
---------------
``configs/subjects.local.json`` maps each pseudonym to its per-participant
acquisition facts, so there is exactly one place to edit when someone new is
recorded::

    "S01": {
        "source_id": "ABC",              # prefix of Recordings/ABC_MI*.xdf
        "bad_electrodes": ["TP9"],       # dropped before referencing
        "needs_channel_rename": false,   # recordings with swapped channel labels
        "cohort": "study",               # 'study', 'pilot' or 'excluded'
        "study_id": "1999"               # the real-time task's subject folder, if any
    }

Study participants are ``S01``, ``S02``, ...; pilots are ``P01``, ... and an
excluded participant who only appears in the task logs is ``X01``, ... so a
pseudonym says which cohort it belongs to. ``study_id`` links a participant to
the real-time task logs (``src/rt_task``), which are filed under the lab's own
study numbers; it is as private as ``source_id``.

See ``configs/subjects.example.json`` for a fill-in-the-blanks copy.

WHY IT FAILS LOUDLY. ``resolve`` raises rather than falling back to treating the
pseudonym as a filename prefix. A silent fallback would happily read
``Recordings/S01_MI1.xdf``, find nothing, and report an empty cohort instead of
a missing registry entry.
"""

import json
import os

REGISTRY_FILENAME = 'subjects.local.json'
EXAMPLE_FILENAME = 'subjects.example.json'

_CACHE = {}


def _config_dir(current_path=None):
    """The configs/ directory, resolved relative to the project root."""
    if current_path is None:
        current_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(current_path, 'configs')


def load_registry(current_path=None, force=False):
    """Read (and memoise) configs/subjects.local.json.

    Raises FileNotFoundError with the copy-this-file instruction rather than
    returning an empty registry, so a fresh clone fails on the first call
    instead of silently analysing nobody.
    """
    config_dir = _config_dir(current_path)
    path = os.path.join(config_dir, REGISTRY_FILENAME)
    if not force and path in _CACHE:
        return _CACHE[path]
    if not os.path.exists(path):
        raise FileNotFoundError(
            'No participant registry at %s.\nCopy %s to %s and fill in your own '
            'cohort - it is gitignored and stays on this machine.'
            % (path, os.path.join(config_dir, EXAMPLE_FILENAME), REGISTRY_FILENAME))
    with open(path, encoding='utf-8') as handle:
        registry = {key: value for key, value in json.load(handle).items()
                    if not key.startswith('_')}
    _CACHE[path] = registry
    return registry


def subjects(cohort='study', current_path=None):
    """Pseudonyms in registry order, optionally restricted to one cohort.

    ``cohort=None`` returns everyone, pilots included.
    """
    registry = load_registry(current_path)
    return [pseudonym for pseudonym, entry in registry.items()
            if cohort is None or entry.get('cohort') == cohort]


def entry(pseudonym, current_path=None):
    """The full registry record for one pseudonym."""
    registry = load_registry(current_path)
    if pseudonym not in registry:
        raise KeyError(
            '%r is not in the participant registry (%s). Known: %s'
            % (pseudonym, REGISTRY_FILENAME, ', '.join(sorted(registry))))
    return registry[pseudonym]


def resolve(pseudonym, current_path=None):
    """Pseudonym -> the identifier that names this participant's raw files."""
    return entry(pseudonym, current_path)['source_id']


def pseudonym(source_id, current_path=None):
    """Inverse of resolve: raw-file identifier -> pseudonym.

    Used when reading artefacts written before the registry existed. Returns
    ``source_id`` unchanged if it is already a pseudonym.
    """
    registry = load_registry(current_path)
    if source_id in registry:
        return source_id
    for key, value in registry.items():
        if value.get('source_id') == source_id:
            return key
    raise KeyError(
        '%r matches no source_id in %s. Add it to the registry before using it.'
        % (source_id, REGISTRY_FILENAME))


def bad_electrodes(pseudonym_id, current_path=None):
    """Electrodes to drop for this participant, as a set (possibly empty)."""
    return set(entry(pseudonym_id, current_path).get('bad_electrodes', []))


def needs_channel_rename(pseudonym_id, current_path=None):
    """Whether this participant's recordings carry swapped channel labels."""
    return bool(entry(pseudonym_id, current_path).get('needs_channel_rename', False))


def study_id(pseudonym_id, current_path=None):
    """The lab study number this participant's task logs are filed under, or None."""
    return entry(pseudonym_id, current_path).get('study_id')


def from_study_id(study_number, current_path=None):
    """Inverse of study_id: a task-log subject number -> pseudonym.

    Accepts the number as it appears in file names (``1999``) or as a string.
    """
    registry = load_registry(current_path)
    wanted = str(study_number)
    for key, value in registry.items():
        if value.get('study_id') is not None and str(value['study_id']) == wanted:
            return key
    raise KeyError('%r matches no study_id in %s.' % (wanted, REGISTRY_FILENAME))
