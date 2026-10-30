"""
Tests for ``as_selection`` in src/analysis_common.py.

The bug this function exists for: the Parameters cell of Session_Analysis.ipynb said
``RUN_MODES = 'c2u'`` - a bare string - and the runner normalised it with
``list(modes or MODES)``. ``list('c2u')`` is ``['c', '2', 'u']``, so every subject died
many minutes in with ``KeyError: 'c'``, and because group results merge with what is
already on disk, the summary that followed showed an EARLIER run's ten subjects and
looked merely incomplete. So the two properties worth pinning are: a bare string is one
name, and an unknown name is rejected at the boundary with a message that says so.

Run under BCIEnvironment (the conda env, not the `python` on PATH) - though this file
alone needs nothing but pytest:
    python -m pytest tests/test_as_selection.py

The function is lifted out of the module with ``ast`` rather than imported. Importing
src.analysis_common pulls in src/preprocessing.py, which calls ``%matplotlib qt`` at
import time and so needs an IPython kernel; ``as_selection`` depends on nothing at all,
and keeping the test free of that machinery is what makes it runnable anywhere.
"""

import ast
from pathlib import Path

import pytest


def _load(name):
    source = (Path(__file__).resolve().parents[1] / 'src' / 'analysis_common.py'
              ).read_text(encoding='utf-8')
    fn = next(node for node in ast.parse(source).body
              if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), name, 'exec'), namespace)
    return namespace[name]


as_selection = _load('as_selection')

# Shaped like the real ones: a dict whose keys are the names.
MODES = {'c2c': ('file', 'file'), 'c2u': ('file', None), 'u2u': (None, None)}


def test_bare_string_is_one_name_not_its_characters():
    """The actual bug. list('c2u') would be ['c', '2', 'u']."""
    assert as_selection('c2u', MODES, 'modes', 'session_batch') == ['c2u']


def test_none_selects_everything_allowed():
    assert as_selection(None, MODES, 'modes', 'session_batch') == list(MODES)


def test_empty_selects_everything_allowed():
    """``list(value or MODES)``, the expression this replaced, did the same."""
    assert as_selection([], MODES, 'modes', 'session_batch') == list(MODES)


def test_a_list_passes_through_in_order():
    assert as_selection(['u2u', 'c2u'], MODES, 'modes', 'session_batch') == ['u2u', 'c2u']


def test_default_differs_from_allowed():
    """full_epoch_batch runs MODES by default but accepts any of DIAGNOSTIC_MODES."""
    assert as_selection(None, MODES, 'modes', 'full_epoch_batch',
                        default={'c2c': ('file', 'file')}) == ['c2c']
    assert as_selection('u2u', MODES, 'modes', 'full_epoch_batch',
                        default={'c2c': ('file', 'file')}) == ['u2u']


@pytest.mark.parametrize('value', ['c2x', ['c2u', 'c2x'], ('c2x',)])
def test_unknown_name_is_rejected_by_name(value):
    with pytest.raises(ValueError) as excinfo:
        as_selection(value, MODES, 'modes', 'session_batch')
    message = str(excinfo.value)
    # The offending name, the valid ones, and where it came from - the three things
    # a bare KeyError deep in the batch did not tell anyone.
    assert 'c2x' in message
    assert 'c2c' in message and 'u2u' in message
    assert 'session_batch' in message and 'modes' in message


def test_single_character_names_are_still_rejected():
    """The exact symptom: 'c', '2' and 'u' are not modes, and must not reach a lookup."""
    for char in 'c2u':
        with pytest.raises(ValueError):
            as_selection([char], MODES, 'modes', 'session_batch')
