"""
Static check that no module in src/ reads a name it never binds.

Why this exists: session_batch._prepare_subject once read `ref_variant` while the
assignment sat in its CALLER, so run_subject_session raised NameError on the first
subject. Nothing caught it - the batch modules cannot be imported under pytest (they
run ``%matplotlib qt`` at module level), so an import smoke test is not available, and
the failing path only runs against real multi-GB caches.

Scope is deliberately narrow: only "undefined name 'x'" counts. pyflakes also emits
"'from x import *' used; unable to detect undefined names", which contains the same
words but is a note about its own blind spot, not a finding - and the modules
re-export names for the notebooks' ``import *`` on purpose.

KNOWN_UNDEFINED records pre-existing debt exactly rather than skipping the module, so
a NEW undefined name there still fails.

Run under BCIEnvironment (the conda env, not the `python` on PATH):
    python -m pytest tests/test_no_undefined_names.py -q
"""

import io
import re
from pathlib import Path

import pytest

pyflakes_api = pytest.importorskip('pyflakes.api')
pyflakes_reporter = pytest.importorskip('pyflakes.reporter')

SRC = Path(__file__).resolve().parents[1] / 'src'
MODULES = sorted(p for p in SRC.rglob('*.py') if p.name != '__init__.py')

# Modules allowed to read names they never bind, each with the names. Empty: the one
# entry this used to carry, live_helpers.py, was replaced by the src/live package.
KNOWN_UNDEFINED = {}


def _undefined_names(path):
    """The set of names pyflakes says ``path`` reads without binding."""
    out, err = io.StringIO(), io.StringIO()
    pyflakes_api.checkPath(str(path), pyflakes_reporter.Reporter(out, err))
    return set(re.findall(r"undefined name '([^']+)'", out.getvalue()))


def test_modules_were_discovered():
    """A glob that silently matched nothing would make every test below vacuous."""
    assert len(MODULES) > 5


def test_the_known_list_names_real_modules():
    """A typo'd filename here would silently grant a blanket exemption."""
    names = {p.name for p in MODULES}
    assert set(KNOWN_UNDEFINED) <= names, set(KNOWN_UNDEFINED) - names


@pytest.mark.parametrize('path', MODULES, ids=lambda p: p.name)
def test_no_undefined_names(path):
    found = _undefined_names(path)
    known = KNOWN_UNDEFINED.get(path.name, set())
    new = found - known
    assert not new, (
        f'{path.name} reads names it never binds: {sorted(new)}. '
        f'A name used in one function but assigned in its caller raises NameError '
        f'only when that path runs - see the session_batch.ref_variant case.')
    stale = known - found
    assert not stale, (
        f'{path.name}: KNOWN_UNDEFINED still lists {sorted(stale)}, which pyflakes no '
        f'longer reports. Delete those entries so the list keeps meaning something.')
