"""
Tests for the epoch VARIANT -> centering params mapping in src/analysis_common.py.

What these pin down is the join between two vocabularies: the analysis modules talk
about variants ('centered', 'trial', ...) and the epoch cache is keyed on them, while
preprocessing.center_epochs talks about recipes ('class', 'grand', 'trial', 'none').
_VARIANT_CENTERING is the only place they meet, so a wrong row here does not raise -
it silently builds one variant's data under another variant's name.

Definitions are lifted with ``ast`` rather than imported: importing src.analysis_common
pulls in src.preprocessing, which runs ``%matplotlib qt`` at module level and so needs
an IPython kernel (see tests/test_center_epochs.py, same trick).

Run under BCIEnvironment (the conda env, not the `python` on PATH):
    python -m pytest tests/test_variant_mapping.py -q
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / 'src' / 'analysis_common.py'
WANTED = ('EPOCH_VARIANTS', '_VARIANT_CENTERING')


def _lift():
    """exec just the variant definitions, with no src import."""
    tree = ast.parse(SRC.read_text(encoding='utf-8'))
    keep, found = [], set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(n in WANTED for n in names):
                keep.append(node)
                found.update(n for n in names if n in WANTED)
    missing = set(WANTED) - found
    assert not missing, "not found in %s: %s" % (SRC.name, missing)
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SRC), 'exec'), ns)
    return ns


LIFTED = _lift()


def test_every_variant_has_a_recipe():
    """No variant without a recipe, and no recipe without a variant.

    subject_params indexes _VARIANT_CENTERING with a name it has already checked
    against EPOCH_VARIANTS, so a missing row is a KeyError mid-batch.
    """
    assert set(LIFTED['_VARIANT_CENTERING']) == set(LIFTED['EPOCH_VARIANTS'])


def test_centered_first():
    """_meta_from_cache walks EPOCH_VARIANTS and takes the FIRST cache that exists,
    so a reused subject's summary row comes from whichever variant leads."""
    assert LIFTED['EPOCH_VARIANTS'][0] == 'centered'


def test_historical_rows_are_frozen():
    """The cache-compatibility tripwire.

    _check_meta compares CenterByClass and CenterMode field by field against each
    cached meta. Respelling either of these two rows - 'uncentered' saying 'none'
    rather than 'class', say - marks every .fif under Analysis/*/Cache/ stale and
    forces a full rebuild to arrive at byte-identical epochs.
    """
    assert LIFTED['_VARIANT_CENTERING']['centered'] == (True, 'class')
    assert LIFTED['_VARIANT_CENTERING']['uncentered'] == (False, 'class')


def test_label_free_variants_run_the_centering_step():
    """CenterByClass is the master switch, not a 'per class' flag.

    preprocessing._effective_center_mode collapses to 'none' when it is False,
    whatever CenterMode says - so a label-free recipe still needs it True.
    """
    for variant, recipe in (('trial', 'trial'), ('grand', 'grand')):
        assert LIFTED['_VARIANT_CENTERING'][variant] == (True, recipe)


def test_dpca_guard_admits_exactly_the_centered_variant():
    """src/training.py refuses dpca+ts+lda when per-class means are already gone,
    computing `CenterByClass and CenterMode == 'class'`. Only 'centered' zeroes the
    condition marginalization; 'grand' and 'trial' leave class differences intact."""
    refused = {v for v, (by_class, mode) in LIFTED['_VARIANT_CENTERING'].items()
               if by_class and mode == 'class'}
    assert refused == {'centered'}
