"""
Consistency of the recipe maps in src/full_epoch_batch.py.

A centering recipe is described by five separate dicts, and the failure mode when they
disagree is silence, not an exception:

  _RECIPE_VARIANTS         recipes served straight from the epoch cache
  _RECIPE_GROUPING         derived recipes -> what _fold_local_centered groups by
  _FOLD_RECIPES            which derived recipes depend on the fold
  _RECIPE_SOURCE_VARIANTS  which variant a recipe's DATA comes from
  _RECIPE_PARAM_VARIANTS   which variant's PARAMS describe what it produces
  _POOLED                  what a fold recipe degrades to in the permutation pass

A missing row in the first four raises KeyError mid-batch; a WRONG row in the last two
produces a plausible number for a different recipe, which is worse. These tests are the
tripwire.

Definitions are lifted with ``ast`` rather than imported: importing src.full_epoch_batch
runs ``%matplotlib qt`` at module level (see tests/test_center_epochs.py, same trick).

Run under BCIEnvironment (the conda env, not the `python` on PATH):
    python -m pytest tests/test_recipe_maps.py -q
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

WANTED = ('MODES', 'DIAGNOSTIC_MODES', 'MODE_DELTAS', '_RECIPE_VARIANTS',
          '_RECIPE_GROUPING', '_FOLD_RECIPES', '_RECIPE_SOURCE_VARIANTS',
          '_RECIPE_PARAM_VARIANTS', '_POOLED')

# Recipes that remove per-class means, and so must carry 'centered' params: dpca+ts+lda
# refuses data whose condition marginalization is already zero, and it decides from
# params, not from the array.
CLASS_REMOVING = {'file', 'global', 'fold', 'rec_class_fold'}


def _lift(module, wanted):
    src = ROOT / 'src' / module
    tree = ast.parse(src.read_text(encoding='utf-8'))
    keep, found = [], set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(n in wanted for n in names):
                keep.append(node)
                found.update(n for n in names if n in wanted)
    missing = set(wanted) - found
    assert not missing, 'not found in %s: %s' % (module, missing)
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(src), 'exec'), ns)
    return ns


LIFTED = _lift('full_epoch_batch.py', WANTED)
RECIPES = {r for pair in LIFTED['DIAGNOSTIC_MODES'].values() for r in pair}


def test_every_recipe_has_a_source_and_a_params_variant():
    """A missing row is a KeyError partway through a batch, not at import."""
    assert RECIPES <= set(LIFTED['_RECIPE_SOURCE_VARIANTS'])
    assert RECIPES <= set(LIFTED['_RECIPE_PARAM_VARIANTS'])


def test_fold_recipes_are_all_grouped():
    """_run_cv_fold_local indexes _RECIPE_GROUPING with every fold recipe."""
    assert set(LIFTED['_FOLD_RECIPES']) <= set(LIFTED['_RECIPE_GROUPING'])


def test_derived_recipes_are_not_also_cache_backed():
    """A recipe served from the cache must not also claim a grouping - _static_source
    checks _RECIPE_VARIANTS first, so the grouping would be silently unreachable."""
    assert not (set(LIFTED['_RECIPE_VARIANTS']) & set(LIFTED['_RECIPE_GROUPING']))


def test_groupings_are_arrays_grouping_arrays_builds():
    """_grouping_arrays returns exactly these keys; a typo here is a KeyError."""
    assert set(LIFTED['_RECIPE_GROUPING'].values()) <= {'class', 'recording', 'class_recording'}


def test_pooled_covers_every_fold_recipe_and_terminates():
    """run_permutation_pass substitutes once, not repeatedly - a _POOLED value that is
    itself fold-dependent would hand _static_source a recipe it refuses."""
    assert set(LIFTED['_POOLED']) == set(LIFTED['_FOLD_RECIPES'])
    assert not (set(LIFTED['_POOLED'].values()) & set(LIFTED['_FOLD_RECIPES']))


def test_rec_class_fold_pools_to_file():
    """The identity, as a map assertion.

    'rec_class_fold' groups by (class x recording), which IS what the 'centered'
    variant contains - so its pooled equivalent is 'file'. Pooling it to 'global'
    (class means over every trial, ignoring recording) would permute a different
    recipe and quietly report the wrong null.
    """
    assert LIFTED['_POOLED']['rec_class_fold'] == 'file'


def test_class_removing_recipes_carry_centered_params():
    """The dpca guard's tripwire.

    training.py computes `CenterByClass and CenterMode == 'class'` to refuse
    dpca+ts+lda. A class-removing recipe whose params say otherwise would let dPCA run
    on data whose condition marginalization is identically zero.
    """
    params = LIFTED['_RECIPE_PARAM_VARIANTS']
    for recipe in CLASS_REMOVING & set(params):
        assert params[recipe] == 'centered', recipe
    for recipe, variant in params.items():
        if variant == 'centered':
            assert recipe in CLASS_REMOVING, recipe


def test_derived_recipes_read_the_uncentered_variant():
    """They are computed from raw epochs; reading a centered one would double-centre."""
    for recipe in LIFTED['_RECIPE_GROUPING']:
        assert LIFTED['_RECIPE_SOURCE_VARIANTS'][recipe] == 'uncentered', recipe


def test_reported_modes_are_diagnostic_modes():
    assert set(LIFTED['MODES']) <= set(LIFTED['DIAGNOSTIC_MODES'])


def test_reported_set_is_still_just_c2c():
    """MODES is what a default run publishes. Widening it changes the study's
    headline, so it should move only deliberately."""
    assert set(LIFTED['MODES']) == {'c2c'}


def test_every_delta_names_defined_modes():
    for name, pair in LIFTED['MODE_DELTAS'].items():
        for mode in pair:
            assert mode in LIFTED['DIAGNOSTIC_MODES'], (name, mode)


def test_delta_names_fit_the_printed_column():
    """_print_summary formats these with {name:<36}."""
    for name in LIFTED['MODE_DELTAS']:
        assert len(name) <= 36, name


def test_mode_letters_match_their_recipes():
    """<train>2<test> - the letters are load-bearing documentation, so a mode whose
    letters disagree with its recipe pair would mislead every table it appears in."""
    letters = {'file': 'c', 'global': 'g', 'fold': 'l', None: 'u', 'trial': 't',
               'recording': 'r', 'rec_fold': 'd', 'rec_class_fold': 'p'}
    for mode, (train, test) in LIFTED['DIAGNOSTIC_MODES'].items():
        assert mode == '%s2%s' % (letters[train], letters[test]), mode


@pytest.mark.parametrize('module', ['windowed_batch.py', 'session_batch.py'])
def test_other_modules_do_not_claim_the_fold_recipes(module):
    """Only full_epoch_batch implements fold-local centering. The others pair whole
    epoch variants, and their _variant_for raises rather than substituting - which is
    the guarantee that a 'p' mode cannot silently mean something else there."""
    other = _lift(module, ('_RECIPE_VARIANTS', 'MODES'))
    assert not (set(other['_RECIPE_VARIANTS']) & set(LIFTED['_RECIPE_GROUPING']))
    claimed = {r for pair in other['MODES'].values() for r in pair}
    assert not (claimed & set(LIFTED['_RECIPE_GROUPING']))
