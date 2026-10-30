"""
Tests for _fold_local_centered, the per-fold group-mean subtraction in
src/full_epoch_batch.py.

What these pin down:

  * it is GENERIC over its grouping array - the caller decides whether a "group" is a
    class, a recording, or the pair of them. That genericity is what lets the
    per-(class x recording) recipe exist without a new primitive.
  * the estimation set is exactly ``source_idx`` and nothing else, which is the
    leak-freedom the fold-local recipes claim.
  * THE IDENTITY: per-(class x recording) centering over ALL trials reproduces the
    'centered' epoch variant. The variant is built by center_epochs(..., 'class', ...)
    running once per XDF file, so its grouping is already (class x recording). That
    makes the fold-local form the leak-free version of the REPORTED c2c recipe, and
    c2c - p2p a measurement of self-inclusion and nothing else.

A caveat on that identity, recorded because a future config will break it: exact
equality holds only when no trials are dropped after loading. The MH_LH_RH_FR config
never balances (BALANCE_TRIGGER_CLASS = 'Rest' is absent from its class set, so
_balance_indices returns (None, False)). Under a config WITH a Rest class, balancing
drops trials after the cache is read, so an in-memory pooled recomputation would
estimate from a subset of what the cached variant used and the two would differ.

Functions are lifted with ``ast`` rather than imported: importing src.full_epoch_batch
or src.preprocessing runs ``%matplotlib qt`` at module level (see
tests/test_center_epochs.py, same trick).

Run under BCIEnvironment (the conda env, not the `python` on PATH):
    python -m pytest tests/test_fold_local_centered.py -q
"""

import ast
from pathlib import Path

import mne
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'Analysis' / 'MH_LH_RH_FR' / 'Cache'
SFREQ = 100.0


def _lift(module, wanted):
    """exec just the named top-level defs/assignments, with no src import."""
    src = ROOT / 'src' / module
    tree = ast.parse(src.read_text(encoding='utf-8'))
    keep, found = [], set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            keep.append(node)
            found.add(node.name)
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(n in wanted for n in names):
                keep.append(node)
                found.update(n for n in names if n in wanted)
    missing = set(wanted) - found
    assert not missing, 'not found in %s: %s' % (module, missing)
    ns = {'np': np, 'mne': mne}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(src), 'exec'), ns)
    return ns


FEB = _lift('full_epoch_batch.py', ('_fold_local_centered',))
PREP = _lift('preprocessing.py', ('center_epochs', 'CENTER_MODES'))
fold_local = FEB['_fold_local_centered']


def _data(n_trials, n_ch=3, n_times=20, seed=0):
    return np.random.default_rng(seed).normal(size=(n_trials, n_ch, n_times))


def _pooled_by_group(data, groups):
    """Independent reimplementation: subtract each group's own mean over all rows."""
    out = np.array(data, dtype=float, copy=True)
    for g in np.unique(groups):
        out[groups == g] -= data[groups == g].mean(axis=0)
    return out


def _composite(codes, recordings):
    return np.array(['%s|%s' % (c, r) for c, r in zip(codes, recordings)], dtype=object)


# ---------------------------------------------------------------------------
# genericity over the grouping array
# ---------------------------------------------------------------------------

def test_grouping_by_class_zeroes_class_means():
    data = _data(12)
    codes = np.tile([1, 2], 6)
    out = fold_local(data, codes, np.arange(12))
    for c in (1, 2):
        assert np.abs(out[codes == c].mean(axis=0)).max() < 1e-12


def test_grouping_by_recording_zeroes_recording_means():
    """The same primitive, a different grouping - no code path of its own."""
    data = _data(12)
    rec = np.repeat(['a.xdf', 'b.xdf'], 6)
    out = fold_local(data, rec, np.arange(12))
    for r in ('a.xdf', 'b.xdf'):
        assert np.abs(out[rec == r].mean(axis=0)).max() < 1e-12


def test_composite_key_centres_within_recording():
    """2 recordings x 2 classes, four distinct offsets.

    The composite zeroes all four group means; grouping by class alone cannot, because
    it averages each class across both recordings and leaves the recording offset in.
    """
    data = _data(20)
    codes = np.tile([1, 2], 10)
    rec = np.repeat(['a.xdf', 'b.xdf'], 10)
    for i, (c, r) in enumerate([(1, 'a.xdf'), (2, 'a.xdf'), (1, 'b.xdf'), (2, 'b.xdf')]):
        data[(codes == c) & (rec == r)] += 10.0 * (i + 1)
    composite = _composite(codes, rec)

    out = fold_local(data, composite, np.arange(20))
    for g in np.unique(composite):
        assert np.abs(out[composite == g].mean(axis=0)).max() < 1e-12

    by_class = fold_local(data, codes, np.arange(20))
    for g in np.unique(composite):
        assert np.abs(by_class[composite == g].mean(axis=0)).max() > 1.0


def test_composite_key_cannot_collide():
    """class 1 + '2_x.xdf' must not become the same key as class 12 + '_x.xdf'.

    The tripwire for the '|' separator: event codes are ints and a Windows filename
    cannot contain '|', so the encoding round-trips uniquely.
    """
    keys = _composite([1, 12], ['2_x.xdf', '_x.xdf'])
    assert len(set(keys)) == 2


# ---------------------------------------------------------------------------
# the estimation set
# ---------------------------------------------------------------------------

def test_source_idx_all_reproduces_the_pooled_form():
    data = _data(12)
    groups = np.tile([1, 2], 6)
    np.testing.assert_allclose(fold_local(data, groups, np.arange(12)),
                               _pooled_by_group(data, groups), rtol=0, atol=1e-12)


def test_fold_local_uses_only_the_source_rows():
    """Every row is centred, but the mean comes from source_idx alone.

    This is the leak-freedom the fold recipes rest on: a test trial is transformed
    using a quantity estimated without it.
    """
    data = _data(12)
    groups = np.tile([1, 2], 6)
    train = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    out = fold_local(data, groups, train)

    for row in (8, 9, 10, 11):
        g = groups[row]
        expected = data[row] - data[train[groups[train] == g]].mean(axis=0)
        np.testing.assert_allclose(out[row], expected, rtol=0, atol=1e-12)

    pooled = fold_local(data, groups, np.arange(12))
    assert np.abs(out - pooled).max() > 1e-9


def test_absent_group_is_left_untouched(capsys):
    """A group with no source rows keeps its data bitwise, and says so."""
    data = _data(9)
    groups = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3])
    out = fold_local(data, groups, np.array([0, 1, 2, 3, 4, 5]))
    np.testing.assert_array_equal(out[groups == 3], data[groups == 3])
    assert '0 row(s) in the centering source' in capsys.readouterr().out


def test_single_source_row_group_is_left_untouched(capsys):
    """One source row must NOT centre the group - it annihilates that trial.

    Subtracting a single trial's own value from itself gives identically zero, whose
    covariance has rank 0, and the tangent-space pipelines then fail with "Matrices
    must be positive definite". This is how S08's 2-trial (class x recording) group
    first surfaced, so it is pinned rather than left to the next small cohort.
    """
    data = _data(9)
    groups = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3])
    out = fold_local(data, groups, np.array([0, 1, 2, 3, 4, 5, 6]))  # one row of group 3
    np.testing.assert_array_equal(out[groups == 3], data[groups == 3])
    assert '1 row(s) in the centering source' in capsys.readouterr().out


def test_two_source_rows_is_enough_to_centre():
    """The boundary: two rows centre normally, and nothing is annihilated."""
    data = _data(9)
    groups = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3])
    out = fold_local(data, groups, np.array([0, 1, 2, 3, 4, 5, 6, 7]))
    assert not np.array_equal(out[groups == 3], data[groups == 3])
    assert np.abs(out[groups == 3]).max() > 0


def test_does_not_mutate_its_input():
    data = _data(8)
    before = data.copy()
    fold_local(data, np.tile([1, 2], 4), np.arange(8))
    np.testing.assert_array_equal(data, before)


# ---------------------------------------------------------------------------
# THE IDENTITY: pooled composite == the 'centered' variant
# ---------------------------------------------------------------------------

def _as_file(data, codes, first_onset):
    """One XDF file's worth of epochs, with onsets after ``first_onset``."""
    info = mne.create_info(['C%d' % i for i in range(data.shape[1])], SFREQ, 'eeg')
    events = np.column_stack([first_onset + np.arange(len(data)) * 100,
                              np.zeros(len(data), int), codes])
    return mne.EpochsArray(data, info, events=events,
                           event_id={'A': 1, 'B': 2}, tmin=-0.5, verbose='error')


def test_pooled_composite_equals_per_file_class_centering():
    """The identity at unit level, with no cache needed.

    center_epochs('class') runs once per XDF FILE, so the 'centered' variant's grouping
    is (class x recording). Reproduce that by centering each file separately and
    concatenating, then assert the composite pooled form matches.
    """
    d1, d2 = _data(8, seed=1), _data(8, seed=2)
    codes = np.tile([1, 2], 4)
    # file 2 strictly later than file 1, so center_epochs' sort by onset
    # (it rebuilds an EpochsArray and re-sorts) preserves concatenation order
    per_file = [PREP['center_epochs'](_as_file(d1, codes, 1000), 'class', ['A', 'B']),
                PREP['center_epochs'](_as_file(d2, codes, 99000), 'class', ['A', 'B'])]
    expected = np.concatenate([e.get_data() for e in per_file], axis=0)

    data = np.concatenate([d1, d2], axis=0)
    all_codes = np.concatenate([codes, codes])
    rec = np.repeat(['f1.xdf', 'f2.xdf'], 8)
    got = fold_local(data, _composite(all_codes, rec), np.arange(len(data)))

    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)

    # negative control: class-only grouping is NOT the same recipe
    by_class = fold_local(data, all_codes, np.arange(len(data)))
    assert np.abs(by_class - expected).max() > 1e-9


@pytest.mark.skipif(not (CACHE / 'S01_centered-epo.fif').exists()
                    or not (CACHE / 'S01_uncentered-epo.fif').exists(),
                    reason='S01 epoch cache not present')
def test_pooled_composite_matches_the_real_centered_cache():
    """The identity against the real cache - the claim c2c - p2p rests on.

    Tolerance is set by float32 storage, not by the arithmetic: MNE writes -epo.fif as
    float32, so a float64 recomputation lands ~1e-8 relative away. Measured 3.8e-12
    absolute on a 6e-5 scale.
    """
    u = mne.read_epochs(CACHE / 'S01_uncentered-epo.fif', preload=True, verbose='error')
    c = mne.read_epochs(CACHE / 'S01_centered-epo.fif', preload=True, verbose='error')
    X, C = u.get_data(), c.get_data()
    codes = u.events[:, 2]
    rec = u.metadata['recording'].to_numpy()

    got = fold_local(X, _composite(codes, rec), np.arange(len(X)))
    assert np.abs(got - C).max() < 1e-10

    # negative control: class-only pooled centering is a materially different recipe
    by_class = fold_local(X, codes, np.arange(len(X)))
    assert np.abs(by_class - C).max() > 1e-7
