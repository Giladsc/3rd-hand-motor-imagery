"""
Tests for analysis_common.ica_setup and the ICA keys of the epoch-cache check.

What is pinned, and why each matters:

  * EACH THRESHOLD READS ITS OWN STAGE-1 RUN. The TFR stage 1 adjudicates bad channels
    after a first ICA cleaning and refits once if the bad set grew, so the p >= 0.90 run
    can end with a different bad set and decomposition than the p >= 0.80 one (it does,
    for four subjects). Re-thresholding the 0.80 fit is not the 0.90 pipeline, so 0.90 must
    resolve to Cache/ica90 and its own bad set, and a threshold with no run must raise.
  * THE CHECKS STAY. A fit and an exclusions file from different runs, or a re-derived
    list that does not reproduce the stored one, is an error.
  * STALENESS. A cache built before 'ica_source' existed read the 0.80 run: an old ICA80
    cache stays current, an old 'ICA90' cache (the re-thresholded one) is stale, and a
    cache without ICA is untouched.

Functions are lifted with ``ast`` rather than imported: importing src.analysis_common's
package runs ``%matplotlib qt`` at module level (see tests/test_center_epochs.py).

Run under BCIEnvironment (the conda env, not the `python` on PATH):
    python -m pytest tests/test_ica_setup.py -q
"""

import ast
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _lift(module, wanted, ns):
    """exec just the named top-level defs/assignments of src/<module> into ``ns``."""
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
    assert not missing, f'not found in {module}: {missing}'
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(src), 'exec'), ns)
    return ns


@pytest.fixture
def setup(monkeypatch):
    """ica_setup, with its `from .tfr_batch import ...` served by a stand-in package."""
    tfr = types.ModuleType('fakepkg.tfr_batch')
    tfr.np = np
    _lift('tfr_batch.py', {'ICLABEL_ARTIFACT_CLASSES', 'ICLABEL_AUTO_THRESHOLD',
                           'ICLABEL_REVIEW_THRESHOLD', 'winning_probabilities',
                           'iclabel_auto_exclusions'}, tfr.__dict__)
    package = types.ModuleType('fakepkg')
    package.__path__ = []
    monkeypatch.setitem(sys.modules, 'fakepkg', package)
    monkeypatch.setitem(sys.modules, 'fakepkg.tfr_batch', tfr)
    ns = {'np': np, 'json': json, 'Path': Path, '__package__': 'fakepkg',
          '__name__': 'fakepkg.analysis_common', 'project_paths': None}
    return _lift('analysis_common.py', {'ICA_STAGE1', 'ica_setup'}, ns)['ica_setup']


LABELS = ['eye blink', 'brain', 'muscle artifact', 'eye blink', 'other']
PROBS = [0.99, 0.95, 0.85, 0.70, 0.99]       # >=.80: comps 0, 2   >=.90: comp 0


def _write_run(root, source, exclusions_name, threshold, bads, fingerprint, exclude,
               subject='S'):
    folder = root / source
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{subject}_continuous-ica.fif').write_bytes(b'')
    (folder / f'{subject}_continuous_meta.json').write_text(json.dumps({
        'params_fingerprint': fingerprint, 'channels': {'final_bads': bads},
        'ica': {'auto_threshold': threshold, 'exclude': exclude}}))
    (root / 'configs').mkdir(exist_ok=True)
    (root / 'configs' / exclusions_name).write_text(json.dumps({subject: {
        'labels': LABELS, 'probabilities': PROBS, 'exclude': exclude,
        'params_fingerprint': fingerprint}}))


@pytest.fixture
def root(tmp_path):
    _write_run(tmp_path, 'Cache', 'ica_exclusions_auto.json', 0.8, ['O1', 'TP9'], 'fp80',
               [0, 2])
    _write_run(tmp_path, 'Cache/ica90', 'ica_exclusions_auto_ica90.json', 0.9,
               ['C6', 'TP9'], 'fp90', [0])
    return tmp_path


def _paths(root):
    return types.SimpleNamespace(root=str(root))


def test_each_threshold_reads_its_own_run(setup, root):
    bads, ica_file, exclude, source = setup('S', 0.80, _paths(root))
    assert (bads, exclude, source) == (['O1', 'TP9'], [0, 2], 'Cache')
    assert Path(ica_file) == root / 'Cache' / 'S_continuous-ica.fif'
    bads, ica_file, exclude, source = setup('S', 0.90, _paths(root))
    assert (bads, exclude, source) == (['C6', 'TP9'], [0], 'Cache/ica90')
    assert Path(ica_file) == root / 'Cache' / 'ica90' / 'S_continuous-ica.fif'


def test_a_threshold_without_its_own_run_is_refused(setup, root):
    with pytest.raises(ValueError, match='no TFR stage-1 run'):
        setup('S', 0.85, _paths(root))


def test_fit_and_exclusions_from_different_runs_are_refused(setup, root):
    path = root / 'configs' / 'ica_exclusions_auto_ica90.json'
    entry = json.loads(path.read_text())
    entry['S']['params_fingerprint'] = 'fp80'
    path.write_text(json.dumps(entry))
    with pytest.raises(RuntimeError, match='different fits'):
        setup('S', 0.90, _paths(root))


def test_a_list_that_does_not_reproduce_is_refused(setup, root):
    path = root / 'Cache' / 'ica90' / 'S_continuous_meta.json'
    meta = json.loads(path.read_text())
    meta['ica']['exclude'] = [0, 2]
    path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match='does not reproduce'):
        setup('S', 0.90, _paths(root))


def test_a_run_made_at_another_threshold_is_refused(setup, root):
    path = root / 'Cache' / 'ica90' / 'S_continuous_meta.json'
    meta = json.loads(path.read_text())
    meta['ica']['auto_threshold'] = 0.8
    path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match='was made at ICLabel threshold'):
        setup('S', 0.90, _paths(root))


# -- the cache check --------------------------------------------------------------

@pytest.fixture
def check_meta():
    ns = {'np': np, '_serializable_params': lambda p: dict(p)}
    return _lift('analysis_common.py', {'_META_PARAM_KEYS', '_META_PARAM_DEFAULTS',
                                        '_MISSING_MEANS_DEFAULT', '_check_meta'},
                 ns)['_check_meta']


def _stale(check_meta, cached, current):
    return check_meta('S', {'files': [], 'params': cached}, [], current)


def test_old_ica80_caches_stay_current_and_old_ica90_caches_go_stale(check_meta):
    old80 = {'ApplyICA': True, 'ica_threshold': 0.8}          # written before ica_source
    old90 = {'ApplyICA': True, 'ica_threshold': 0.9}
    assert not _stale(check_meta, old80, dict(old80, ica_source='Cache'))
    assert _stale(check_meta, old90, dict(old90, ica_source='Cache/ica90'))


def test_caches_without_ica_are_untouched(check_meta):
    assert not _stale(check_meta, {'PerformAvgRef': True}, {'PerformAvgRef': True})
