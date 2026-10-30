"""
csd_cache: the CSD operator, its null space, and the lossless projection.

Run under BCIEnvironment:
    python -m pytest tests/test_csd_cache.py -q
"""

import importlib.util
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

# Loaded off its path, as test_benchmark does: importing `src` runs `%matplotlib qt`.
_SPEC = importlib.util.spec_from_file_location(
    'csd_cache', Path(__file__).resolve().parents[1] / 'src' / 'csd_cache.py')
cc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cc)

CHANNELS = ['FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'T7', 'C5', 'C3', 'C1', 'Cz',
            'C2', 'C4', 'C6', 'T8', 'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4',
            'CP6', 'TP8', 'TP10', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8']


@pytest.fixture(scope='module')
def epochs():
    rng = np.random.default_rng(0)
    info = mne.create_info(CHANNELS, 100.0, 'eeg')
    info.set_montage('standard_1005')
    n = 12
    X = rng.standard_normal((n, len(CHANNELS), 300)) * 1e-6
    events = np.c_[np.arange(n) * 400, np.zeros(n, int), np.tile([1, 2, 3], n // 3)]
    meta = pd.DataFrame({'recording': np.repeat(['a.xdf', 'b.xdf'], n // 2)})
    return mne.EpochsArray(X, info, events=events, event_id={'L': 1, 'R': 2, 'M': 3},
                           tmin=-1.0, metadata=meta, verbose='error')


def test_operator_is_the_csd(epochs):
    """T @ X reproduces MNE's CSD of the epochs: the transform really is linear and fixed."""
    T = cc.csd_operator(epochs.info)
    direct = mne.preprocessing.compute_current_source_density(
        epochs.copy(), **cc.CSD_PARAMS, verbose='error').get_data(copy=True)
    via_T = np.einsum('ct,ets->ecs', T, epochs.get_data(copy=True))
    assert np.allclose(via_T, direct, rtol=1e-8, atol=1e-12 * abs(direct).max())


def test_null_space_is_the_common_mode(epochs):
    T = cc.csd_operator(epochs.info)
    assert np.allclose(T @ np.ones(len(CHANNELS)), 0, atol=1e-8 * abs(T).max())
    U = cc.range_basis(T)
    assert U.shape == (len(CHANNELS), len(CHANNELS) - 1)
    assert np.allclose(U.T @ U, np.eye(U.shape[1]))


def test_projection_is_lossless_and_full_rank(epochs):
    T = cc.csd_operator(epochs.info)
    U = cc.range_basis(T)
    Y = np.einsum('ct,ets->ecs', T, epochs.get_data(copy=True))
    out = cc.project(epochs, T, U)
    Z = out.get_data(copy=True)
    assert np.allclose(np.einsum('ck,eks->ecs', U, Z), Y, atol=1e-10 * abs(Y).max())
    C_y = np.mean([y @ y.T for y in Y], 0)
    C_z = np.mean([z @ z.T for z in Z], 0)
    assert np.linalg.matrix_rank(C_y) == len(CHANNELS) - 1
    ev = np.linalg.eigvalsh(C_z)
    assert ev[0] > 0 and ev[-1] / ev[0] < 1e6


def test_projection_keeps_trials_labels_and_metadata(epochs):
    T = cc.csd_operator(epochs.info)
    out = cc.project(epochs, T, cc.range_basis(T))
    assert np.array_equal(out.events, epochs.events)
    assert out.event_id == epochs.event_id
    assert out.tmin == epochs.tmin and out.info['sfreq'] == epochs.info['sfreq']
    assert out.metadata['recording'].tolist() == epochs.metadata['recording'].tolist()
    assert out.ch_names[0] == 'CSD01' and len(out.ch_names) == len(CHANNELS) - 1
