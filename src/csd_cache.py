#%%
"""
A CSD copy of a benchmark cache: the same epochs, current-source-density transformed,
so the classifier benchmark can run on the signal the TFR maps are drawn from.

    build_csd_cache('MH_FR_LH_RH_fcz_interp_ica80', 'MH_FR_LH_RH_fcz_interp_ica80_csd')
    -> Analysis/<dst>/Cache/<S>_uncentered-epo.fif, <S>_uncentered_meta.json,
       csd_projection.npz

THE TRANSFORM
-------------
Exactly the TFR's: tfr_batch._pick_csd_lowpass picks the 36-channel classifier group and
calls ``mne.preprocessing.compute_current_source_density`` with its defaults. The cache
already holds those 36 channels, band-passed; CSD is spatial and the band-pass temporal,
both linear, so CSD after the cached filter equals CSD before it.

THE PROJECTION
--------------
On a fixed montage CSD is a fixed linear operator T (channels x channels), the same for
every subject. Its null space is the common mode (the ones vector), so CSD data have rank
n - 1 and every trial covariance is singular (cond ~1e16 on 36 channels). OAS would mask
that, but the dead direction then carries only shrinkage noise into the tangent space,
and +drct's inverse square root amplifies it. So the CSD signal Y = T X is written as
Z = U' Y, U the orthonormal basis of T's range (its first n - 1 left singular vectors):
lossless (Y = U Z), label-free, identical for every subject and every trial. U is
orthonormal, so OAS's identity target means the same as it does on the n channels. The
n - 1 output channels (CSD01...) are virtual: fine for decoding scores, not for maps -
csd_projection.npz holds T, U and the channel names to go back.

Imports nothing from src, so it runs (and is tested) without the IPython kernel the rest
of the package needs.
"""

import copy
import json
from datetime import date
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VARIANT = 'uncentered'
# compute_current_source_density's defaults, written out so the meta records them; the TFR
# pipeline calls it with no arguments, i.e. with exactly these.
CSD_PARAMS = {'sphere': 'auto', 'lambda2': 1e-5, 'stiffness': 4, 'n_legendre_terms': 50}


def csd_operator(info):
    """The CSD as a matrix T: column j is the CSD of a unit signal on channel j."""
    n = len(info['ch_names'])
    probe = mne.EpochsArray(np.eye(n)[None], info.copy(), tmin=0, verbose='error')
    out = mne.preprocessing.compute_current_source_density(probe, **CSD_PARAMS,
                                                           verbose='error')
    return out.get_data(copy=True)[0]


def range_basis(T, tol=1e-8):
    """
    Orthonormal basis U of T's range, after checking the null space is the common mode
    and nothing else.
    """
    u, s, vt = np.linalg.svd(T)
    rank = int((s > tol * s[0]).sum())
    n = T.shape[0]
    if rank != n - 1:
        raise ValueError(f'CSD operator has rank {rank}, expected {n - 1}')
    common = abs(vt[-1] @ np.ones(n)) / np.sqrt(n)
    if common < 1 - 1e-6:
        raise ValueError(f'CSD null space is not the common mode (|cos| = {common:.6f})')
    return u[:, :rank]


def project(epochs, T, U):
    """``epochs`` as the projected CSD signal U' T X, in a new EpochsArray."""
    X = epochs.get_data(copy=True)
    Z = np.einsum('kc,ect->ekt', U.T @ T, X, optimize=True)
    names = [f'CSD{i + 1:02d}' for i in range(U.shape[1])]
    info = mne.create_info(names, epochs.info['sfreq'], 'misc')
    return mne.EpochsArray(Z, info, events=epochs.events.copy(),
                           event_id=dict(epochs.event_id), tmin=epochs.tmin,
                           metadata=epochs.metadata, verbose='error')


def _paths(label):
    cache = ROOT / 'Analysis' / label / 'Cache'
    return cache, (lambda s: (cache / f'{s}_{VARIANT}-epo.fif',
                              cache / f'{s}_{VARIANT}_meta.json'))


def build_csd_cache(src_label, dst_label, subjects=None, overwrite=False):
    """
    Write the CSD copy of ``src_label``'s cache under ``dst_label``. Reads the source,
    never writes it. Returns the subjects written.
    """
    src_cache, src_files = _paths(src_label)
    dst_cache, dst_files = _paths(dst_label)
    if subjects is None:
        suffix = f'_{VARIANT}-epo.fif'
        subjects = sorted(p.name[:-len(suffix)] for p in src_cache.glob(f'*{suffix}'))
    if not subjects:
        raise FileNotFoundError(f'no {VARIANT} epochs in {src_cache}')
    dst_cache.mkdir(parents=True, exist_ok=True)

    T = U = ch_names = None
    written = []
    for subject in subjects:
        epo_in, meta_in = src_files(subject)
        epo_out, meta_out = dst_files(subject)
        if epo_out.exists() and meta_out.exists() and not overwrite:
            print(f'  [{subject}] exists, kept')
            continue
        epochs = mne.read_epochs(epo_in, preload=True, verbose='error')
        T_s = csd_operator(epochs.info)
        if T is None:
            T, U, ch_names = T_s, range_basis(T_s), list(epochs.ch_names)
            np.savez(dst_cache / 'csd_projection.npz', T=T, U=U, ch_names=np.array(ch_names))
        if list(epochs.ch_names) != ch_names or not np.allclose(T_s, T, rtol=1e-8,
                                                                atol=1e-10 * abs(T).max()):
            raise ValueError(f'{subject}: channels or CSD operator differ from the first '
                             f"subject's - one projection would not fit every subject")
        out = project(epochs, T, U)
        out.save(epo_out, overwrite=True, verbose='error')

        source_meta = json.loads(meta_in.read_text())
        meta = copy.deepcopy(source_meta)
        meta['ch_names'] = list(out.ch_names)
        meta['built'] = date.today().isoformat()
        meta['csd'] = {
            'source_label': src_label,
            'source_built': source_meta.get('built'),
            'source_ch_names': ch_names,
            'function': 'mne.preprocessing.compute_current_source_density',
            'params': CSD_PARAMS,
            'applied': 'after the cache (to its band-passed, ICA-cleaned channels), as the '
                       'TFR pipeline does; params.PerformCsd refers to CSD inside '
                       'EEG_Preprocessing and stays False',
            'projection': f'orthonormal basis of the CSD range: {len(ch_names)} channels -> '
                          f'{U.shape[1]} virtual channels, lossless (common mode is the '
                          'CSD null space); T and U in csd_projection.npz',
            'n_out': int(U.shape[1]),
        }
        meta_out.write_text(json.dumps(meta, indent=1, default=str))
        written.append(subject)
        print(f'  [{subject}] {len(out)} epochs, {len(ch_names)} -> {U.shape[1]} channels')
    return written
