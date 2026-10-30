#%%
"""
What csp+lda+drct learned: its CSP components, checked for interpretability.

csp+lda+drct scored well in the benchmark (src/benchmark.py). A good score does not say
WHAT it decodes: CSP maximises variance ratios and will happily pick temporalis EMG or
eye movement if that separates the classes. This module fits the same pipeline on every
trial of a subject (for interpretation - scoring is the benchmark's job) and asks of each
component:

    where is it?          its sensor PATTERN (forward model, csp_core) - lateralised over
                          the hand knobs, central, or on the montage's edge?
    what does it track?   which class loses variance (ERD) in it, and its LDA weight
    in which band?        the class-difference spectrum: mu (8-13) vs beta (13-30)
    when?                 its ERD time course around the cue, from the full epochs

Two datasets, same trials:
    A  the benchmark data - fcz_interp, zero-phase FIR, no ICA, window [0, 5) s
    B  causal (forward IIR) + ICA - the artifact-cleaned version; ICA80 by default,
       switched with use_dataset_b (e.g. to causal + ICA90)
A component that is artifact-driven should lose its edge weight (or vanish) from A to B.

Models:
    4class      csp+lda+drct at each subject's modal benchmark n_components (mostly 8)
    pairs       2-class csp+lda+drct, 4 components: RH-LH, MH-RH, MH-LH, MH-FR
    plain       the 4-class model without drct, as a sanity reference for the patterns

    Stage 1  run_csp_batch(dataset)      per subject: fits, patterns, profiles -> npz + figures
    Stage 2  summarize_csp()             group maps, metrics, A vs B, CV scores, figures

Output: ``Analysis/<label>/CSP/``.

NOTE: under IPython, importing this module (through ``src.preprocessing``) switches
matplotlib to the Qt backend for interactive figures; a plain interpreter is fine too.
"""

import json
from types import SimpleNamespace

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

from . import csp_core as CC
from .analysis_common import _batch_backend, _cache_paths, _savefig
from .analysis_common import project_paths as _common_paths
from .benchmark import VARIANT, base_params, cached_subjects, load_subject
from .benchmark_core import (align_by_recording, describe, fold_assignment,
                             paired_summary, recording_references, trial_covariances)
from .training import build_classifier

DATASETS = {'A': 'MH_FR_LH_RH_fcz_interp',
            'B': 'MH_FR_LH_RH_fcz_interp_causal_ica80'}
DATASET_NAMES = {'A': 'benchmark (FIR, no ICA)', 'B': 'causal + ICA80'}
PAIRS = {'RH_LH': ('RightHand', 'LeftHand'), 'MH_RH': ('MiddleHand', 'RightHand'),
         'MH_LH': ('MiddleHand', 'LeftHand'), 'MH_FR': ('MiddleHand', 'FixatedRest')}
CLASSES = ('LeftHand', 'RightHand', 'MiddleHand', 'FixatedRest')
ABBR = {'LeftHand': 'LH', 'RightHand': 'RH', 'MiddleHand': 'MH', 'FixatedRest': 'FR'}
BINARY_COMPONENTS = 4
MIN_RECORDING_TRIALS = 10          # the benchmark's +drct fallback threshold
TIME_WIN, TIME_STEP = 0.5, 0.1      # ERD time course: sliding log-variance, s
BASELINE = (-2.0, -0.5)             # the TFR baseline, inside fixation on every trial
MU, BETA = (8.0, 13.0), (13.0, 30.0)

CAVEATS = [
    "Models are fitted on ALL of a subject's trials, for interpretation; their accuracy is "
    "the benchmark's (nested CV) or cv_scores.csv (fixed n_components, the benchmark folds).",
    "Patterns are forward models (csp_core); under +drct each recording's pattern is "
    "M_r^1/2 a' and the reported map is their trial-weighted mean.",
    "A pattern's sign is arbitrary: group maps are sign-aligned to the group mean, and the "
    "metrics use squared weights (energy), so they are sign-free.",
    "'Favours' = the class whose variance is LOWEST in the component (ERD). A component can "
    "also carry a class's power INCREASE; the z-scored class profile shows both.",
    "4class n_components = each subject's modal benchmark choice from {4, 6, 8}; 8 was the "
    "grid's ceiling for 17 of 21 subjects, so more components might have scored better.",
]


def use_dataset_b(label, name):
    """
    Point dataset B at another cache label for this process, e.g. causal + ICA90.

    Outputs follow the label (``Analysis/<label>/CSP/``), so running B on one ICA variant
    never overwrites another's; every figure title and the summary JSON read DATASET_NAMES,
    so the name travels with it. Dataset A (the benchmark data) is fixed.
    """
    DATASETS['B'] = label
    DATASET_NAMES['B'] = name


def csp_paths(dataset):
    return _common_paths(None, DATASETS[dataset], None, analysis='CSP')


def benchmark_n_components(subject):
    """The subject's most frequent inner-CV choice for 4-class csp+lda+drct."""
    root = _common_paths(None, DATASETS['A'], None, analysis='Benchmark')
    entry = json.loads((root.metrics_individual / '4class' / 'csp+lda+drct'
                        / f'{subject}.json').read_text())
    picks = [f['best_params']['csp__n_components'] for f in entry['folds']
             if f.get('best_params')]
    values, counts = np.unique(picks, return_counts=True)
    return int(values[np.argmax(counts)])


def fit_csp(X, y, recording, n_components, params, drct=True, train_idx=None):
    """
    csp+lda(+drct) fitted on ``train_idx`` (default: every trial), exactly the benchmark's
    pipeline (training.build_classifier). Returns the fitted pieces and the patterns in
    SENSOR space.
    """
    train_idx = np.arange(len(X)) if train_idx is None else np.asarray(train_idx)
    refs, weights = None, None
    if drct:
        refs, _ = recording_references(trial_covariances(X), recording, train_idx,
                                       MIN_RECORDING_TRIALS)
        Xa = align_by_recording(X, recording, refs)
        weights = {r: max(int((recording[train_idx] == r).sum()), 1) for r in refs}
    else:
        Xa = X
    clf, _, _ = build_classifier(dict(params, pipeline_name='csp+lda',
                                      n_components=int(n_components)))
    with mne.utils.use_log_level('WARNING'):
        clf.fit(Xa[train_idx], y[train_idx])
    csp, lda = clf.named_steps['csp'], clf.named_steps['classifier_LDA']
    aligned = csp.patterns_[:n_components]
    patterns = CC.sensor_patterns(aligned, refs, weights) if drct else aligned
    return SimpleNamespace(clf=clf, csp=csp, lda=lda, refs=refs, Xa=Xa,
                           filters=csp.filters_[:n_components], patterns=patterns,
                           features=csp.transform(Xa), n_components=int(n_components))


def _importance(lda, n_components):
    """|LDA coefficient| per (scaled) component, averaged over the class rows."""
    coef = np.atleast_2d(lda.coef_)[:, :n_components]
    return np.abs(coef).mean(axis=0)


def _full_epochs(dataset, subject):
    """The subject's uncropped epochs from the dataset's cache (read-only)."""
    cache = _cache_paths(subject, VARIANT, csp_paths(dataset))
    return mne.read_epochs(cache.epochs, preload=True, verbose='error')


def component_spectra(fit, y, sfreq, a, b):
    """Per component: the class-a and class-b mean Welch PSD over [0, 5) s, and the share of
    the |difference| that lies in mu (vs mu + beta)."""
    sources = np.einsum('kc,nct->nkt', fit.filters, fit.Xa)          # trials x comps x time
    freqs, psd = welch(sources, fs=sfreq, nperseg=int(sfreq), axis=-1)
    keep = (freqs >= 6) & (freqs <= 34)
    pa, pb = psd[y == a].mean(axis=0)[:, keep], psd[y == b].mean(axis=0)[:, keep]
    f = freqs[keep]
    diff = np.abs(np.log10(pa) - np.log10(pb))
    mu = diff[:, (f >= MU[0]) & (f < MU[1])].sum(axis=1)
    beta = diff[:, (f >= BETA[0]) & (f < BETA[1])].sum(axis=1)
    return f, pa, pb, mu / np.where(mu + beta == 0, 1.0, mu + beta)


def component_timecourses(fit, epochs, recording, y, classes):
    """Per component and class: sliding log-variance around the cue, baseline-corrected.
    The drct whitening of each trial's recording is applied first, as in the fit."""
    X = epochs.get_data()
    if fit.refs is not None:
        X = align_by_recording(X, recording, fit.refs)
    sources = np.einsum('kc,nct->nkt', fit.filters, X)
    sfreq, t0 = epochs.info['sfreq'], epochs.times[0]
    width, step = int(TIME_WIN * sfreq), int(TIME_STEP * sfreq)
    starts = np.arange(0, sources.shape[-1] - width + 1, step)
    centers = t0 + (starts + width / 2) / sfreq
    logvar = np.stack([np.log(sources[..., s:s + width].var(axis=-1)) for s in starts], axis=-1)
    base = (centers >= BASELINE[0]) & (centers <= BASELINE[1])
    logvar = logvar - logvar[..., base].mean(axis=-1, keepdims=True)
    curves = np.stack([logvar[y == c].mean(axis=0) for c in classes])  # K x comps x time
    return centers, curves


def run_subject_csp(subject, dataset, save_figs=True):
    """Every model for one subject on one dataset -> ``CSP/Subjects/<subject>.npz`` (+ json)."""
    paths = csp_paths(dataset)
    data = load_subject(subject, paths=paths)
    params = base_params(data.meta, data.sfreq)
    epochs = _full_epochs(dataset, subject)
    names = {code: name for name, code in epochs.event_id.items()}
    y_full = np.array([names[c] for c in epochs.events[:, 2]])
    assert (y_full == data.y).all(), f'{subject}: full epochs and window disagree on labels'
    rec = data.recording
    out, record = {}, {'subject': subject, 'dataset': dataset, 'ch_names': data.ch_names}

    n4 = benchmark_n_components(subject)
    for model, drct in (('4class', True), ('plain', False)):
        fit = fit_csp(data.X, data.y, rec, n4, params, drct=drct)
        z, favours = CC.class_profile(fit.features, data.y, list(CLASSES))
        centers, curves = component_timecourses(fit, epochs, rec, data.y, list(CLASSES))
        out.update({f'{model}_patterns': fit.patterns, f'{model}_z': z,
                    f'{model}_importance': _importance(fit.lda, n4),
                    f'{model}_timecourse': curves})
        record[f'{model}_favours'] = favours
        record[f'{model}_n_components'] = n4
    out['time_centers'] = centers

    for pair, (a, b) in PAIRS.items():
        keep = np.isin(data.y, (a, b))
        fit = fit_csp(data.X[keep], data.y[keep], rec[keep], BINARY_COMPONENTS, params)
        d = CC.separation(fit.features, data.y[keep], a, b)
        f, pa, pb, mu_share = component_spectra(fit, data.y[keep], data.sfreq, a, b)
        centers, curves = component_timecourses(fit, epochs[keep], rec[keep], data.y[keep],
                                                [a, b])
        out.update({f'{pair}_patterns': fit.patterns, f'{pair}_d': d,
                    f'{pair}_importance': _importance(fit.lda, BINARY_COMPONENTS),
                    f'{pair}_psd_a': pa, f'{pair}_psd_b': pb, f'{pair}_mu_share': mu_share,
                    f'{pair}_timecourse': curves})
    out['freqs'] = f

    folder = paths.out / 'Subjects'
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f'{subject}.npz', **out)
    (folder / f'{subject}.json').write_text(json.dumps(record, indent=1))
    if save_figs:
        with _batch_backend():
            _save_subject_figure(subject, dataset, out, record, epochs.copy().pick('eeg').info,
                                 paths)
    return out, record


def cv_scores(subject, dataset, n_components=None):
    """Balanced accuracy of 4-class csp+lda+drct on the benchmark folds (5 x 2, seed 22) with
    a FIXED n_components (no inner search), so A and B are compared like for like."""
    data = load_subject(subject, paths=csp_paths(dataset))
    params = base_params(data.meta, data.sfreq)
    n = n_components or benchmark_n_components(subject)
    folds = fold_assignment(data.y, 5, 2, 22)
    scores = []
    for train_idx, test_idx in folds:
        fit = fit_csp(data.X, data.y, data.recording, n, params, train_idx=train_idx)
        pred = fit.clf.predict(fit.Xa[test_idx])
        recalls = [np.mean(pred[data.y[test_idx] == c] == c) for c in CLASSES]
        scores.append(float(np.mean(recalls)))
    return float(np.mean(scores))


def run_csp_batch(dataset, subjects=None, save_figs=True, with_cv=True):
    """Stage 1 for every cached subject of one dataset; failures are reported, not fatal."""
    paths = csp_paths(dataset)
    subjects = subjects or cached_subjects(paths)
    failures, cv = {}, []
    for i, subject in enumerate(subjects, 1):
        print(f'[{i}/{len(subjects)}] {subject} ({dataset})', flush=True)
        try:
            run_subject_csp(subject, dataset, save_figs)
            if with_cv:
                cv.append({'subject': subject, 'dataset': dataset,
                           'n_components': benchmark_n_components(subject),
                           'bal_acc': cv_scores(subject, dataset)})
        except Exception as err:
            failures[subject] = f'{type(err).__name__}: {err}'
            print(f'  !! FAILED {subject}: {failures[subject]}', flush=True)
        finally:
            plt.close('all')
    if cv:
        pd.DataFrame(cv).to_csv(paths.out / 'cv_scores.csv', index=False)
    return failures


#%%
# ============================================================
# Stage 2: group
# ============================================================

def _load(dataset):
    folder = csp_paths(dataset).out / 'Subjects'
    subjects = sorted(p.stem for p in folder.glob('*.npz'))
    data = {s: dict(np.load(folder / f'{s}.npz')) for s in subjects}
    meta = {s: json.loads((folder / f'{s}.json').read_text()) for s in subjects}
    return data, meta


def _picked(data, meta, subject, model, target=None, pair=None, direction=None):
    """One component per subject: for 4class, the one with the lowest z for ``target``
    (strongest ERD relative to the other classes); for a pair, the one with the most
    negative (direction 'a') or most positive (direction 'b') separation."""
    d = data[subject]
    if pair is None:
        z = d[f'{model}_z']
        k = int(np.argmin(z[CLASSES.index(target)]))
        return d[f'{model}_patterns'][k], k
    sep = d[f'{pair}_d']
    k = int(np.argmin(sep) if direction == 'a' else np.argmax(sep))
    return d[f'{pair}_patterns'][k], k


def _metrics(pattern, ch_names):
    return {'edge_fraction': CC.roi_energy_fraction(pattern, ch_names, CC.EDGE_CHANNELS),
            'lateralization': CC.lateralization_index(pattern, ch_names),
            'midline_fraction': CC.roi_energy_fraction(pattern, ch_names, CC.MID_ROI),
            'left_fraction': CC.roi_energy_fraction(pattern, ch_names, CC.LEFT_ROI),
            'right_fraction': CC.roi_energy_fraction(pattern, ch_names, CC.RIGHT_ROI)}


def component_table(dataset):
    """One row per subject x selected component: which model/target, and its metrics."""
    data, meta = _load(dataset)
    rows, maps = [], {}
    for s in data:
        ch = meta[s]['ch_names']
        for c in CLASSES:
            p, k = _picked(data, meta, s, '4class', target=c)
            rows.append({'dataset': dataset, 'subject': s, 'model': '4class',
                         'component': f'ERD {ABBR[c]}', 'index': k,
                         'importance': float(data[s]['4class_importance'][k]),
                         **_metrics(p, ch)})
            maps.setdefault(('4class', f'ERD {ABBR[c]}'), []).append(p)
        for pair, (a, b) in PAIRS.items():
            for direction, cls in (('a', a), ('b', b)):
                p, k = _picked(data, meta, s, None, pair=pair, direction=direction)
                rows.append({'dataset': dataset, 'subject': s, 'model': pair,
                             'component': f'ERD {ABBR[cls]}', 'index': k,
                             'separation_d': float(data[s][f'{pair}_d'][k]),
                             'importance': float(data[s][f'{pair}_importance'][k]),
                             'mu_share': float(data[s][f'{pair}_mu_share'][k]),
                             **_metrics(p, ch)})
                maps.setdefault((pair, f'ERD {ABBR[cls]}'), []).append(p)
    return pd.DataFrame(rows), maps, next(iter(meta.values()))['ch_names']


def summarize_csp(save_figs=True):
    """
    Group summary over both datasets -> ``Analysis/<B label>/CSP/Group/``:
        components.csv      one row per subject x selected component x dataset
        group_maps.npz      sign-aligned group-mean patterns and their consistency
        tests.csv           lateralization / midline / edge tests across subjects
        a_vs_b.csv          ICA effect on each component's edge fraction, and A-B similarity
        cv_scores.csv       fixed-n 4-class balanced accuracy, A and B, paired
    """
    from .tfr_stats import exact_sign_flip_test

    def flip(values):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        return float(exact_sign_flip_test(v[:, None]).p_raw[0]) if len(v) > 1 else float('nan')

    out = csp_paths('B').out / 'Group'
    out.mkdir(parents=True, exist_ok=True)
    tables, maps, consistency, raw_maps = [], {}, [], {}
    for dataset in ('A', 'B'):
        table, dataset_maps, ch_names = component_table(dataset)
        tables.append(table)
        raw_maps[dataset] = dataset_maps
        for key, patterns in dataset_maps.items():
            aligned = CC.align_signs(np.array(patterns))
            maps[(dataset,) + key] = aligned.mean(axis=0)
            consistency.append({'dataset': dataset, 'model': key[0], 'component': key[1],
                                'n': len(patterns),
                                'consistency': CC.spatial_consistency(np.array(patterns))})
    components = pd.concat(tables, ignore_index=True)
    components.to_csv(out / 'components.csv', index=False)
    consistency = pd.DataFrame(consistency)
    consistency.to_csv(out / 'consistency.csv', index=False)
    np.savez_compressed(out / 'group_maps.npz',
                        **{'|'.join(k): v for k, v in maps.items()}, ch_names=np.array(ch_names))

    tests = []
    for dataset in ('A', 'B'):
        c = components[components['dataset'] == dataset]
        for model in ('4class', 'RH_LH'):
            rh = c[(c['model'] == model) & (c['component'] == 'ERD RH')].set_index('subject')
            lh = c[(c['model'] == model) & (c['component'] == 'ERD LH')].set_index('subject')
            for name, values in ((f'{model}: LI of ERD-RH (expect > 0, left)', rh['lateralization']),
                                 (f'{model}: LI of ERD-LH (expect < 0, right)', lh['lateralization']),
                                 (f'{model}: LI ERD-RH minus ERD-LH (expect > 0)',
                                  (rh['lateralization'] - lh['lateralization']).dropna())):
                tests.append({'dataset': dataset, 'test': name, **describe(values),
                              'k_pos': int((values > 0).sum()), 'p': flip(values)})
        for model, hand in (('MH_RH', 'RH'), ('MH_LH', 'LH')):
            mh = c[(c['model'] == model) & (c['component'] == 'ERD MH')].set_index('subject')
            hd = c[(c['model'] == model) & (c['component'] == f'ERD {hand}')].set_index('subject')
            delta = (mh['midline_fraction'] - hd['midline_fraction']).dropna()
            tests.append({'dataset': dataset,
                          'test': f'{model}: midline share, ERD-MH minus ERD-{hand}',
                          **describe(delta), 'k_pos': int((delta > 0).sum()), 'p': flip(delta)})
    tests = pd.DataFrame(tests)
    tests.to_csv(out / 'tests.csv', index=False)

    a = components[components['dataset'] == 'A'].set_index(['subject', 'model', 'component'])
    b = components[components['dataset'] == 'B'].set_index(['subject', 'model', 'component'])
    common = a.index.intersection(b.index)
    subjects_a = list(dict.fromkeys(components.loc[components['dataset'] == 'A', 'subject']))
    subjects_b = list(dict.fromkeys(components.loc[components['dataset'] == 'B', 'subject']))
    ab = []
    for (model, comp) in sorted({(m, c) for _, m, c in common}):
        idx = [i for i in common if i[1] == model and i[2] == comp]
        delta = b.loc[idx, 'edge_fraction'].to_numpy() - a.loc[idx, 'edge_fraction'].to_numpy()
        by_a = dict(zip(subjects_a, raw_maps['A'][(model, comp)]))
        by_b = dict(zip(subjects_b, raw_maps['B'][(model, comp)]))
        sims = [abs(np.corrcoef(by_a[s], by_b[s])[0, 1]) for s, _, _ in idx]
        ab.append({'model': model, 'component': comp, 'n': len(idx),
                   'edge_A': float(a.loc[idx, 'edge_fraction'].mean()),
                   'edge_B': float(b.loc[idx, 'edge_fraction'].mean()),
                   **{f'delta_{k}': v for k, v in paired_summary(pd.Series(delta)).items()
                      if k in ('mean', 'ci95_low', 'ci95_high', 'k_pos', 'k_neg')},
                   'p_edge_change': flip(delta),
                   'similarity_A_B_median': float(np.median(sims))})
    ab = pd.DataFrame(ab)
    ab.to_csv(out / 'a_vs_b.csv', index=False)

    cv = []
    for dataset in ('A', 'B'):
        f = csp_paths(dataset).out / 'cv_scores.csv'
        if f.exists():
            cv.append(pd.read_csv(f))
    cv_table = None
    if cv:
        cv = pd.concat(cv).pivot(index='subject', columns='dataset', values='bal_acc')
        cv_table = pd.DataFrame([{'n': len(cv.dropna()), 'A_mean': cv['A'].mean(),
                                  'B_mean': cv['B'].mean(),
                                  **paired_summary((cv['B'] - cv['A']).dropna()),
                                  'p_signflip': flip((cv['B'] - cv['A']).dropna())}])
        cv_table.to_csv(out / 'cv_scores.csv', index=False)

    (out / 'csp_summary.json').write_text(json.dumps({
        'datasets': {k: {'label': v, 'name': DATASET_NAMES[k]} for k, v in DATASETS.items()},
        'pairs': PAIRS, 'binary_components': BINARY_COMPONENTS, 'caveats': CAVEATS,
        'rois': {'edge': CC.EDGE_CHANNELS, 'left': CC.LEFT_ROI, 'right': CC.RIGHT_ROI,
                 'mid': CC.MID_ROI}}, indent=1, default=str))
    if save_figs:
        info = _full_epochs('B', components['subject'].iloc[0]).pick('eeg').info
        with _batch_backend():
            _save_group_figures(maps, components, consistency, info, out)
    return {'components': components, 'tests': tests, 'a_vs_b': ab, 'cv': cv_table,
            'consistency': consistency}


#%%
# ============================================================
# Figures
# ============================================================

def _topo(ax, pattern, info, title, color='#0b0b0b'):
    vmax = float(np.max(np.abs(pattern))) or 1.0
    mne.viz.plot_topomap(pattern, info, axes=ax, show=False, cmap='RdBu_r',
                         vlim=(-vmax, vmax), contours=0, sensors=True)
    ax.set_title(title, fontsize=7.5, color=color)


def _save_subject_figure(subject, dataset, out, record, info, paths):
    """Two rows: the 4-class components (favoured class, |LDA|), then each pair's two
    strongest components per direction (with d)."""
    from .benchmark import _figure
    n4 = record['4class_n_components']
    n_pair = 2 * len(PAIRS)
    ncols = max(n4, n_pair)
    fig, axes = _figure(2, ncols, figsize=(1.7 * ncols, 5.2), squeeze=False)
    for k in range(ncols):
        ax = axes[0, k]
        if k < n4:
            _topo(ax, out['4class_patterns'][k], info,
                  f"#{k} ERD {ABBR[record['4class_favours'][k]]}\n|w| "
                  f"{out['4class_importance'][k]:.2f}")
        else:
            ax.axis('off')
    k = 0
    for pair, (a, b) in PAIRS.items():
        d = out[f'{pair}_d']
        for idx, cls in ((int(np.argmin(d)), a), (int(np.argmax(d)), b)):
            _topo(axes[1, k], out[f'{pair}_patterns'][idx], info,
                  f'{pair}: ERD {ABBR[cls]}\nd = {d[idx]:.2f}')
            k += 1
    for ax in axes[1, k:]:
        ax.axis('off')
    fig.suptitle(f'{subject} - CSP patterns, {DATASET_NAMES[dataset]}  |  top: 4-class '
                 f'csp+lda+drct (n={n4}); bottom: 2-class, strongest per direction '
                 f'(d < 0: lower variance in the first class of the pair)', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=2.2)
    folder = paths.figures / 'Subjects'
    folder.mkdir(parents=True, exist_ok=True)
    _savefig(fig, folder / f'{subject}_csp_patterns.png', paths)
    plt.close(fig)


def _save_group_figures(maps, components, consistency, info, out):
    from .benchmark import _INK, _INK_2, _MUTED, _figure, _tidy
    from .block_analysis import CLASS_COLORS

    def cons(dataset, model, comp):
        row = consistency[(consistency['dataset'] == dataset) & (consistency['model'] == model)
                          & (consistency['component'] == comp)]
        return float(row['consistency'].iloc[0]) if len(row) else float('nan')

    # 1. group-mean patterns: rows = model x component, columns = dataset A, B
    keys = [('4class', f'ERD {ABBR[c]}') for c in CLASSES]
    for pair, (a, b) in PAIRS.items():
        keys += [(pair, f'ERD {ABBR[a]}'), (pair, f'ERD {ABBR[b]}')]
    ncol = 4
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = _figure(nrow, 2 * ncol, figsize=(2.0 * 2 * ncol, 2.3 * nrow), squeeze=False)
    for i, (model, comp) in enumerate(keys):
        r, c0 = divmod(i, ncol)
        for j, dataset in enumerate(('A', 'B')):
            ax = axes[r, 2 * c0 + j]
            key = (dataset, model, comp)
            if key in maps:
                _topo(ax, maps[key], info, f'{model} {comp} [{dataset}]\n'
                      f'consistency {cons(dataset, model, comp):.2f}')
            else:
                ax.axis('off')
    for i in range(len(keys), nrow * ncol):
        r, c0 = divmod(i, ncol)
        axes[r, 2 * c0].axis('off')
        axes[r, 2 * c0 + 1].axis('off')
    fig.suptitle('Group-mean CSP patterns (sign-aligned, unit norm) - per subject, the '
                 f'component with the strongest ERD for that class\n[A] {DATASET_NAMES["A"]}   '
                 f'[B] {DATASET_NAMES["B"]}   |   consistency = mean |r| between subjects',
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _savefig(fig, out / 'csp_group_patterns.png')
    plt.close(fig)

    # 2. metrics: lateralization, midline share, edge fraction (A vs B)
    fig, axes = _figure(1, 3, figsize=(14, 4.2), squeeze=False)
    panels = (('lateralization', 'lateralization index (+ = left)', 0.0),
              ('midline_fraction', 'midline energy share', None),
              ('edge_fraction', 'edge-channel energy share', None))
    order = [(m, c) for m, c in keys]
    for ax, (col, ylabel, ref) in zip(axes[0], panels):
        for x, (model, comp) in enumerate(order):
            for dx, dataset, marker in ((-0.17, 'A', 'o'), (0.17, 'B', 's')):
                v = components[(components['dataset'] == dataset) & (components['model'] == model)
                               & (components['component'] == comp)][col].to_numpy()
                color = CLASS_COLORS.get(comp.split()[-1], _INK)
                ax.scatter(np.full(len(v), x + dx) + np.linspace(-0.05, 0.05, len(v)), v,
                           s=8, color=color, alpha=0.35 if dataset == 'A' else 0.6,
                           marker=marker, linewidths=0)
                if len(v):
                    ax.plot([x + dx - 0.1, x + dx + 0.1], [np.nanmean(v)] * 2, color=_INK,
                            linewidth=2)
        if ref is not None:
            ax.axhline(ref, color=_MUTED, linestyle='--', linewidth=1)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f'{m}\n{c}' for m, c in order], fontsize=6.5, rotation=60,
                           color=_INK_2)
        ax.set_ylabel(ylabel, fontsize=9, color=_INK_2)
        _tidy(ax)
    axes[0, 0].set_title(f'circles: A ({DATASET_NAMES["A"]}), squares: B '
                         f'({DATASET_NAMES["B"]}); bar = mean', fontsize=8.5, color=_INK)
    fig.tight_layout()
    _savefig(fig, out / 'csp_metrics.png')
    plt.close(fig)
