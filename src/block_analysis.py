#%%
"""
Block-wise performance: does decoding change from block to block of the sitting?

    build_block_map()        which recording files make up each block -> configs/blocks.json
    run_blocks_batch()       every subject x view x task x method
                             -> Analysis/<label>/Blocks/Metrics/Individuals/<view>/<task>/<method>/<S>.json
    summarize_blocks()       per-block tables, paired block contrasts, slopes, figures
                             -> Analysis/<label>/Blocks/Metrics/Group/*.csv, blocks_summary.json,
                                Figures/*.png

THE SITTING. Each participant recorded 3 blocks of 55 trials (15 LH / 15 RH / 15 MH /
10 FR); S02, S09, S04 and S10 recorded 4 (S10's later blocks were 36-trial runs). Some blocks
were split across files after interruptions; configs/blocks.json records which files
form each block, with start times from the XDF headers. **Blocks 1 and 2 never had
feedback. Blocks 3 and 4 had online feedback**: an arrow turned green when a 2 s
sliding-window decoder trained on blocks 1-2 of the same session predicted the cued
class correctly, from the cue onward. So 1->2 is practice without feedback, 2->3 is the
onset of feedback (confounded with time and practice), 3->4 is practice with feedback,
and decoding of a feedback block may include responses to the feedback itself. No part
of a feedback trial is feedback-free, and feedback events are not in the XDF.

THREE VIEWS
    within      train and test inside each block (RepeatedStratifiedKFold 5x5), with the
                trial counts equalised per class across the subject's blocks so every
                block has the same training size: how separable the classes are in
                block k (learning / fatigue).
    lobo        train on every other block, test block k: how consistent block k is
                with the rest (drift). Uses the benchmark's matched imagery-vs-rest
                subsampling, so it lines up exactly with the LORO entries.
    chron       train only on the past. 'cumulative': blocks < k -> block k. 'replay':
                blocks 1-2 -> each feedback block, the online condition (same training
                data as the live decoder; the live system scored 2 s sliding windows,
                this scores the benchmark's single [0, 5) s window, so these are not
                the online feedback rates).

Methods: ts+FGDA (primary: leak-free, no warm-up, tied with the best rows under LORO)
and csp+lda with n_components fixed at 6 (a different feature family; no inner search,
since within-block training sets are ~44 trials).

NOTE: under IPython, importing this module (through ``src.preprocessing``) switches
matplotlib to the Qt backend for interactive figures; a plain interpreter is fine too.
"""

import json
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from .analysis_common import _batch_backend, _cache_paths, _run_provenance, _savefig
from .analysis_common import project_paths as _common_paths
from .benchmark import (LABEL, METHODS, TASK_ORDER, VARIANT, WINDOW, _INK, _INK_2, _MUTED,
                        _NEUTRAL, _SEQUENTIAL, _figure, _heatmap, _sign_flip, _tidy,
                        base_params, cached_subjects, fit_predict, load_subject)
from .benchmark_core import (ABBREV, CALIBRATION_BLOCKS, CLASS_ORDER, FEEDBACK_BLOCKS,
                             IMAGERY, MATCHED_FAMILIES, TASK_FAMILY, TASKS,
                             block_from_filename, block_labels, chronological_folds,
                             confusion_counts, describe, equalize_block_counts,
                             fingerprint, fold_assignment, load_block_map,
                             lobo_folds, match_imagery_counts, metrics_from_cm,
                             paired_summary, slope, xdf_start_time)

#%%
# ============================================================
# Configuration
# ============================================================

ANALYSIS = 'Blocks'
BLOCKS_VERSION = 1
VIEWS = ('within', 'lobo', 'chron')
WITHIN_SPLITS, WITHIN_REPEATS, WITHIN_SEED = 5, 5, 22
CSP_COMPONENTS = 6

BLOCK_METHODS = {
    'ts+FGDA': METHODS['ts+FGDA'],
    'csp+lda@6': replace(METHODS['csp+lda'], name='csp+lda@6', param_grid=(),
                         rationale='CSP log-variance + LDA, n_components fixed at 6 '
                                   '(no inner search: within-block training is ~44 trials).'),
}

# Files the '<SUBJ>_MI<block>' convention does not describe, and a note per participant
# on how their sitting went (interruptions, restarted runs). Both name recording files and
# describe individual sessions, so they live with the registry in the gitignored
# configs/block_overrides.local.json; configs/block_overrides.example.json shows the shape.
BLOCK_OVERRIDES_CONFIG = 'block_overrides.local.json'


def load_block_overrides(root=None):
    """``(overrides, notes)``: ``{recording file: block}`` and ``{subject: note}``.

    Both are empty when the local file is absent, which is right for a cohort whose
    files all follow the naming convention.
    """
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    path = root / 'configs' / BLOCK_OVERRIDES_CONFIG
    if not path.exists():
        return {}, {}
    blob = json.loads(path.read_text(encoding='utf-8'))
    return dict(blob.get('overrides') or {}), dict(blob.get('notes') or {})


CAVEATS = [
    "Blocks 1 and 2 never had feedback; blocks 3 and 4 had online feedback from the cue "
    "onward (an arrow turned green when a 2 s sliding-window decoder trained on blocks 1-2 "
    "predicted the cued class correctly). 1->2 is practice without feedback; 2->3 is the "
    "onset of feedback, confounded with time and practice; 3->4 is practice with feedback. "
    "Decoding of a feedback block may include responses to the feedback itself; no part of "
    "a feedback trial is feedback-free, and feedback events are not recorded in the XDF.",
    "Only S02, S09, S04 and S10 have a block 4, so block 4 is reported descriptively; the "
    "block comparisons use blocks 1-3 of all participants.",
    "Within-block scores are on trial counts equalised per class across each subject's "
    "blocks (imagery classes tied to one count), so blocks are compared at the same training "
    "size; partial blocks (S13 block 1: 40; S10 blocks 2-4: 36) set those counts.",
    "The online-replay view reuses the live decoder's training data (blocks 1-2) with this "
    "benchmark's methods and single [0, 5) s window; it is not the online feedback rate, "
    "which was scored on 2 s sliding windows.",
    "Every participant's blocks were recorded in one sitting, 20-40 min apart: this is "
    "within-session change, not learning across days.",
]


def blocks_paths(root=None):
    return _common_paths(root, LABEL, None, analysis=ANALYSIS)


def block_config_path(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    return root / 'configs' / 'blocks.json'


#%%
# ============================================================
# Step 1: the block map
# ============================================================

def build_block_map(write=True, paths=None):
    """
    ``configs/blocks.json``: per subject, the files of each block in start-time order,
    with trial and class counts and the block's condition.

    Start times come from each XDF header, never from file order - the cache lists split
    files alphabetically ('S13_MI2-2' before 'S13_MI2'). Blocks must come out in time
    order; a map where they do not raises.
    """
    paths = paths or blocks_paths()
    recordings = paths.root / 'Recordings'
    overrides, notes = load_block_overrides(paths.root)
    subjects = {}
    for subject in cached_subjects(paths):
        epochs = mne.read_epochs(_cache_paths(subject, VARIANT, paths).epochs,
                                 preload=False, verbose='error')
        names = {code: name for name, code in epochs.event_id.items()}
        y = np.array([ABBREV[names[c]] for c in epochs.events[:, 2]])
        rec = epochs.metadata['recording'].to_numpy()
        files = []
        for f in pd.unique(rec):
            sel = rec == f
            files.append({'file': str(f), 'start': xdf_start_time(recordings / f),
                          'n_trials': int(sel.sum()),
                          'counts': {c: int((y[sel] == c).sum()) for c in ('LH', 'RH', 'MH', 'FR')},
                          'block': block_from_filename(str(f), overrides)})
        blocks = {}
        for b in sorted({f['block'] for f in files}):
            parts = sorted((f for f in files if f['block'] == b), key=lambda f: f['start'])
            blocks[str(b)] = {
                'condition': 'feedback' if b in FEEDBACK_BLOCKS else 'calibration',
                'files': [{k: v for k, v in f.items() if k != 'block'} for f in parts],
                'n_trials': sum(f['n_trials'] for f in parts),
                'counts': {c: sum(f['counts'][c] for f in parts) for c in ('LH', 'RH', 'MH', 'FR')},
            }
        starts = [blocks[b]['files'][0]['start'] for b in blocks]
        if starts != sorted(starts):
            raise ValueError(f'{subject}: blocks are not in start-time order: {starts}')
        n_total = sum(bl['n_trials'] for bl in blocks.values())
        if n_total != len(rec):
            raise ValueError(f'{subject}: blocks hold {n_total} trials, the cache {len(rec)}')
        subjects[subject] = {'n_blocks': len(blocks), 'n_trials': n_total,
                             'blocks': blocks, 'note': notes.get(subject, '')}
    payload = {
        'description': 'Recording files per block of the sitting. Blocks 1-2: no feedback '
                       '(calibration). Blocks 3-4: online feedback. Built by '
                       'src/block_analysis.build_block_map from XDF header start times and '
                       'the fcz_interp cache; split-block assignments confirmed with the '
                       'user on 2026-09-27.',
        'built': datetime.now().isoformat(timespec='seconds'),
        'overrides': overrides,
        'subjects': subjects,
    }
    if write:
        path = block_config_path(paths.root)
        path.write_text(json.dumps(payload, indent=1))
        print(f'wrote {path.relative_to(paths.root)}')
    return payload


def block_map_table(payload):
    """One row per subject x block, for review."""
    rows = []
    for subject, spec in payload['subjects'].items():
        for b, bl in spec['blocks'].items():
            rows.append({'subject': subject, 'block': int(b), 'condition': bl['condition'],
                         'files': ' + '.join(f['file'].split('_', 1)[1].replace('.xdf', '')
                                             for f in bl['files']),
                         'start': bl['files'][0]['start'][11:16],
                         'n': bl['n_trials'],
                         'LH/RH/MH/FR': '/'.join(str(bl['counts'][c]) for c in ('LH', 'RH', 'MH', 'FR'))})
    return pd.DataFrame(rows)


#%%
# ============================================================
# Stage 1: per-block fits
# ============================================================

CANARY_WINDOW = (-3.0, 0.0)     # fixation only, before the cue: must decode at chance


def _entry_path(paths, view, task, method, subject, canary=False):
    base = paths.metrics_individual / ('_canary' if canary else '')
    return base / view / task / method / f'{subject}.json'


def _stored_fingerprint(path):
    try:
        return json.loads(path.read_text()).get('fingerprint')
    except (OSError, ValueError):
        return None


def _config(view, task, method, subject_map, meta, window=WINDOW):
    return {'blocks_version': BLOCKS_VERSION, 'view': view, 'task': task,
            'method': method.spec(), 'csp_components': CSP_COMPONENTS,
            'window_s': list(window),
            'within_cv': [WITHIN_SPLITS, WITHIN_REPEATS, WITHIN_SEED] if view == 'within' else None,
            'block_map': {b: bl for b, bl in subject_map['blocks'].items()},
            'cache': {'built': meta.get('built'), 'files': meta.get('files')}}


def _fit(method, X_tr, y_tr, X_te, params):
    fold_params = dict(params, n_components=CSP_COMPONENTS)
    return fit_predict(method, X_tr, y_tr, X_te, fold_params)


def run_subject_blocks(subject, views=VIEWS, tasks=None, methods=None, paths=None,
                       skip_done=True, block_map=None, canary=False):
    """
    Every requested (view, task, method) cell for one subject; each saved as JSON.

    ``canary=True`` runs on the pre-cue fixation window instead and writes under
    Individuals/_canary/, which Stage 2 never reads: every block must decode at chance.
    """
    paths = paths or blocks_paths()
    block_map = block_map or load_block_map(block_config_path(paths.root))
    subject_map = block_map[subject]
    tasks = list(tasks or TASK_ORDER)
    methods = list(methods or BLOCK_METHODS)
    window = CANARY_WINDOW if canary else WINDOW
    started = time.perf_counter()

    data = load_subject(subject, paths, window)
    params = base_params(data.meta, data.sfreq)
    block = block_labels(data.recording, subject_map)
    matched = match_imagery_counts(data.y, data.recording, IMAGERY, 22)
    equal = equalize_block_counts(data.y, block, data.recording, WITHIN_SEED, tied=IMAGERY)

    done = 0
    for view in views:
        for task in tasks:
            classes = TASKS[task]
            in_task = np.isin(data.y, classes)
            for name in methods:
                method = BLOCK_METHODS[name]
                config = _config(view, task, method, subject_map, data.meta, window)
                fp = fingerprint(config)
                path = _entry_path(paths, view, task, name, subject, canary)
                if skip_done and _stored_fingerprint(path) == fp:
                    continue
                records = []
                if view == 'within':
                    for b in sorted(np.unique(block)):
                        rows = np.flatnonzero(in_task & equal & (block == b))
                        folds = fold_assignment(data.y[rows], WITHIN_SPLITS, WITHIN_REPEATS,
                                                WITHIN_SEED)
                        for k, (tr, te) in enumerate(folds):
                            y_pred, _ = _fit(method, data.X[rows[tr]], data.y[rows[tr]],
                                             data.X[rows[te]], params)
                            records.append({'scheme': 'within', 'test_block': int(b),
                                            'train_blocks': [int(b)], 'fold': k,
                                            'repeat': k // WITHIN_SPLITS,
                                            'test_idx': rows[te].tolist(),
                                            'y_true': data.y[rows[te]].tolist(),
                                            'y_pred': y_pred.tolist()})
                else:
                    keep = in_task & (matched if TASK_FAMILY[task] in MATCHED_FAMILIES else True)
                    if view == 'lobo':
                        folds = [('lobo', b, sorted(set(block[tr])), tr, te)
                                 for b, tr, te in lobo_folds(block)]
                    else:
                        folds = chronological_folds(block)
                    for scheme, b, train_blocks, tr, te in folds:
                        tr, te = tr[keep[tr]], te[keep[te]]
                        if not len(te) or set(classes) - set(data.y[tr]):
                            continue
                        y_pred, _ = _fit(method, data.X[tr], data.y[tr], data.X[te], params)
                        records.append({'scheme': scheme, 'test_block': int(b),
                                        'train_blocks': [int(t) for t in train_blocks],
                                        'fold': 0, 'repeat': 0, 'test_idx': te.tolist(),
                                        'y_true': data.y[te].tolist(),
                                        'y_pred': y_pred.tolist()})
                entry = {'subject': subject, 'view': view, 'task': task,
                         'family': TASK_FAMILY[task], 'classes': list(classes),
                         'method': name, 'fingerprint': fp, 'config': config,
                         'timestamp': datetime.now().isoformat(timespec='seconds'),
                         'records': records}
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(entry, indent=1, default=str))
                done += 1
    print(f'  [{subject}] {done} cell(s) in {time.perf_counter() - started:.0f}s', flush=True)


def run_blocks_batch(subjects=None, views=VIEWS, tasks=None, methods=None, paths=None,
                     skip_done=True):
    """Stage 1 for every subject; resumable, a failing subject is reported, not fatal."""
    paths = paths or blocks_paths()
    subjects = list(subjects) if subjects is not None else cached_subjects(paths)
    block_map = load_block_map(block_config_path(paths.root))
    failures = {}
    for i, subject in enumerate(subjects, 1):
        print(f'[{i}/{len(subjects)}] {subject}', flush=True)
        try:
            run_subject_blocks(subject, views, tasks, methods, paths, skip_done, block_map)
        except Exception as err:
            failures[subject] = f'{type(err).__name__}: {err}'
            print(f'  [{subject}] FAILED: {failures[subject]}', flush=True)
    return failures


#%%
# ============================================================
# Stage 2: per-block metrics and statistics
# ============================================================

def load_block_entries(paths=None, canary=False):
    """Every stored entry of the main run (or of the canary), never the two mixed."""
    paths = paths or blocks_paths()
    base = paths.metrics_individual / ('_canary' if canary else '')
    return [json.loads(p.read_text())
            for view in VIEWS for p in sorted((base / view).rglob('*.json'))]


def block_frame(entries):
    """One row per subject x view x scheme x test block x task x method."""
    rows = []
    for e in entries:
        classes = e['classes']
        groups = {}
        for r in e['records']:
            groups.setdefault((r['scheme'], r['test_block'], tuple(r['train_blocks'])), []).append(r)
        for (scheme, b, train_blocks), recs in groups.items():
            y_true = np.concatenate([r['y_true'] for r in recs])
            y_pred = np.concatenate([r['y_pred'] for r in recs])
            if set(classes) - set(y_true):
                continue
            m = metrics_from_cm(confusion_counts(y_true, y_pred, classes), classes)
            row = {'subject': e['subject'], 'view': e['view'], 'scheme': scheme,
                   'task': e['task'], 'family': e['family'], 'method': e['method'],
                   'block': int(b), 'train_blocks': '+'.join(map(str, train_blocks)),
                   'condition': 'feedback' if b in FEEDBACK_BLOCKS else 'calibration',
                   'n_test': int(len(set(i for r in recs for i in r['test_idx']))),
                   'balanced_accuracy': m['balanced_accuracy'], 'accuracy': m['accuracy'],
                   'f1_macro': m['f1_macro']}
            for c in classes:
                row[f'recall_{ABBREV[c]}'] = m['recall'][c]
                row[f'f1_{ABBREV[c]}'] = m['f1'][c]
            rows.append(row)
    return pd.DataFrame(rows)


def block_group_table(frame):
    """Group mean, SD and 95% t-interval per view x scheme x task x method x block."""
    rows = []
    keys = ['view', 'scheme', 'task', 'method', 'block']
    for key, sub in frame.groupby(keys, sort=True):
        stats = describe(sub['balanced_accuracy'])
        row = dict(zip(keys, key), condition=sub['condition'].iloc[0],
                   n_subjects=stats['n'], balanced_accuracy=stats['mean'],
                   ci95_low=stats['ci95_low'], ci95_high=stats['ci95_high'],
                   sd=stats['sd'])
        for c in TASKS[key[2]]:
            row[f'recall_{ABBREV[c]}'] = float(sub[f'recall_{ABBREV[c]}'].mean())
        rows.append(row)
    return pd.DataFrame(rows)


BLOCK_CONTRASTS = (('2-1', 2, 1), ('3-2', 3, 2), ('3-1', 3, 1))


def block_contrasts(frame, n_permutations='all'):
    """
    Paired block differences (2-1, 3-2, 3-1) per view x task x method, over subjects
    with blocks 1-3, for balanced accuracy and every class's recall; plus each subject's
    slope over blocks 1-3 tested against 0. The three differences form one tmax family.
    Only the views where every block is a test block (within, lobo).
    """
    rows = []
    for (view, task, method), sub in frame[frame['view'].isin(['within', 'lobo'])].groupby(
            ['view', 'task', 'method'], sort=True):
        metrics = ['balanced_accuracy'] + [f'recall_{ABBREV[c]}' for c in TASKS[task]]
        for metric in metrics:
            wide = sub.pivot_table(index='subject', columns='block', values=metric,
                                   aggfunc='first')
            if not {1, 2, 3} <= set(wide.columns):
                continue
            wide = wide[[1, 2, 3]].dropna()
            D = pd.DataFrame({name: wide[a] - wide[b] for name, a, b in BLOCK_CONTRASTS})
            p_raw, p_tmax = _sign_flip(D, n_permutations)
            for j, (name, _, _) in enumerate(BLOCK_CONTRASTS):
                rows.append({'view': view, 'task': task, 'method': method, 'metric': metric,
                             'contrast': name, **paired_summary(D[name]),
                             'p_signflip': float(p_raw[j]), 'p_tmax': float(p_tmax[j])})
            slopes = pd.Series([slope(r) for r in wide.to_numpy()], index=wide.index)
            p_raw, _ = _sign_flip(slopes.to_frame(), n_permutations)
            rows.append({'view': view, 'task': task, 'method': method, 'metric': metric,
                         'contrast': 'slope 1-3', **paired_summary(slopes),
                         'p_signflip': float(p_raw[0]), 'p_tmax': float(p_raw[0])})
    return pd.DataFrame(rows)


def class_slope_contrasts(frame, n_permutations='all'):
    """
    Does Middle Hand change differently? Per view x method (four-class): each subject's
    recall slope over blocks 1-3 for every class, and MH's slope minus the mean of the
    two hands' slopes.
    """
    rows = []
    four = frame[(frame['task'] == '4class') & frame['view'].isin(['within', 'lobo'])]
    for (view, method), sub in four.groupby(['view', 'method'], sort=True):
        slopes = {}
        for c in CLASS_ORDER:
            wide = sub.pivot_table(index='subject', columns='block',
                                   values=f'recall_{ABBREV[c]}', aggfunc='first')
            if not {1, 2, 3} <= set(wide.columns):
                continue
            wide = wide[[1, 2, 3]].dropna()
            slopes[ABBREV[c]] = pd.Series([slope(r) for r in wide.to_numpy()], index=wide.index)
        S = pd.DataFrame(slopes).dropna()
        if S.empty:
            continue
        S['MH-hands'] = S['MH'] - (S['LH'] + S['RH']) / 2
        p_raw, _ = _sign_flip(S, n_permutations)
        for j, col in enumerate(S.columns):
            rows.append({'view': view, 'method': method, 'quantity': f'recall slope {col}',
                         **paired_summary(S[col]), 'p_signflip': float(p_raw[j])})
    return pd.DataFrame(rows)


def summarize_blocks(paths=None, n_permutations='all', save_figs=True):
    """Stage 2: tables, block contrasts, class slopes, figures and blocks_summary.json."""
    paths = paths or blocks_paths()
    entries = load_block_entries(paths)
    if not entries:
        raise FileNotFoundError(f'no entries under {paths.metrics_individual}')
    frame = block_frame(entries)
    group = block_group_table(frame)
    contrasts = block_contrasts(frame, n_permutations)
    slopes = class_slope_contrasts(frame, n_permutations)
    out = paths.metrics_group
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / 'per_subject_block.csv', index=False)
    group.to_csv(out / 'block_group.csv', index=False)
    contrasts.to_csv(out / 'block_contrasts.csv', index=False)
    slopes.to_csv(out / 'class_slopes.csv', index=False)

    block_map = json.loads(block_config_path(paths.root).read_text())
    first = entries[0]
    meta = json.loads(_cache_paths(first['subject'], VARIANT, paths).meta.read_text())
    payload = {
        'run': _run_provenance(base_params(meta, 500.0), sorted(frame['subject'].unique()),
                               paths, analysis=ANALYSIS, label=LABEL,
                               blocks_version=BLOCKS_VERSION, views=list(VIEWS),
                               methods={k: dict(m.spec(), rationale=m.rationale)
                                        for k, m in BLOCK_METHODS.items()},
                               within_cv=[WITHIN_SPLITS, WITHIN_REPEATS, WITHIN_SEED],
                               calibration_blocks=list(CALIBRATION_BLOCKS),
                               feedback_blocks=list(FEEDBACK_BLOCKS),
                               block_map_built=block_map.get('built')),
        'caveats': CAVEATS,
        'group': group.to_dict('records'),
        'block_contrasts': contrasts[contrasts['metric'] == 'balanced_accuracy'].to_dict('records'),
        'class_slopes': slopes.to_dict('records'),
    }
    (paths.out / 'blocks_summary.json').write_text(json.dumps(payload, indent=1, default=str))
    print(f'  wrote {out.relative_to(paths.root)}/*.csv and blocks_summary.json')
    if save_figs:
        with _batch_backend('Agg'):
            save_block_figures(frame, paths)
    return SimpleNamespace(frame=frame, group=group, contrasts=contrasts, slopes=slopes)


#%%
# ============================================================
# Figures
# ============================================================
# Class colours: the first four categorical slots of the reference palette, in the
# study's class order, identical in every figure; every line is also direct-labelled.

CLASS_COLORS = {'LH': '#2a78d6', 'RH': '#eb6834', 'MH': '#1baf7a', 'FR': '#eda100'}


def _spread(values, gap):
    """Label positions near `values` (same order) with at least `gap` between neighbours:
    push apart upward in sorted order, then re-centre on the original mean."""
    order = np.argsort(values)
    pos = np.asarray(values, dtype=float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    pos += np.mean(np.asarray(values)[order]) - pos.mean()
    out = np.empty_like(pos)
    out[order] = pos
    return out


def _block_axis(ax, blocks, ylabel, chance=None):
    """Shade the feedback blocks and label the block axis."""
    for b in blocks:
        if b in FEEDBACK_BLOCKS:
            ax.axvspan(b - 0.5, b + 0.5, color=_NEUTRAL, zorder=0)
    ax.set_xticks(blocks)
    ax.set_xticklabels([f'block {b}\n' + ('feedback' if b in FEEDBACK_BLOCKS else 'no feedback')
                        for b in blocks], fontsize=8, color=_INK_2)
    ax.set_xlim(min(blocks) - 0.5, max(blocks) + 0.5)
    if chance is not None:
        ax.axhline(chance, color=_MUTED, linestyle='--', linewidth=1, zorder=1)
        ax.text(max(blocks) + 0.45, chance + 0.01, f'chance {chance:.2f}', ha='right',
                va='bottom', fontsize=7, color=_MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=_INK_2)
    _tidy(ax)


def _spaghetti(ax, sub, value='balanced_accuracy'):
    """Each subject as a thin line over blocks 1-3 (a marker for block 4), plus the mean
    and its 95% t-interval per block."""
    for _, s in sub.groupby('subject'):
        s = s.sort_values('block')
        main = s[s['block'] <= 3]
        ax.plot(main['block'], main[value], color='#86b6ef', linewidth=0.8, alpha=0.6, zorder=2)
        extra = s[s['block'] == 4]
        if len(extra) and len(main):
            ax.plot([3, 4], [main[value].iloc[-1], extra[value].iloc[0]], color='#86b6ef',
                    linewidth=0.8, alpha=0.6, linestyle=':', zorder=2)
    for b, s in sub.groupby('block'):
        stats = describe(s[value])
        err = stats['mean'] - stats['ci95_low'] if stats['n'] > 1 else 0
        ax.errorbar(b + 0.08, stats['mean'], yerr=err, fmt='o', color=_INK, markersize=6,
                    capsize=4, linewidth=1.8, zorder=4)
        ax.text(b + 0.16, stats['mean'], f"{stats['mean']:.3f}\nn={stats['n']}", fontsize=7,
                color=_INK, va='center', ha='left', zorder=5)


def save_block_figures(frame, paths):
    """Per-block balanced accuracy (three views), class trajectories, binary grid."""
    out = paths.figures
    out.mkdir(parents=True, exist_ok=True)
    four = frame[frame['task'] == '4class']
    methods = [m for m in BLOCK_METHODS if m in set(four['method'])]

    # 1. four-class balanced accuracy per block: within | lobo | chron (both schemes)
    panels = [('within', 'within', 'Within-block (equalised trials)'),
              ('lobo', 'lobo', 'Leave-one-block-out'),
              ('chron', 'cumulative', 'Chronological: blocks < k -> k'),
              ('chron', 'replay', 'Online replay: blocks 1-2 -> k')]
    fig, axes = _figure(len(methods), len(panels), figsize=(4.2 * len(panels), 4.0 * len(methods)),
                        sharey=True, squeeze=False)
    for i, method in enumerate(methods):
        for j, (view, scheme, title) in enumerate(panels):
            ax = axes[i, j]
            sub = four[(four['view'] == view) & (four['scheme'] == scheme) &
                       (four['method'] == method)]
            blocks = sorted(sub['block'].unique()) or [1, 2, 3]
            if len(sub):
                _spaghetti(ax, sub)
            _block_axis(ax, blocks, 'balanced accuracy' if j == 0 else '', chance=0.25)
            ax.set_title(f'{title}\n{method}', fontsize=9, color=_INK)
            ax.set_ylim(0.15, 1.0)
    fig.suptitle('Four-class balanced accuracy by block  |  shaded: feedback blocks  |  '
                 'dotted: block 4 (S02, S09, S04, S10)', fontsize=10, color=_INK)
    fig.tight_layout()
    _savefig(fig, out / 'blocks_balanced_accuracy.png', paths)
    plt.close(fig)

    # 2. per-class recall trajectories (four-class), within-block and lobo
    fig, axes = _figure(len(methods), 2, figsize=(10, 4.0 * len(methods)), sharey=True,
                        squeeze=False)
    for i, method in enumerate(methods):
        for j, view in enumerate(('within', 'lobo')):
            ax = axes[i, j]
            sub = four[(four['view'] == view) & (four['method'] == method) & (four['block'] <= 3)]
            ends = {}
            for k, c in enumerate(('LH', 'RH', 'MH', 'FR')):
                rows = [(b, describe(s[f'recall_{c}'])) for b, s in sub.groupby('block')]
                mean = np.array([d['mean'] for _, d in rows])
                err = np.array([d['mean'] - d['ci95_low'] for _, d in rows])
                ax.errorbar(np.array([b for b, _ in rows]) + (k - 1.5) * 0.04, mean, yerr=err,
                            color=CLASS_COLORS[c], marker='o', markersize=6, linewidth=2,
                            capsize=3, label=c, zorder=3)
                ends[c] = mean[-1]
            for c, y in zip(ends, _spread(list(ends.values()), gap=0.022)):
                ax.text(3.18, y, c, color=_INK, fontsize=8, va='center', ha='left')
            _block_axis(ax, [1, 2, 3], 'recall (four-class)' if j == 0 else '', chance=0.25)
            ax.set_xlim(0.5, 3.45)
            ax.set_title(f"{'Within-block' if view == 'within' else 'Leave-one-block-out'}"
                         f"  |  {method}", fontsize=9, color=_INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.965), ncol=4,
               fontsize=8, frameon=False)
    fig.suptitle('Per-class recall by block, mean of subjects (95% t-interval)  |  blocks 1-3',
                 fontsize=10, color=_INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _savefig(fig, out / 'blocks_class_recall.png', paths)
    plt.close(fig)

    # 3. binary tasks: mean balanced accuracy per block, within-block, primary method
    for view in ('within', 'lobo'):
        sub = frame[(frame['view'] == view) & (frame['method'] == methods[0]) &
                    (frame['task'] != '4class') & (frame['block'] <= 3)]
        if sub.empty:
            continue
        grid = sub.groupby(['task', 'block'])['balanced_accuracy'].mean().unstack('block')
        grid = grid.reindex([t for t in TASK_ORDER if t in grid.index])
        fig, ax = _figure(figsize=(6.5, 0.55 * len(grid) + 1.6))
        norm = plt.Normalize(0.5, 1.0)
        im = _heatmap(ax, grid.to_numpy(), [t.replace('_vs_', ' vs ') for t in grid.index],
                      [f'block {b}' + (' (fb)' if b in FEEDBACK_BLOCKS else '') for b in grid.columns],
                      _SEQUENTIAL, norm, fmt='{:.3f}')
        fig.colorbar(im, ax=ax, fraction=0.04).ax.tick_params(labelsize=7, colors=_INK_2)
        ax.set_title(f"Binary balanced accuracy by block ({view}, {methods[0]}), mean of "
                     "subjects; fb = feedback", fontsize=8, color=_INK)
        fig.tight_layout()
        _savefig(fig, out / f'blocks_binary_{view}.png', paths)
        plt.close(fig)
    return out
