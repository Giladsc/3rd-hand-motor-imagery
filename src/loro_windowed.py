#%%
"""
Held-out-block windowed decoding: train on calibration blocks 1-2, test on block 3.

The live decoder was trained on blocks 1-2 of the sitting and ran on block 3, the first
feedback block. This replays that split through the EXISTING windowed pipeline - the same
cached epochs, task definitions, classifier pipelines, 2 s windows, scoring, chance levels
and summaries as ``windowed_batch`` - so the train/test separation is the one change.

    Stage 1  run_loro_batch(cache)      every subject x problem x pipeline: one fold each
             run_within_twins(cache)    the same cells under the unchanged 5x2 CV
    Stage 2  summarize_loro()           real-time tables (all trials, and the trials every
                                        pipeline scored), per-class precision/recall/F1,
                                        normalised confusion matrices, split counts, and
                                        LORO vs within-session on identical trials

Layout (one tree, separate from every other analysis):

    Analysis/LORO_3rd_block/
        loro_design.json, loro_overview.csv
        <problem>/<cache>/LORO/<task>/<pipeline>/      the standard windowed tree
        <problem>/<cache>/LORO/Splits/<subject>.csv     every cache epoch's role
        <problem>/<cache>/LORO/Metrics/Group/tasks/<task>/[matched_k20/]
        <problem>/<cache>/WithinCV/<task>/<pipeline>/   the within-session twin
        <problem>/<cache>/Comparison/

THE SPLIT. Blocks, not files: configs/blocks.json maps each recording file to its block
(several blocks were split across files after interruptions). Train = blocks 1-2, test =
block 3, every other block (block 4: S02, S04, S09, S10) in neither. Balancing (Rest drawn
down; the binary Idle pool drawn down) runs separately inside each side, by the same rules
as the within-session runs. The test epochs are read only by the classifier's predict.

NOTE: under IPython, importing this module (through ``src.preprocessing``) switches
matplotlib to the Qt backend for interactive figures; a plain interpreter is fine too.
"""

import copy
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from pyriemann.utils.mean import mean_riemann

from . import windowed_batch as WB
from . import windowed_stats as WS
from .analysis_common import (BALANCE_TRIGGER_CLASS, RANDOM_SEED, _balance_indices,
                              _batch_backend, _cache_paths, _merge_group_results,
                              _run_provenance, _savefig, _variant_dir, list_subjects,
                              subject_params)
from .analysis_common import project_paths as _common_paths
from .benchmark_core import (CALIBRATION_BLOCKS, block_holdout_split, block_labels,
                             confusion_counts, describe, group_cm, load_block_map,
                             metrics_from_cm, paired_summary, trial_covariances,
                             warmup_selection)
from .group_analysis import add_subject_to_group, load_group_results, save_group_results
from .training import run_windowed_classification_aug_cv

#%%
# ============================================================
# Configuration
# ============================================================

OUT_LABEL = 'LORO_3rd_block'
TRAIN_BLOCKS = CALIBRATION_BLOCKS        # (1, 2): what the live decoder trained on
TEST_BLOCK = 3                           # the first feedback block
WARMUP_K = 20                            # @K20: block 3's first 20 cued trials
MODE = 'u2u'                             # c/r/t recipes would read block-3 data
VARIANT = 'uncentered'
CUE_CLASSES = ('MiddleHand', 'FixatedRest', 'LeftHand', 'RightHand')
FIVE_CLASSES = CUE_CLASSES + ('Rest',)

# {name: (5-class cache label, the existing windowed run whose recorded params built it)}.
# Every problem reads the 5-class cache of its preprocessing, so a subject's problems
# share their epochs. All three are causal (forward-only IIR).
CACHES = {
    'online': ('MH_FR_LH_RH_Rest_online', 'MH_FR_Rest/ts+FGDA'),
    'causal_noICA': ('MH_FR_LH_RH_Rest_fcz_interp_causal', 'MH_Idle/ts+FGDA+drct'),
    'causal_ica80': ('MH_FR_LH_RH_Rest_fcz_interp_causal_ica80', 'MH_Idle/ts+FGDA+drct'),
}

# {problem: windowed_batch.WINDOWED_TASKS key}
PROBLEMS = {
    '4class_MH_LH_RH_FR': 'MH_FR_LH_RH',
    '5class_MH_LH_RH_FR_Rest': 'MH_FR_LH_RH_Rest',
    'MH_Idle_live': 'MH_FR_Rest',        # 3-class MH/FR/Rest, FR+Rest read as Idle
    'MH_Idle_binary': 'MH_Idle',         # FR+Rest merged, drawn down to the MH count
}

LORO_PIPELINES = ('ts+FGDA', 'ts+FGDA+drct', 'ts+FGDA+drct@K20')
# the train-only rows: scored on every test trial, and the ones with a within-session twin
TRAIN_ONLY_PIPELINES = ('ts+FGDA', 'ts+FGDA+drct')
WITHIN_PIPELINES = TRAIN_ONLY_PIPELINES
# (LORO pipeline, its within-session twin): @K20 has no within-session form
TWINS = (('ts+FGDA', 'ts+FGDA'), ('ts+FGDA+drct', 'ts+FGDA+drct'),
         ('ts+FGDA+drct@K20', 'ts+FGDA+drct'))
MATCHED_TAG = 'matched_k20'

LORO_CAVEATS = [
    f"HELD-OUT BLOCK (LORO). One fold per subject: the model trains on blocks "
    f"{list(TRAIN_BLOCKS)} (calibration, no feedback) and every block-{TEST_BLOCK} trial is "
    f"predicted once - the condition the live decoder ran in. Other blocks (block 4: S02, S04, "
    f"S09, S10) are in neither side. The unit is the BLOCK (configs/blocks.json), not the file: "
    f"a block split across files after an interruption is held out whole. The split per "
    f"cache epoch is in LORO/Splits/<subject>.csv.",
    "Every participant's blocks were recorded in ONE sitting, 20-40 min apart, cap never "
    "removed: this measures block-to-block drift, not day-to-day transfer.",
    f"Block {TEST_BLOCK} is the first FEEDBACK block (an arrow turned green on a correct "
    "online prediction): its decoding may include responses to the feedback, and the change "
    "of block is confounded with time and practice. The block analysis found block 3 shifted "
    "toward FixatedRest under transfer, with within-block separability intact.",
    "BALANCING PER SIDE. Rest (and, for the binary Idle task, the FixatedRest+Rest pool) is "
    "drawn down independently inside the training blocks and inside the test block, by the "
    "same rules as the within-session runs. On the test side the labels only choose which "
    "trials are scored.",
    "+drct UNDER LORO. Each training file is whitened by the Riemannian mean of its own "
    "training crops; the test block has no training rows, so it takes the pooled mean of all "
    "training crops - no test sample enters any reference.",
    f"ts+FGDA+drct@K{WARMUP_K} USES UNLABELLED HELD-OUT DATA. The test block's reference is "
    f"the Riemannian mean (OAS covariances, classifier crop) of its first {WARMUP_K} cued "
    f"trials in time - all four cued classes, labels unused, taken from the cache before "
    f"the task restriction, so every problem gets the same reference - as a live system "
    f"warming up would have. Those trials, and every epoch before the {WARMUP_K}th cue, are "
    f"never scored. Its comparisons with the other rows are in the {MATCHED_TAG}/ tables, "
    f"which score every pipeline on the same post-warm-up trials.",
    f"Per-subject numbers are noisy: one fold, about 55 test trials (~35 for @K{WARMUP_K}) "
    "each predicted once. Read the group rows.",
    "LORO vs within-session: the twin is the unchanged windowed run (RepeatedStratifiedKFold "
    "5x2) on the identical cache, task and pipeline, same code version. 'same trials' "
    "restricts both to the block-3 trials both scored (by trial_id; the twin pools its two "
    "repeats). The twin draws Rest over the whole subject, so for tasks with Rest the shared "
    "set is smaller than LORO's.",
]

# What, in each cache's preprocessing, was estimated from data - and whether the test block
# was part of it.
PREPROCESSING_CAVEATS = {
    'online': "PREPROCESSING (online-matched cache): the 29 FC/C/CP/P channels, the "
              "hand-written bad-channel list the live sessions used (not detected from "
              "these recordings), no ICA, causal IIR filters, average reference. Nothing "
              "in it is estimated from the test block.",
    'causal_noICA': "PREPROCESSING (causal, no ICA, FCz restored): causal IIR filters and "
                    "average reference, but the bad channels were DETECTED on all of a "
                    "subject's recordings, test block included, and interpolated in every "
                    "block - a label-free use of held-out data in choosing channels.",
    'causal_ica80': "PREPROCESSING (causal, ICA at ICLabel p >= 0.80, FCz restored): as "
                    "causal_noICA, and the ICA was FITTED ON ALL of a subject's recordings, "
                    "test block included - a label-free leak of held-out data into the "
                    "cleaning of the training data, and the same unmixing is applied to the "
                    "test block.",
}


def loro_protocol(cache):
    """The ``protocol`` the windowed summaries ship instead of the random-fold caveats."""
    return {'name': f'{OUT_LABEL}/{cache}',
            'cv': {'scheme': 'held-out block', 'train_blocks': list(TRAIN_BLOCKS),
                   'test_block': TEST_BLOCK, 'other_blocks': 'excluded', 'n_folds': 1,
                   'warmup_k': WARMUP_K, 'block_map': 'configs/blocks.json'},
            'caveats': LORO_CAVEATS + [PREPROCESSING_CAVEATS[cache]]}


#%%
# ============================================================
# Paths and inputs
# ============================================================

def _root(root=None):
    return Path(root) if root is not None else Path(__file__).resolve().parents[1]


def _analysis(problem, cache, kind):
    return f'{problem}/{cache}/{kind}'


def tree_paths(problem, cache, pipeline, kind='LORO', root=None):
    """
    ``Analysis/LORO_3rd_block/<problem>/<cache>/<kind>/<task>/<pipeline>/`` for outputs,
    with ``.cache`` pointing at the SOURCE cache - never a cache of this tree's own.
    """
    out = WB.pipeline_paths(OUT_LABEL, pipeline, root, PROBLEMS[problem],
                            analysis=_analysis(problem, cache, kind))
    src = _common_paths(root, CACHES[cache][0])
    out.cache, out.label, out.analysis_root = src.cache, src.label, src.analysis_root
    return out


def _problem_dir(problem, cache, root=None):
    return _root(root) / 'Analysis' / OUT_LABEL / problem / cache


def _drop_stray_cache(root=None):
    """The path helpers create Analysis/<label>/Cache for every label; this tree has none."""
    stray = _root(root) / 'Analysis' / OUT_LABEL / 'Cache'
    if stray.is_dir() and not any(stray.iterdir()):
        stray.rmdir()


def cache_params(cache, root=None):
    """
    ``(params, source paths)``: the params the cache was built and last decoded with, from
    that run's windowed_summary.json - verified against the cache by assert_cache_current
    before anything reads it.
    """
    label, run = CACHES[cache]
    src = _common_paths(root, label)
    summary = src.analysis_root / WB.ANALYSIS / run / WB.SUMMARY_JSON_NAME
    params = copy.deepcopy(json.loads(summary.read_text())['run']['params'])
    for key in ('pipeline_name', 'align_by_recording', 'align_warmup', 'n_components',
                'events_trigger_dict', 'sfreq'):
        params.pop(key, None)
    if set(params['desired_events']) != set(FIVE_CLASSES):
        raise ValueError(f"{label}: expected a 5-class cache, params list "
                         f"{params['desired_events']}")
    return params, src


def _block_map(root=None):
    return load_block_map(_root(root) / 'configs' / 'blocks.json')


def _read_cache(subject, src):
    """READ-ONLY. Never load_or_build_epochs, which rebuilds a stale cache in place."""
    cache = _cache_paths(subject, VARIANT, src)
    if not (cache.epochs.exists() and cache.meta.exists()):
        raise FileNotFoundError(f'no cached epochs: {cache.epochs}')
    epochs = mne.read_epochs(cache.epochs, preload=True, verbose='error')
    return epochs, json.loads(cache.meta.read_text())


def _cache_mtimes(subjects, src):
    return {s: _cache_paths(s, VARIANT, src).epochs.stat().st_mtime_ns for s in subjects}


def _assert_untouched(before, src):
    after = _cache_mtimes(list(before), src)
    changed = [s for s in before if after[s] != before[s]]
    if changed:
        raise RuntimeError(f"cache files were modified during the run: {changed}")
    print(f"  cache untouched: {len(before)} file(s) in {src.cache}")


def _chronological_rank(epochs, recording, subject_map):
    """
    Each epoch's position in time. Files are concatenated in NAME order, which is not time
    order for continuation files ('S13_MI3-2' sorts before 'S13_MI3'), so the block map's
    start-time order of files comes first, then the event sample within the file.
    """
    files = [f for b in sorted(subject_map['blocks']) for f in subject_map['blocks'][b]]
    position = {f: i for i, f in enumerate(files)}
    order = np.lexsort((epochs.events[:, 0], np.array([position[r] for r in recording])))
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))
    return rank


def n_scored_classes(task):
    """The classes a task is SCORED on (after any collapse): chance is 1 / this."""
    spec = WB.WINDOWED_TASKS[task]
    collapse = spec.get('collapse') or {}
    sources = {s for group in collapse.values() for s in group}
    return len([c for c in spec['classes'] if c not in sources]) + len(collapse)


def _balance_side(epochs, rows, spec, seed):
    """
    The rows of one side (train or test) that survive balancing, by the within-session
    rules in their order: the task's own 'balance' (the binary Idle pool), then the
    BALANCE_TRIGGER_CLASS rule (Rest down to the smallest other class). Seeded per side.
    """
    rows = np.asarray(rows)
    keep = WB._task_balance_indices(epochs[rows], spec, seed)
    rows = rows if keep is None else rows[keep]
    np.random.seed(seed)
    keep, _ = _balance_indices(epochs[rows], BALANCE_TRIGGER_CLASS)
    return rows if keep is None else rows[keep]


#%%
# ============================================================
# Stage 1: one subject
# ============================================================

def _split_table(epochs, ep, train, test, excluded, keep_train, keep_test, scored_after,
                 reference_rows):
    """One row per CACHE epoch: where it went in this problem's split, and why."""
    name_of = {v: k for k, v in epochs.event_id.items()}
    task_name = {v: k for k, v in ep.event_id.items()}
    md = epochs.metadata
    table = pd.DataFrame({
        'cache_index': np.arange(len(epochs)),
        'recording': md['recording'].to_numpy(),
        'block': md['block'].to_numpy(),
        'chron_rank': md['chron'].to_numpy(),
        'event_sample': epochs.events[:, 0],
        'cache_class': [name_of[c] for c in epochs.events[:, 2]],
        'task_class': '',
        'role': 'not_in_task',
        'k20_scored': False,
        'k20_reference': np.isin(np.arange(len(epochs)), reference_rows),
    })
    in_task = ep.metadata['cache_index'].to_numpy(dtype=int)
    table.loc[in_task, 'task_class'] = [task_name[c] for c in ep.events[:, 2]]
    roles = {}
    for rows, role in ((excluded, 'excluded_block'), (train, 'dropped_balance_train'),
                       (test, 'dropped_balance_test'), (keep_train, 'train'),
                       (keep_test, 'test')):
        roles.update({int(in_task[r]): role for r in rows})
    table.loc[list(roles), 'role'] = list(roles.values())
    test_rows = in_task[keep_test]
    table.loc[test_rows, 'k20_scored'] = table.loc[test_rows, 'chron_rank'] > scored_after
    return table


def run_subject_loro(subject, cache, problems=None, pipelines=LORO_PIPELINES, root=None,
                     save_figs=True, seed=RANDOM_SEED, block_map=None):
    """
    Every problem x pipeline for one subject and one cache: train on blocks 1-2, predict
    every window of every block-3 trial. Writes, per pipeline, the standard windowed
    outputs (npz with trial_id, drct log, figures) and, per problem, the split table.
    Returns ``{(problem, pipeline): result}`` for the group files.
    """
    problems = list(problems or PROBLEMS)
    params0, src = cache_params(cache, root)
    block_map = block_map or _block_map(root)
    if subject not in block_map:
        raise ValueError(f'{subject} has no entry in configs/blocks.json')
    started = time.perf_counter()
    base = subject_params(subject, VARIANT, params0, src)
    epochs, cache_meta = _read_cache(subject, src)

    md = epochs.metadata.copy()
    recording = md['recording'].to_numpy()
    lo, hi = WB._window_bounds(epochs, float(base['windowed_prediction_params']['win_len']))
    md['valid_end_lo'], md['valid_end_hi'] = lo, hi
    md['cache_index'] = np.arange(len(epochs))
    md['block'] = block_labels(recording, block_map[subject])
    md['chron'] = _chronological_rank(epochs, recording, block_map[subject])
    epochs.metadata = md

    # @K20's reference: block 3's first WARMUP_K cued trials in time, every cued class,
    # labels unused - computed once, before any task restriction, so all problems share it
    test_rows = np.flatnonzero(md['block'].to_numpy() == TEST_BLOCK)
    cue_codes = [epochs.event_id[c] for c in CUE_CLASSES if c in epochs.event_id]
    warm_local, cutoff = warmup_selection(md['chron'].to_numpy()[test_rows],
                                          np.isin(epochs.events[test_rows, 2], cue_codes),
                                          WARMUP_K)
    warm_rows = test_rows[warm_local]
    warm = epochs[warm_rows].crop(tmin=base['classifier_window_s'],
                                  tmax=base['classifier_window_e']).get_data()
    reference = mean_riemann(trial_covariances(warm, 'oas'))
    held_out_refs = {f: (reference, f'warm-up: first {WARMUP_K} cued trials of block '
                                    f'{TEST_BLOCK}, cache rows {warm_rows.tolist()}')
                     for f in sorted(set(recording[test_rows]))}
    del warm

    results = {}
    for problem in problems:
        task = PROBLEMS[problem]
        spec = WB.WINDOWED_TASKS[task]
        ep = WB._task_epochs(epochs, spec)
        train, test, excluded = block_holdout_split(ep.metadata['block'].to_numpy(),
                                                    TRAIN_BLOCKS, TEST_BLOCK)
        keep_train = _balance_side(ep, train, spec, seed)
        keep_test = _balance_side(ep, test, spec, seed + 1)
        split = _split_table(epochs, ep, train, test, excluded, keep_train, keep_test,
                             cutoff, warm_rows)
        split_dir = _problem_dir(problem, cache, root) / 'LORO' / 'Splits'
        split_dir.mkdir(parents=True, exist_ok=True)
        split.to_csv(split_dir / f'{subject}.csv', index=False)

        sel = np.sort(np.concatenate([keep_train, keep_test]))
        data = ep[sel]
        train_idx = np.flatnonzero(np.isin(sel, keep_train))
        test_idx = np.flatnonzero(np.isin(sel, keep_test))
        del ep

        params = copy.deepcopy(base)
        params['events_trigger_dict'] = {k: v for k, v in data.event_id.items()
                                         if k in spec['classes']}
        params['desired_events'] = list(params['events_trigger_dict'])
        events = data.events
        codes = set(params['events_trigger_dict'].values())
        for side, idx in (('training', train_idx), ('test', test_idx)):
            if set(events[idx, 2]) != codes:
                raise ValueError(f'[{subject}/{problem}] the {side} side lacks classes '
                                 f'{sorted(codes - set(events[idx, 2]))}')
        cropped = data.copy().crop(tmin=params['classifier_window_s'],
                                   tmax=params['classifier_window_e'])
        dmd = data.metadata
        rec = dmd['recording'].to_numpy()
        trial_id = dmd['cache_index'].to_numpy(dtype=int)
        chron = dmd['chron'].to_numpy(dtype=int)
        bounds = (dmd['valid_end_lo'].to_numpy(dtype=float),
                  dmd['valid_end_hi'].to_numpy(dtype=float))
        after_warmup = chron[test_idx] > cutoff
        assert not np.isin(trial_id[train_idx], trial_id[test_idx]).any()
        assert set(dmd['block'].to_numpy()[train_idx]) <= set(TRAIN_BLOCKS)
        assert set(dmd['block'].to_numpy()[test_idx]) == {TEST_BLOCK}

        label_of = {v: k for k, v in params['events_trigger_dict'].items()}

        def counts(idx):
            codes, n = np.unique(events[idx, 2], return_counts=True)
            return {label_of[c]: int(k) for c, k in zip(codes, n)}

        for pipeline in pipelines:
            pp = WB.pipeline_params(params, pipeline, task)
            warmup = pp.get('align_warmup')
            if warmup not in (None, WARMUP_K):
                raise ValueError(f'{pipeline}: align_warmup {warmup} != WARMUP_K {WARMUP_K}')
            t_idx = test_idx[after_warmup] if warmup else test_idx
            if warmup:
                assert not np.isin(trial_id[t_idx], warm_rows).any()
                assert (chron[t_idx] > cutoff).all()
            collected, align_log = [], []
            t0 = time.perf_counter()
            scores, cms, w_times = run_windowed_classification_aug_cv(
                data, cropped, [(train_idx, t_idx)], pp, recording=rec,
                align_log=align_log, collect=collected,
                held_out_refs=held_out_refs if warmup else None)
            paths = tree_paths(problem, cache, pipeline, 'LORO', root)
            fold = collected[0]
            WB._save_predictions(
                subject, MODE, [{'test_idx': np.arange(len(t_idx)), 'y_pred': fold['y_pred']}],
                scores, w_times, events[t_idx], pp, rec[t_idx], align_log, paths,
                (bounds[0][t_idx], bounds[1][t_idx]), trial_id[t_idx], n_splits=1,
                extra={'chron_rank': chron[t_idx],
                       'k20_scored': (np.ones(len(t_idx), dtype=bool) if warmup
                                      else after_warmup)})
            runtime = round(time.perf_counter() - t0, 1)
            if save_figs:
                with _batch_backend():
                    WB.save_subject_figures(subject, MODE, scores, cms, w_times, pp, paths)
            meta = {
                'subject': subject, 'cache': cache, 'cache_label': CACHES[cache][0],
                'problem': problem, 'task': task, 'pipeline': pipeline,
                'n_files': len(cache_meta['files']),
                'n_epochs': int(len(t_idx)), 'n_epochs_before': int(len(split[split.task_class != ''])),
                'n_train': int(len(train_idx)), 'n_channels': len(data.ch_names),
                'dropped_bads': sorted(set(pp['Electorde_Group']) - set(data.ch_names)),
                'classes': list(pp['desired_events']), 'n_classes': len(pp['desired_events']),
                'counts_before': {str(k): int(v) for k, v in split.loc[
                    split.task_class != '', 'task_class'].value_counts().items()},
                'counts_train': counts(train_idx), 'counts_after': counts(t_idx),
                'balanced': bool(len(keep_train) < len(train) or len(keep_test) < len(test)),
                'train_crops': {label_of[c]: n for c, n in fold['n_train_crops'].items()},
                'train_files': sorted(set(rec[train_idx])), 'test_files': sorted(set(rec[t_idx])),
                'warmup_rows': warm_rows.tolist() if warmup else None,
                'align_log': align_log, f'runtime_s_{MODE}': runtime,
            }
            out = paths.out / 'Metrics' / 'Splits'
            out.mkdir(parents=True, exist_ok=True)
            (out / f'{subject}_meta.json').write_text(json.dumps(meta, indent=1, default=str))
            results[(problem, pipeline)] = {'scores_windows': scores, 'folds_cm': cms,
                                            'w_times': w_times, 'params': pp, 'meta': meta}
            print(f"  [{subject}/{problem}/{pipeline}] train {meta['counts_train']} -> "
                  f"test {meta['counts_after']} ({runtime}s)")
        del data, cropped
    print(f"  [{subject}] {cache}: {len(results)} cell(s) in "
          f"{round(time.perf_counter() - started, 1)}s")
    return results


#%%
# ============================================================
# Stage 1: batches
# ============================================================

def _load_subject_meta(paths):
    """{subject: meta} from the Splits/<subject>_meta.json files of one pipeline tree."""
    folder = paths.out / 'Metrics' / 'Splits'
    return {p.name[:-len('_meta.json')]: json.loads(p.read_text())
            for p in sorted(folder.glob('*_meta.json'))}


def write_design(root=None):
    """Analysis/LORO_3rd_block/loro_design.json: the whole design, as run."""
    caches = {}
    for cache, (label, run) in CACHES.items():
        params, src = cache_params(cache, root)
        caches[cache] = {'label': label, 'params_from': f'{label}/{WB.ANALYSIS}/{run}',
                         'params': {k: (sorted(v) if isinstance(v, set) else v)
                                    for k, v in params.items()},
                         'caveat': PREPROCESSING_CAVEATS[cache]}
    block_map = _block_map(root)
    blocks = {s: {str(b): files for b, files in spec['blocks'].items()}
              for s, spec in block_map.items()}
    src = _common_paths(root, CACHES['online'][0])
    payload = {
        'built': datetime.now().isoformat(timespec='seconds'),
        'provenance': {k: v for k, v in _run_provenance(None, sorted(blocks), src).items()
                       if k in ('timestamp', 'git_commit', 'versions', 'seed')},
        'split': {'train_blocks': list(TRAIN_BLOCKS), 'test_block': TEST_BLOCK,
                  'other_blocks': 'excluded from both sides', 'unit': 'block (configs/blocks.json)'},
        'mode': MODE, 'variant': VARIANT, 'warmup_k': WARMUP_K,
        'problems': PROBLEMS,
        'tasks': {t: {k: (list(v) if isinstance(v, tuple) else v) for k, v in
                      WB.WINDOWED_TASKS[t].items()} for t in PROBLEMS.values()},
        'pipelines': {p: WB.PIPELINES[p] for p in LORO_PIPELINES},
        'within_twins': list(WITHIN_PIPELINES),
        'balancing': 'per side (train, test), seeds RANDOM_SEED and RANDOM_SEED + 1: the '
                     "task's 'balance' rule, then Rest down to the smallest other class",
        'windows': {'eval_window': list(WB.EVAL_WINDOW), 'pre_cue_window': list(WB.PRE_CUE_WINDOW)},
        'caches': caches,
        'blocks': blocks,
        'caveats': LORO_CAVEATS + list(PREPROCESSING_CAVEATS.values()),
    }
    out = _root(root) / 'Analysis' / OUT_LABEL
    out.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):      # parallel per-cache processes all write this one file
        try:
            (out / 'loro_design.json').write_text(json.dumps(payload, indent=1, default=str))
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2.0)
    print(f"  saved {(out / 'loro_design.json').relative_to(_root(root))}")
    return payload


def run_loro_batch(cache, subjects=None, problems=None, pipelines=LORO_PIPELINES, root=None,
                   save_figs=True, seed=RANDOM_SEED):
    """
    Stage 1 for one cache: every subject x problem x pipeline, then each tree's group file
    and windowed summary. A failing subject is reported and skipped. Reads the cache only
    (preflight first; the files' mtimes are checked after).
    """
    params0, src = cache_params(cache, root)
    subjects = list_subjects(src) if subjects is None else list(subjects)
    problems = list(problems or PROBLEMS)
    WB.assert_cache_current(subjects, params0, src)
    before = _cache_mtimes(subjects, src)
    block_map = _block_map(root)
    entries = {(p, q): [] for p in problems for q in pipelines}
    failures = {}
    with _batch_backend('Agg'):
        for i, subject in enumerate(subjects, 1):
            print(f"\n{'=' * 70}\n[{i}/{len(subjects)}] {subject}  ({cache})\n{'=' * 70}")
            try:
                results = run_subject_loro(subject, cache, problems, pipelines, root,
                                           save_figs, seed, block_map)
                for (problem, pipeline), r in results.items():
                    paths = tree_paths(problem, cache, pipeline, 'LORO', root)
                    add_subject_to_group(entries[(problem, pipeline)], subject,
                                         r['scores_windows'], r['folds_cm'], r['w_times'],
                                         params_dict=r['params'],
                                         save_dir=_variant_dir(paths.metrics_individual, MODE))
            except Exception as err:
                failures[subject] = f'{type(err).__name__}: {err}'
                print(f"  !! FAILED [{subject}]: {failures[subject]}")
                traceback.print_exc()
            finally:
                plt.close('all')
    _assert_untouched(before, src)

    name = WB.GROUP_RESULTS_NAME.format(mode=MODE)
    for (problem, pipeline), group in entries.items():
        if not group:
            continue
        paths = tree_paths(problem, cache, pipeline, 'LORO', root)
        merged = _merge_group_results(group, paths.metrics_group / name, load_group_results)
        save_group_results(merged, paths.metrics_group, filename=name)
        WB.summarize_windowed(
            {MODE: merged}, _load_subject_meta(paths),
            {f'{s}/{MODE}': e for s, e in failures.items()},
            WB.pipeline_params(params0, pipeline, PROBLEMS[problem]), paths, save_figs,
            protocol=loro_protocol(cache))
    write_design(root)
    _drop_stray_cache(root)
    if failures:
        print(f"\n{len(failures)} failure(s): {failures}")
    return failures


def run_within_twins(cache, subjects=None, problems=None, pipelines=WITHIN_PIPELINES,
                     root=None, seed=RANDOM_SEED):
    """
    The within-session reference for every LORO cell: windowed_batch.run_windowed_batch,
    unchanged (RepeatedStratifiedKFold 5x2, u2u), written inside this tree. Resumable.
    """
    params0, src = cache_params(cache, root)
    subjects = list_subjects(src) if subjects is None else list(subjects)
    WB.assert_cache_current(subjects, params0, src)
    before = _cache_mtimes(subjects, src)
    for problem in (problems or PROBLEMS):
        task = PROBLEMS[problem]
        for pipeline in pipelines:
            print(f"\n{'#' * 70}\nwithin-session twin: {problem} / {cache} / {pipeline}\n"
                  f"{'#' * 70}")
            WB.run_windowed_batch(subjects, modes=[MODE], save_figs=False,
                                  params_dict=WB.pipeline_params(params0, pipeline, task),
                                  paths=tree_paths(problem, cache, pipeline, 'WithinCV', root),
                                  seed=seed, task=task)
    _assert_untouched(before, src)
    _drop_stray_cache(root)


#%%
# ============================================================
# Stage 2
# ============================================================

def _scores(rec):
    """Per-window balanced accuracy, eval-window mean, and trial-vote balanced accuracy."""
    classes = [str(c) for c in rec['classes']]
    design = WB._design(classes)
    y, pred, w = rec['y_true'].astype(str), rec['pred'].astype(str), rec['w_times']
    valid = rec.get('valid')
    wm = WS.window_metrics(y, pred, classes, valid=valid)
    in_eval = (w >= WB.EVAL_WINDOW[0] - 1e-9) & (w <= WB.EVAL_WINDOW[1] + 1e-9)
    vm = WS.vote_metrics(y, pred, w, classes, period=design.vote_period, valid=valid)
    return wm['bal_acc'], float(wm['bal_acc'][in_eval].mean()), vm['bal_acc']


def _cms(rec, source=False):
    """``(classes, eval counts, vote counts)``: eval windows pooled over repeats, votes."""
    sfx = '_source' if source else ''
    classes = [str(c) for c in rec['classes' + sfx]]
    design = WB._design([str(c) for c in rec['classes']])
    y, pred, w = rec['y_true' + sfx].astype(str), rec['pred' + sfx].astype(str), rec['w_times']
    in_eval = (w >= WB.EVAL_WINDOW[0] - 1e-9) & (w <= WB.EVAL_WINDOW[1] + 1e-9)
    ok = rec.get('valid', np.ones(pred.shape[1:], dtype=bool))
    cm_eval = sum(confusion_counts(y[ok[j]], pred[r, j][ok[j]], classes)
                  for r in range(pred.shape[0]) for j in np.flatnonzero(in_eval))
    votes = WS.vote_metrics(y, pred, w, classes, period=design.vote_period,
                            valid=rec.get('valid'))['votes']
    voted = votes[0] != ''
    cm_vote = sum(confusion_counts(y[voted], votes[r][voted], classes)
                  for r in range(len(votes)))
    return classes, cm_eval, cm_vote


def _flip(values):
    from .tfr_stats import exact_sign_flip_test
    values = np.asarray(values, dtype=float)
    return float(exact_sign_flip_test(values[:, None]).p_raw[0])


def compare_problem(problem, cache, root=None, save_figs=True):
    """
    ``Comparison/`` for one problem x cache: per-class metrics, normalised confusion
    matrices, split counts, and LORO vs the within-session twin - on each side's own trials
    and on the identical block-3 trials (by trial_id). Returns the overview rows.
    """
    from .tfr_stats import exact_sign_flip_test, holm_adjusted
    task = PROBLEMS[problem]
    loro_an, within_an = _analysis(problem, cache, 'LORO'), _analysis(problem, cache, 'WithinCV')
    L = {p: WB.load_predictions(OUT_LABEL, p, MODE, root, task, loro_an) for p in LORO_PIPELINES}
    W = {p: WB.load_predictions(OUT_LABEL, p, MODE, root, task, within_an)
         for p in WITHIN_PIPELINES}
    out = _problem_dir(problem, cache, root) / 'Comparison'
    out.mkdir(parents=True, exist_ok=True)
    rel = lambda p: p.relative_to(_root(root))

    # --- per-class precision / recall / F1 and the confusion matrices -----------------
    class_rows, cm_rows, panels = [], [], {}
    views = [('LORO block 3', L, False), ('within-session CV', W, False)]
    if any('classes_source' in r for recs in L.values() for r in recs.values()):
        views += [('LORO block 3 (trained classes)', L, True),
                  ('within-session CV (trained classes)', W, True)]
    for view, preds, source in views:
        for pipeline, recs in preds.items():
            per_kind = {'eval': [], 'vote': []}
            classes = None
            for subject, rec in recs.items():
                classes, cm_eval, cm_vote = _cms(rec, source)
                for kind, cm in (('eval', cm_eval), ('vote', cm_vote)):
                    if (np.asarray(cm).sum(axis=1) == 0).any():
                        print(f"  !! [{subject}/{pipeline}/{view}/{kind}] a class has no "
                              f"scored trials; left out")
                        continue
                    per_kind[kind].append(cm)
                    m = metrics_from_cm(cm, classes)
                    for c in classes:
                        class_rows.append({
                            'view': view, 'pipeline': pipeline, 'kind': kind,
                            'subject': subject, 'class': c, 'precision': m['precision'][c],
                            'recall': m['recall'][c], 'f1': m['f1'][c],
                            'support': m['support'][c], 'balanced_accuracy':
                            m['balanced_accuracy'], 'f1_macro': m['f1_macro'],
                            'never_predicted': c in m['never_predicted']})
            for kind, cms in per_kind.items():
                if not cms:
                    continue
                mean, sd = group_cm(cms)
                panels[(view, pipeline, kind)] = (classes, mean, sd, len(cms))
                for i, t in enumerate(classes):
                    for j, p in enumerate(classes):
                        cm_rows.append({'view': view, 'pipeline': pipeline, 'kind': kind,
                                        'true': t, 'predicted': p, 'mean': mean[i, j],
                                        'sd': sd[i, j], 'n_subjects': len(cms)})
    per_class = pd.DataFrame(class_rows)
    per_class.to_csv(out / 'per_class_metrics_per_subject.csv', index=False)
    group_class = (per_class.groupby(['view', 'pipeline', 'kind', 'class'], sort=False)
                   [['precision', 'recall', 'f1', 'support']].agg(['mean', 'std', 'count']))
    group_class.columns = ['_'.join(c) for c in group_class.columns]
    group_class.reset_index().to_csv(out / 'per_class_metrics.csv', index=False)
    pd.DataFrame(cm_rows).to_csv(out / 'confusion_normalized.csv', index=False)
    for p in ('per_class_metrics_per_subject.csv', 'per_class_metrics.csv',
              'confusion_normalized.csv'):
        print(f"  saved {rel(out / p)}")
    if save_figs and panels:
        with _batch_backend():
            WB._save_confusion_grid(panels, [v for v, _, _ in views], list(LORO_PIPELINES),
                                    f'{OUT_LABEL}/{problem}/{cache}',
                                    _common_paths(root, CACHES[cache][0]),
                                    out / 'confusion_normalized.png')

    # --- split counts -----------------------------------------------------------------
    split_rows = []
    split_dir = _problem_dir(problem, cache, root) / 'LORO' / 'Splits'
    for path in sorted(split_dir.glob('*.csv')):
        s = pd.read_csv(path, keep_default_na=False)
        subject = path.stem
        crops = {}
        meta_path = tree_paths(problem, cache, 'ts+FGDA', 'LORO', root).out / 'Metrics' / \
            'Splits' / f'{subject}_meta.json'
        if meta_path.exists():
            crops = json.loads(meta_path.read_text()).get('train_crops', {})
        rec = L['ts+FGDA'].get(subject)
        for c in sorted(set(s.loc[s.task_class != '', 'task_class'])):
            rows = s[s.task_class == c]
            scored = rows.k20_scored.astype(str) == 'True'
            row = {'subject': subject, 'class': c,
                   'n_train': int((rows.role == 'train').sum()),
                   'n_test': int((rows.role == 'test').sum()),
                   'n_test_k20': int(((rows.role == 'test') & scored).sum()),
                   'n_dropped_balance_train': int((rows.role == 'dropped_balance_train').sum()),
                   'n_dropped_balance_test': int((rows.role == 'dropped_balance_test').sum()),
                   'n_excluded_block': int((rows.role == 'excluded_block').sum()),
                   'n_train_crops': crops.get(c)}
            if rec is not None and 'classes_source' not in rec:
                w = rec['w_times']
                in_eval = (w >= WB.EVAL_WINDOW[0] - 1e-9) & (w <= WB.EVAL_WINDOW[1] + 1e-9)
                ok = rec.get('valid', np.ones(rec['pred'].shape[1:], dtype=bool))
                row['n_test_windows_eval'] = int(ok[in_eval][:, rec['y_true'] == c].sum())
            split_rows.append(row)
    pd.DataFrame(split_rows).to_csv(out / 'split_counts.csv', index=False)
    print(f"  saved {rel(out / 'split_counts.csv')}")

    # --- LORO vs within-session ---------------------------------------------------------
    rows, time_rows, curves = [], [], {}
    for loro_p, within_p in TWINS:
        subjects = sorted(set(L[loro_p]) & set(W[within_p]))
        A, B, w_times = [], [], None
        for subject in subjects:
            lr, wr = L[loro_p][subject], W[within_p][subject]
            common = np.intersect1d(lr['trial_id'], wr['trial_id'])
            l_same = WB._subset_trials(lr, np.isin(lr['trial_id'], common))
            w_same = WB._subset_trials(wr, np.isin(wr['trial_id'], common))
            _, l_eval, l_vote = _scores(lr)
            _, w_eval, w_vote = _scores(wr)
            l_curve, ls_eval, ls_vote = _scores(l_same)
            w_curve, ws_eval, ws_vote = _scores(w_same)
            A.append(l_curve)
            B.append(w_curve)
            w_times = lr['w_times']
            rows.append({'subject': subject, 'loro_pipeline': loro_p, 'within_pipeline': within_p,
                         'n_loro': len(lr['y_true']), 'n_within': len(wr['y_true']),
                         'n_same': len(common),
                         'loro_eval_bal_acc': l_eval, 'loro_vote_bal_acc': l_vote,
                         'within_eval_bal_acc': w_eval, 'within_vote_bal_acc': w_vote,
                         'loro_eval_same': ls_eval, 'within_eval_same': ws_eval,
                         'loro_vote_same': ls_vote, 'within_vote_same': ws_vote})
        if not subjects:
            continue
        D = np.array(A) - np.array(B)
        res = exact_sign_flip_test(D)
        curves[loro_p] = (w_times, np.array(A), np.array(B), res.p_tmax, within_p)
        for j, t in enumerate(w_times):
            time_rows.append({'loro_pipeline': loro_p, 'within_pipeline': within_p,
                              'window_end': float(t), 'n': len(subjects),
                              'loro_mean': float(np.nanmean(np.array(A)[:, j])),
                              'within_same_mean': float(np.nanmean(np.array(B)[:, j])),
                              **{f'delta_{k}': v for k, v in describe(D[:, j]).items()},
                              'p_raw': float(res.p_raw[j]), 'p_tmax': float(res.p_tmax[j])})
    per_subject = pd.DataFrame(rows)
    per_subject.to_csv(out / 'loro_vs_within_per_subject.csv', index=False)
    pd.DataFrame(time_rows).to_csv(out / 'loro_vs_within_time.csv', index=False)

    group = []
    for metric, a, b in (('eval_same', 'loro_eval_same', 'within_eval_same'),
                         ('vote_same', 'loro_vote_same', 'within_vote_same'),
                         ('eval_own_trials', 'loro_eval_bal_acc', 'within_eval_bal_acc'),
                         ('vote_own_trials', 'loro_vote_bal_acc', 'within_vote_bal_acc')):
        block = []
        for loro_p, within_p in TWINS:
            s = per_subject[per_subject.loro_pipeline == loro_p].set_index('subject')
            if s.empty:
                continue
            delta = s[a] - s[b]
            block.append({'metric': metric, 'loro_pipeline': loro_p,
                          'within_pipeline': within_p, 'loro_mean': float(s[a].mean()),
                          'within_mean': float(s[b].mean()), **paired_summary(delta),
                          'p_signflip': _flip(delta)})
        for row, p in zip(block, holm_adjusted([r['p_signflip'] for r in block])):
            row['p_holm'] = p
        group += block
    pd.DataFrame(group).to_csv(out / 'loro_vs_within.csv', index=False)
    for p in ('loro_vs_within_per_subject.csv', 'loro_vs_within_time.csv', 'loro_vs_within.csv'):
        print(f"  saved {rel(out / p)}")
    if save_figs and curves:
        with _batch_backend():
            _save_loro_vs_within_figure(curves, problem, cache, out / 'loro_vs_within.png',
                                        root, chance=1.0 / n_scored_classes(task))
    return pd.DataFrame(group)


def _save_loro_vs_within_figure(curves, problem, cache, path, root=None, chance=None):
    """Per LORO pipeline: LORO and the within twin on identical trials, and where they differ."""
    from .benchmark import _INK, _MUTED, _figure
    from .benchmark_core import t_ci95_halfwidth
    fig, axes = _figure(1, len(curves), figsize=(5.4 * len(curves), 4.3), sharey=True,
                        squeeze=False)
    for ax, (loro_p, (w, A, B, p_tmax, within_p)) in zip(axes[0], curves.items()):
        color, style = WB.PIPELINE_STYLE[loro_p]
        ends, lows = [], []
        for X, c, ls, name in ((A, color, style, f'LORO {loro_p}'),
                               (B, _MUTED, '--', f'within {within_p}')):
            m = np.nanmean(X, axis=0)
            half = np.array([t_ci95_halfwidth(X[:, j]) for j in range(X.shape[1])])
            ax.fill_between(w, m - half, m + half, color=c, alpha=0.10, linewidth=0, zorder=2)
            ax.plot(w, m, color=c, linestyle=ls, linewidth=2, label=name, zorder=3)
            ends.append((float(w[-1]), float(m[-1]), name.split(' ')[0]))
            lows.append(float(np.nanmin(m - half)))
        WB._sig_bar(ax, np.asarray(w), np.asarray(p_tmax), min(lows) - 0.02, _MUTED)
        WB._time_axes(ax, 'balanced accuracy' if ax is axes[0, 0] else '', chance=chance)
        WB._end_labels(ax, ends)
        ax.set_xlim(float(w[0]) - 0.2, float(w[-1]) + 1.2)
        ax.legend(fontsize=7.5, frameon=False, loc='upper left')
        ax.set_title(loro_p, fontsize=9, color=_INK)
    fig.suptitle(f'{problem} | {cache}: LORO (train blocks 1-2, test block 3) vs within-session '
                 f'CV on the SAME block-3 trials, mean of subjects (95% t-interval)\nbar: '
                 f'LORO - within, tmax-corrected p < .05', fontsize=9, color=_INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _savefig(fig, path, _common_paths(root, CACHES[cache][0]))
    plt.close(fig)


def summarize_loro(caches=None, problems=None, root=None, save_figs=True,
                   n_perm=WB.LATENCY_PERMUTATIONS):
    """
    Stage 2, from the stored predictions alone (re-runnable). Per problem x cache:
      LORO/Metrics/Group/tasks/<task>/              ts+FGDA and +drct on every test trial
      LORO/Metrics/Group/tasks/<task>/matched_k20/  all three on the post-warm-up trials
      WithinCV/Metrics/Group/tasks/<task>/          the twin
      Comparison/                                   compare_problem
    then Analysis/LORO_3rd_block/loro_overview.csv across every cache on disk (write_overview).
    """
    for cache in (caches or CACHES):
        protocol = loro_protocol(cache)
        for problem in (problems or PROBLEMS):
            task = PROBLEMS[problem]
            print(f"\n{'#' * 70}\n{problem} / {cache}\n{'#' * 70}")
            loro_an = _analysis(problem, cache, 'LORO')
            within_an = _analysis(problem, cache, 'WithinCV')
            WB.summarize_windowed_time(
                OUT_LABEL, list(TRAIN_ONLY_PIPELINES), MODE, n_perm, save_figs=save_figs,
                root=root, task=task, analysis=loro_an, protocol=protocol)
            WB.summarize_windowed_time(
                OUT_LABEL, list(LORO_PIPELINES), MODE, n_perm, save_figs=save_figs, root=root,
                task=task, analysis=loro_an, protocol=protocol, match_trials=True,
                tag=MATCHED_TAG)
            WB.summarize_windowed_time(OUT_LABEL, list(WITHIN_PIPELINES), MODE, n_perm,
                                       save_figs=save_figs, root=root, task=task,
                                       analysis=within_an)
            compare_problem(problem, cache, root, save_figs)
    write_design(root)
    _drop_stray_cache(root)
    return write_overview(root)


def write_overview(root=None):
    """
    Analysis/LORO_3rd_block/loro_overview.csv: one row per problem x cache x pipeline, read
    back from the tables summarize_loro wrote (so caches summarised separately combine).
    The train-only rows come from the all-trials tables, @K20 from the matched ones.
    """
    overview = []
    for problem, task in PROBLEMS.items():
        for cache in CACHES:
            pdir = _problem_dir(problem, cache, root)
            group = pdir / 'LORO' / 'Metrics' / 'Group' / 'tasks' / task
            comparison_path = pdir / 'Comparison' / 'loro_vs_within.csv'
            if not (group / 'per_subject_scalars.csv').exists() or not comparison_path.exists():
                continue
            comparison = pd.read_csv(comparison_path)
            for pipeline in LORO_PIPELINES:
                folder = group if pipeline in TRAIN_ONLY_PIPELINES else group / MATCHED_TAG
                s = pd.read_csv(folder / 'per_subject_scalars.csv')
                s = s[s.pipeline == pipeline]
                o = pd.read_csv(folder / 'onsets.csv')
                o = o[(o.curve == pipeline) & (o.measure == 'bal_acc')]
                ev, vo = describe(s['eval_bal_acc']), describe(s['vote_bal_acc'])
                row = {'problem': problem, 'cache': cache, 'pipeline': pipeline,
                       'trials': ('all block-3' if pipeline in TRAIN_ONLY_PIPELINES
                                  else 'post-warm-up'),
                       'n_subjects': ev['n'], 'chance': 1.0 / n_scored_classes(task),
                       'loro_eval_bal_acc': ev['mean'], 'loro_eval_ci95_low': ev['ci95_low'],
                       'loro_eval_ci95_high': ev['ci95_high'],
                       'loro_vote_bal_acc': vo['mean'],
                       'onset_s': o['onset_s'].iloc[0] if len(o) else None,
                       'precue_significant': (o['precue_significant'].iloc[0]
                                              if len(o) else None)}
                for _, g in comparison[comparison.loro_pipeline == pipeline].iterrows():
                    tag = g['metric']
                    row[f'within_{tag}'] = g['within_mean']
                    row[f'loro_minus_within_{tag}'] = g['mean']
                    row[f'p_holm_{tag}'] = g['p_holm']
                    if tag.endswith('same'):
                        row[f'loro_{tag}'] = g['loro_mean']
                overview.append(row)
    table = pd.DataFrame(overview)
    path = _root(root) / 'Analysis' / OUT_LABEL / 'loro_overview.csv'
    table.to_csv(path, index=False)
    print(f"  saved {path.relative_to(_root(root))}")
    return table
