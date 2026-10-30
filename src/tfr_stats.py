#%%
"""
Group-level (stage 5) inferential statistics on the per-subject TFRs.

Stage 4 (src/tfr_group.py) says what the cohort looks like. This says which of it
survives a test. Two tiers, because they answer different questions and have very
different power at N=10:

    run_roi_tests()       TIER 1, confirmatory. One number per subject/condition from
                          an a-priori sensorimotor ROI x band x active window, tested
                          with an EXACT paired sign-flip permutation t. This is where
                          the statistical power is.

    run_cluster_tests()   TIER 2, exploratory. Cluster-based permutation over
                          channels x freqs x times with real 3-D adjacency
                          (Maris & Oostenveld 2007), so effects that were not
                          pre-specified can still be found with FWER control across
                          the whole channel x frequency x time space (65 x 25 x 76 =
                          123,500 points on the reported grid).

    run_tfr_stats()       Both, plus figures and Figures/<label>/Group/Stats/
                          tfr_stats_summary.json.

WHY THIS EXISTS NOW. The stage-4 docs used to say group statistics had to wait,
because the sign-flip test is exact over ``2**N`` flips and at N=4 no cluster could
ever come out significant. From about N=10 the test has room to reject.

TIER 1 IS EXACT; TIER 2 IS NOT. Tier 1 enumerates all ``2**N`` flips (blocked, never
materialised - see ``exact_sign_flip_test``), so its p is exact down to ``2/2**N``.
Tier 2 draws ``cluster_n_permutations`` at random, because ``2**N`` clustering passes
is not affordable, so its p is a Monte Carlo estimate with a floor of ``1/n_perm``.
A tier-2 p sitting on that floor means "at most this", not "this".

The exact floor is ``2 / 2**N``, not ``1 / 2**N``: flipping EVERY subject's sign
negates t and so leaves |t| - and the two-tailed cluster statistic - untouched, so the
observed labelling always ties with its own mirror image and no two-tailed p can come
in below two counts. There are really only ``2**(N-1)`` distinct sign patterns, which
is what MNE enumerates. At N=4 that put the floor at 1/8 = 0.125; at N=10 it is
1/512 = 0.00195, which is the number that made this stage worth writing; by N=17 it is
2/131072 = 1.5e-5, and the binding limit has moved to tier 2's sampling instead.

WHICH TREE TO RUN ON. Prefer the logratio tree (``project_paths(label=None)``) over
``TFRs/percent/``. Power ratios are multiplicative and right-skewed; the log makes the
per-subject differences much closer to symmetric, which is what both the sign-flip null
and the t-statistic want. The percent tree is for reporting effect magnitudes, not for
inference. Whichever tree is used is recorded in the summary JSON.

HOW TO READ A CLUSTER RESULT. A significant cluster licenses the claim "the conditions
differ". It does NOT establish that they differ *at* those channels, times or
frequencies - cluster extent is not a confidence interval on the effect's location
(Sassenhagen & Draschkow 2019). Every printed summary here repeats that, because the
per-channel figures below are exactly the kind that invite the forbidden reading.

Driven from notebooks/TFR_Analysis.ipynb.

NOTE: under IPython, importing this module (through ``src.preprocessing``) switches
matplotlib to the Qt backend for interactive figures; a plain interpreter is fine too.
"""

import itertools
import json
import zlib
from collections import Counter
from datetime import datetime
from types import SimpleNamespace

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mne
from mne.channels import find_ch_adjacency
from mne.stats import combine_adjacency, permutation_cluster_1samp_test
from scipy.stats import t as t_dist

from . import params_spec
from .tfr_batch import (ELECTRODE_GROUPS, default_tfr_params, _savefig, jsonable, project_paths,
                        resolve_n_cycles)
from .tfr_group import load_group_tfrs

#%%
# ============================================================
# Configuration
# ============================================================

# The tier-1 ROIs: a laterality split of the montage's own FC / C / CP / P rows
# (tfr_batch.ELECTRODE_GROUPS) rather than channel lists invented here.
#
#   left / right   the hand-knob neighbourhoods, whose mu ERD should lateralise with the
#                  imagined hand. RightHand -> C3 and LeftHand -> C4 is the check that
#                  says the whole pipeline works.
#   mid            the medial strip a midline / third-limb representation would load on.
#   par_*          the parietal row, testing posterior parietal involvement in the
#                  third-limb contrasts instead of assuming it absent.
#
# Each row drops its lateral extremes, so FT9/FT7/FT8/FT10, T7/T8, TP9/TP7/TP8/TP10 and
# P7/P8 are in no ROI - they are the temporal rim, not sensorimotor or parietal cortex.
#
# FCz is in no ROI. The ROIs are defined on the recorded electrodes; FCz, the online
# reference, is reconstructed (AddRefChannel=True) for the montage, the CSD and the maps,
# but is not a recorded electrode. So 'mid' is 8 channels (2+3+3) rather than a symmetric 9.
#
# NOTE that every ROI added here widens the tmax family and weakens every cell already in
# it: going from 3 ROIs to 6 cost RightHand - LeftHand 0.0001 -> 0.0003 at N=17.
TIER1_ROIS = {
    'left':      ['FC5', 'FC3', 'C5', 'C3', 'CP5', 'CP3'],
    'right':     ['FC4', 'FC6', 'C4', 'C6', 'CP4', 'CP6'],
    'mid':       ['FC1', 'FC2', 'C1', 'Cz', 'C2', 'CP1', 'CPz', 'CP2'],
    'par_left':  ['P5', 'P3'],
    'par_mid':   ['P1', 'Pz', 'P2'],
    'par_right': ['P4', 'P6'],
}


def default_stats_params():
    """
    The statistical design: everything that decides WHAT is tested, in one place.

    This was arrived at experimentally, from a clear prior hypothesis but WITHOUT
    pre-registration, so do not read it as one. What it is for is reproducibility - the
    summary JSON records this dict, so a reported number can always be traced to the
    design that produced it.

    The warning that does hold regardless: every contrast or ROI x band cell added here
    widens a correction family and weakens everything already in it. Going from 3 ROIs to
    6 cost RightHand - LeftHand 0.0001 -> 0.0003 at N=17.
    """
    return {
        # --- design: what is tested, and over what ---------------------------------
        'rois': {name: list(chs) for name, chs in TIER1_ROIS.items()},
        # Masks are inclusive at BOTH ends, so 13 Hz falls in Mu and in Beta alike - the
        # two bands are not disjoint. Left as-is: making them disjoint flips no verdict.
        'bands': {'Mu': (8, 13), 'Beta': (13, 30)},
        'active_window': (0.5, 3.5),
        # Tier 1 only. "Is there any ERD at all", per condition, against its own
        # baseline. Valid because active_window does not overlap the baseline window.
        'zero_conditions': ['MiddleHand', 'RightHand', 'LeftHand', 'FixatedRest'],
        # The configured contrast family. FWER is controlled WITHIN each contrast
        # (tmax in tier 1, cluster in tier 2) and never across them, so Holm is applied
        # across this list - which means adding a contrast here weakens every other one.
        'contrasts': [
            ('RightHand', 'LeftHand'),       # lateralisation; the sanity check
            ('MiddleHand', 'RightHand'),     # third hand vs a natural hand
            ('MiddleHand', 'LeftHand'),
            ('MiddleHand', 'FixatedRest'),   # third hand vs rest
        ],
        'alpha': 0.05,

        # --- secondary: the same tests with the whole-head level removed -------------
        # The conditions differ in their whole-head band-power level, by enough to MASK
        # the spatial effect rather than create it. Subtracting each subject's whole-head
        # mean per condition re-expresses every cell relative to that level - which
        # CHANGES THE ESTIMAND, and, since the broad shift is physiology rather than a
        # reference artefact (see global_gain), removes signal. Reported beside the
        # primary analysis, never instead of it.
        'gain_norm_band': (8, 32),
        'gain_normalized_secondary': True,
        'gain_normalized_cluster': True,

        # --- tier 1: a-priori ROI test ----------------------------------------------
        # 'all' -> every one of the 2**N sign flips, i.e. the exact test. At N=10 that
        # is 1024 and costs nothing; above ~20 subjects it is sampled instead.
        'roi_n_permutations': 'all',

        # --- tier 2: cluster-based permutation --------------------------------------
        # Which contrasts get the expensive test. The 'vs zero' tests are deliberately
        # NOT here: with an effect that large the test returns one enormous cluster,
        # which costs a fortune and says nothing tier 1 has not already said better.
        'cluster_contrasts': [
            ('RightHand', 'LeftHand'),
            ('MiddleHand', 'RightHand'),
            ('MiddleHand', 'LeftHand'),
            ('MiddleHand', 'FixatedRest'),
        ],
        'cluster_freq_range': (8, 32),
        # The TFR is smooth on the scale of its analysis window (T = 1 s when
        # n_cycles = freqs), so testing every 20 ms sample is pure oversampling: it
        # inflates cluster extent in time and costs a fortune for no added information.
        # Applied as a whole-sample stride: on the 50 Hz TFR grid round(0.05 / 0.02) = 2
        # (Python rounds half to even), so the tested step is 40 ms.
        'cluster_time_step': 0.05,
        # Cluster-FORMING threshold as a two-tailed p, converted to t at df = N-1. This
        # is not the significance level - it only decides which bins are eligible to
        # join a cluster, and so trades focal-strong effects against broad-weak ones.
        'cluster_p_threshold': 0.05,
        'cluster_n_permutations': 1024,
        # Tier 2 samples, so it needs a seed to be reproducible at all; see _cluster_seed.
        'cluster_seed': 0,
        'cluster_tail': 0,
        'n_jobs': -1,

        # --- figures ------------------------------------------------------------------
        'tf_channels': ['C3', 'Cz', 'C4'],
        'figure_dpi': 150,
    }


STATS_PARAM_GROUPS = {
    'design': ('rois', 'bands', 'active_window', 'zero_conditions', 'contrasts', 'alpha'),
    'secondary': ('gain_norm_band', 'gain_normalized_secondary',
                  'gain_normalized_cluster'),
    'roi': ('roi_n_permutations',),
    'cluster': ('cluster_contrasts', 'cluster_freq_range', 'cluster_time_step',
                'cluster_p_threshold', 'cluster_n_permutations', 'cluster_seed',
                'cluster_tail', 'n_jobs'),
    'figures': ('tf_channels', 'figure_dpi'),
}

STATS_PARAM_DOCS = {
    'rois': 'a-priori channel groups each tier-1 value is averaged over',
    'bands': 'named frequency bands, Hz',
    'active_window': 'window every tier-1 value averages over, s; must miss the baseline',
    'zero_conditions': 'conditions tested against 0 (is there any ERD), tier 1 only',
    'contrasts': 'the configured contrast family; Holm is applied across it',
    'alpha': 'significance level for the reported verdicts',
    'gain_norm_band': 'band the whole-head gain scalar is averaged over, Hz',
    'gain_normalized_secondary': 'also run tier 1 with whole-head centering (a declared secondary)',
    'gain_normalized_cluster': 'extend that secondary pass to tier 2 (doubles its cost)',
    'roi_n_permutations': "sign flips for tier 1; 'all' = the exact test",
    'cluster_contrasts': 'which contrasts get the expensive cluster test',
    'cluster_freq_range': 'frequencies the cluster test runs over, Hz',
    'cluster_time_step': 'temporal resolution the cluster test subsamples to, s',
    'cluster_p_threshold': 'cluster-FORMING threshold as a two-tailed p, not the alpha',
    'cluster_n_permutations': 'sampled sign flips for tier 2; exact only if 2**N <= it',
    'cluster_seed': 'base seed for tier 2; each test derives its own stream from it, so the'
                    ' p-values are reproducible and adding a variant does not move the others',
    'cluster_tail': '0 = two-tailed, 1 = greater, -1 = less',
    'n_jobs': 'parallel jobs for the cluster test (-1 = all cores)',
    'tf_channels': 'channels the per-channel time-frequency figures are drawn for',
    'figure_dpi': 'resolution every figure is saved at',
}

KNOWN_STATS_KEYS = frozenset(k for group in STATS_PARAM_GROUPS.values() for k in group)

_STATS_GROUP_TITLES = {
    'design': 'STATS - DESIGN (recorded with every result; widening it costs power)',
    'secondary': 'STATS - SECONDARY, WHOLE-HEAD CENTERING (reported, never the verdict)',
    'roi': 'STATS - TIER 1, A-PRIORI ROI TEST',
    'cluster': 'STATS - TIER 2, CLUSTER PERMUTATION TEST',
    'figures': 'STATS - FIGURES',
}

_STATS_SUMMARIZE = {'zero_conditions': 'conditions', 'tf_channels': 'ch'}


def check_stats_params(stats_params, tfr_params=None, group=None):
    """
    Raise on a stats dict that would test something other than what it says.

    Mirrors ``tfr_batch.check_tfr_params``: a misspelled key is a silent no-op, which
    for a statistical design means quietly running a different test than the one
    written down, so it is an error rather than a warning.
    """
    unknown = params_spec.unknown_keys(stats_params, KNOWN_STATS_KEYS)
    if unknown:
        raise ValueError(f"STATS keys read by nothing: {', '.join(unknown)}. "
                         f"A misspelled key is silently ignored, so this is an error.")

    if not stats_params['rois']:
        raise ValueError("rois is empty: tier 1 would have nothing to average over.")
    if not stats_params['bands']:
        raise ValueError("bands is empty: tier 1 would have nothing to average over.")

    start, end = stats_params['active_window']
    if start >= end:
        raise ValueError(f"active_window = {stats_params['active_window']} does not "
                         f"run forwards.")
    # The tier-1 'vs zero' tests ask whether the post-cue change differs from the
    # baseline. If the window overlapped the baseline the answer would be partly
    # circular - the baseline was subtracted to make exactly that region zero.
    if tfr_params is not None and start < tfr_params['baseline'][1]:
        raise ValueError(
            f"active_window starts at {start} s but the baseline runs to "
            f"{tfr_params['baseline'][1]} s. Testing inside the baseline is circular: "
            f"that region was subtracted to be zero by construction.")

    # 'matched' centres each cell on the whole-head mean of its OWN band, so there is no single
    # range to validate - the bands themselves are checked above.
    if stats_params['gain_norm_band'] != 'matched':
        try:
            # _gain_band, not a direct unpack: 'matched' is a sentinel, not a pair
            lo, hi = _reference_band_span(stats_params)
        except (TypeError, ValueError):
            raise ValueError(
                f"gain_norm_band = {stats_params['gain_norm_band']!r} must be a (lo, hi) pair "
                f"or the string 'matched'.")
        if lo >= hi:
            raise ValueError(f"gain_norm_band = {stats_params['gain_norm_band']} does not "
                             f"run forwards.")

    if not 0 < stats_params['alpha'] < 1:
        raise ValueError(f"alpha = {stats_params['alpha']} is not in (0, 1).")
    if not 0 < stats_params['cluster_p_threshold'] < 1:
        raise ValueError(f"cluster_p_threshold = {stats_params['cluster_p_threshold']} "
                         f"is not in (0, 1).")
    if stats_params['cluster_tail'] not in (-1, 0, 1):
        raise ValueError(f"cluster_tail = {stats_params['cluster_tail']}; "
                         f"expected -1, 0 or 1.")
    if stats_params['cluster_time_step'] <= 0:
        raise ValueError("cluster_time_step must be > 0 s.")

    fmin, fmax = stats_params['cluster_freq_range']
    if fmin >= fmax:
        raise ValueError(f"cluster_freq_range = {stats_params['cluster_freq_range']} "
                         f"does not run forwards.")

    # Every frequency band asked for must exist on the TFR grid. A range running past it
    # is silently clipped by the freq masks, so the summary would record a range that was
    # never tested - the same silent mismatch the checks above exist to prevent.
    if group is not None:
        grid_lo, grid_hi = float(group.freqs[0]), float(group.freqs[-1])
        # 'matched' is a sentinel, not a range; its effective span is the union of the bands,
        # and each band is range-checked on its own right below anyway
        ranges = {'cluster_freq_range': stats_params['cluster_freq_range'],
                  'gain_norm_band': _reference_band_span(stats_params)}
        ranges |= {f'bands[{name!r}]': band
                   for name, band in stats_params['bands'].items()}
        for label, (lo, hi) in ranges.items():
            if lo < grid_lo or hi > grid_hi:
                raise ValueError(
                    f"{label} = ({lo}, {hi}) Hz runs outside the TFR grid "
                    f"({grid_lo:g}-{grid_hi:g} Hz). The mask would clip it silently and "
                    f"the summary would name a range that was never tested.")

    # Every contrast must name conditions that exist, and every ROI channel must be in
    # the montage. Both fail late and confusingly otherwise - a missing ROI channel
    # would silently shrink the average rather than raise.
    if group is not None:
        known = set(group.events)
        named = {c for c in stats_params['zero_conditions']}
        named |= {c for pair in stats_params['contrasts'] for c in pair}
        named |= {c for pair in stats_params['cluster_contrasts'] for c in pair}
        missing = sorted(named - known)
        if missing:
            raise ValueError(f"STATS names conditions the cohort does not have: "
                             f"{missing}. Available: {sorted(known)}.")
        for roi, channels in stats_params['rois'].items():
            absent = [ch for ch in channels if ch not in group.ch_names]
            if absent:
                raise ValueError(
                    f"ROI {roi!r} names channels not in the montage: {absent}. "
                    f"(FCz is absent by design - this pipeline runs "
                    f"AddRefChannel=False, so the online reference is never rebuilt.)")

    if group is not None:
        n_subjects = len(group.subjects)
        floor = two_tailed_p_floor(n_subjects)
        if floor > stats_params['alpha']:
            raise ValueError(
                f"N = {n_subjects} gives only 2**({n_subjects}-1) = "
                f"{2 ** (n_subjects - 1)} distinct sign patterns, so the smallest "
                f"attainable two-tailed p is {floor:.4f} - already above alpha = "
                f"{stats_params['alpha']}. No result could ever be significant; this "
                f"is the reason stage 5 waited for the cohort to grow.")
    return stats_params


def two_tailed_p_floor(n_subjects):
    """
    The smallest p an exact two-tailed sign-flip test can return at this N.

    ``2 / 2**N``, not ``1 / 2**N``. Flipping every subject's sign negates t and leaves
    |t| unchanged, so the observed labelling always ties with its own mirror and the
    count can never be 1. Equivalently there are only ``2**(N-1)`` distinct patterns.
    """
    return 2.0 / 2 ** n_subjects


def describe_stats_params(stats_params):
    """Print the design back, marking anything that departs from the library default."""
    params_spec.describe(
        stats_params, groups=STATS_PARAM_GROUPS, docs=STATS_PARAM_DOCS,
        defaults=default_stats_params(), titles=_STATS_GROUP_TITLES,
        known=KNOWN_STATS_KEYS, summarize=_STATS_SUMMARIZE)
    n_tests = len(stats_params['zero_conditions']) + len(stats_params['contrasts'])
    print(f"  -> tier 1 family: {n_tests} tests, Holm-corrected across all of them")
    print(f"  -> tier 2: {len(stats_params['cluster_contrasts'])} cluster test(s)")
    print("  -> verdicts follow Holm; BH is computed and printed beside it, never "
          "instead of it")
    if stats_params.get('gain_normalized_secondary'):
        also = ' + tier 2' if stats_params.get('gain_normalized_cluster') else ''
        print(f"  -> declared secondary: tier 1{also} repeated with whole-head centering "
              f"removed")
    print("  ('*' = differs from the default)")


#%%
# ============================================================
# The exact sign-flip test
# ============================================================


def _t_stat(X):
    """
    One-sample t along the first axis, with a zero-variance cell mapped to t = 0.

    A cell where every subject has the identical value carries no evidence either way;
    letting it come out as inf would hand it the largest statistic in the family and
    let it dominate the tmax null.
    """
    n = X.shape[0]
    sd = X.std(axis=0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = X.mean(axis=0) / (sd / np.sqrt(n))
    return np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


# The sampling budget used when the exact enumeration is out of reach but the caller
# asked for 'all'. Reading 'all' as "draw 2**N vectors at random" is strictly worse than
# the enumeration it cannot do - slower, hungrier, and not exact either - so 'all'
# degrades to a fixed budget. Floor 2/100000 = 2e-5, far below any alpha worth reporting.
SAMPLED_FALLBACK = 100_000

# The largest N whose 2**N sign flips are still enumerated. This is a TIME budget, not a
# correctness limit: the enumeration is blocked, so memory is flat and the cost is linear in
# 2**N, doubling with every subject. Measured on 10 tier-1 cells: N=20 exact 3.5 s, N=21 exact
# 7.4 s, and the cap is what decides between them - a cohort one subject over it does not get a
# slower exact test, it silently gets a SAMPLED_FALLBACK-draw test with a floor of 2e-5 instead
# of 2/2**N. Raised from 20 to 22 when the cohort reached N=21 so that tier 1 stayed exact; at
# N=23 (~30 s per call) revisit rather than assume.
MAX_EXACT_N = 22

# Sign vectors per block in exact_sign_flip_test; see the note in its body.
_SIGN_FLIP_BLOCK = 8192


def sign_flip_count(n_samples, n_permutations='all', max_exact=MAX_EXACT_N):
    """
    How many sign vectors will be tested, and whether that is the complete set.

    Split out from ``sign_flip_orders`` so a caller can size the null, and know whether
    it is exact, before deciding how to walk it.
    """
    n_exact = 2 ** n_samples
    wanted = n_exact if n_permutations == 'all' else int(n_permutations)
    if n_samples <= max_exact and n_exact <= wanted:
        return n_exact, True
    if n_permutations == 'all':
        wanted = min(wanted, SAMPLED_FALLBACK)
    return int(wanted), False


def sign_flip_blocks(n_samples, n_perm, exact, seed=0, block=_SIGN_FLIP_BLOCK):
    """
    Yield the sign vectors in blocks of at most ``block`` rows.

    The enumeration is INDEXED rather than stored, so which vectors come out does not
    depend on the block size - block ``k`` is always rows ``k*block .. (k+1)*block`` of
    the one ordering ``sign_flip_orders`` returns. That is what lets the caller block
    the null without changing its answer.
    """
    if exact:
        cols = np.arange(n_samples)
        for start in range(0, n_perm, block):
            idx = np.arange(start, min(start + block, n_perm))
            yield 1.0 - 2.0 * ((idx[:, None] >> cols) & 1).astype(float)
        return
    rng = np.random.default_rng(seed)
    for start in range(0, n_perm, block):
        signs = rng.choice([-1.0, 1.0], size=(min(block, n_perm - start), n_samples))
        if start == 0:
            signs[0] = 1.0      # the observed labelling, so no p can come out as 0
        yield signs


def sign_flip_orders(n_samples, n_permutations='all', max_exact=MAX_EXACT_N, seed=0):
    """
    The sign vectors to test, and whether they are the complete set.

    Under the paired null the sign of each subject's difference is arbitrary, so the
    null distribution is generated by flipping them. With ``n_samples`` subjects there
    are only ``2**n_samples`` distinct flips: at or below ``max_exact`` we enumerate all of
    them and the p-value is exact, above it we sample (see ``MAX_EXACT_N``).

    The observed labelling (all +1) is always included, which is what stops a p-value
    of exactly 0. For a two-tailed statistic the floor is 2/len(orders), not
    1/len(orders): the all-negative vector is in here too and mirrors the observed one
    (see ``two_tailed_p_floor``).

    This materialises the whole set, which at N=20 is 168 MB on its own.
    ``exact_sign_flip_test`` does not use it - it walks ``sign_flip_blocks``.
    """
    n_perm, exact = sign_flip_count(n_samples, n_permutations, max_exact)
    blocks = sign_flip_blocks(n_samples, n_perm, exact, seed=seed, block=n_perm)
    return next(iter(blocks)), exact


def exact_sign_flip_test(X, n_permutations='all', seed=0, block=_SIGN_FLIP_BLOCK):
    """
    Paired permutation t-test over ``X`` of shape ``(n_subjects, n_cells)``.

    Returns the observed t per cell, the uncorrected p, and the p corrected across
    cells by the **tmax** method: compare each cell's |t| against the distribution of
    the LARGEST |t| anywhere in the family. That controls the family-wise error rate
    like Bonferroni but is strictly more powerful when the cells are correlated
    (Nichols & Holmes 2002) - and ROI x band cells drawn from overlapping electrodes
    and adjacent frequencies certainly are.

    Returns
    -------
    SimpleNamespace
        ``t, p_raw, p_tmax, n_permutations, exact, dz``
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n_subjects, n_cells = X.shape

    n_perm, exact = sign_flip_count(n_subjects, n_permutations)
    t_obs = _t_stat(X)
    abs_obs = np.abs(t_obs)

    # Both p-values are COUNTS, and counts add across blocks, so the null is walked in
    # blocks and never stored. It used to be one (n_perm, n_subjects, n_cells) array,
    # which was a few hundred KB at the N=10 this stage was written for - but the product
    # grows as 2**N: 0.1 GB at N=17, 1 GB at N=20, and the mean/std temporaries inside
    # _t_stat double it again. Blocking walks the same enumeration in the same order, so
    # the answer is bit-identical - which the tests rely on.
    count_raw = np.zeros(n_cells, dtype=np.int64)
    count_tmax = np.zeros(n_cells, dtype=np.int64)
    for signs in sign_flip_blocks(n_subjects, n_perm, exact, seed=seed, block=block):
        # (block, n_subjects, n_cells) -> t along the subject axis.
        abs_null = np.abs(_t_stat(np.swapaxes(signs[:, :, None] * X[None, :, :], 0, 1)))
        count_raw += (abs_null >= abs_obs[None, :]).sum(axis=0)
        count_tmax += (abs_null.max(axis=1)[:, None] >= abs_obs[None, :]).sum(axis=0)

    p_raw = count_raw / n_perm
    p_tmax = count_tmax / n_perm

    # Cohen's dz - the paired effect size. At these sample sizes this matters more than
    # the p-value: a test this small can only reject on a large effect, so reporting the
    # size is what makes a null result interpretable.
    sd = X.std(axis=0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        dz = np.nan_to_num(X.mean(axis=0) / sd, nan=0.0, posinf=0.0, neginf=0.0)

    return SimpleNamespace(t=t_obs, p_raw=p_raw, p_tmax=p_tmax, dz=dz,
                           n_permutations=n_perm, exact=exact)


def holm_adjusted(pvalues):
    """
    Holm-Bonferroni adjusted p-values, in the input's order.

    Used across the CONTRAST family, one level above the within-contrast correction:
    tmax and the cluster test each control the error rate inside one contrast, and
    nothing in either of them knows that seven other contrasts were also run.
    """
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted, running, m = np.empty(len(p)), 0.0, len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def bh_adjusted(pvalues):
    """
    Benjamini-Hochberg adjusted p-values (q-values), in the input's order.

    REPORTED ONLY - ``holm_adjusted`` carries the verdict. Three reasons, and the third
    is specific to this design:

    1. Holm is valid under arbitrary dependence. BH needs positive regression dependence,
       which is not checkable for two-tailed permutation min-p and cluster-mass statistics
       computed on overlapping data - these contrasts share conditions. The dependence-free
       FDR is Benjamini-Yekutieli, whose multiplier at m=8 is sum(1/i) = 2.72, i.e. WORSE
       than Holm for the small p-values here.
    2. The claims are per-contrast. FDR bounds the expected PROPORTION of false discoveries
       in the set; it says nothing about the probability that one cited claim is false.
    3. Tier 1's family contains four vs-zero manipulation checks that cannot plausibly
       fail, and under BH those tiny p-values SUBSIDISE the real contrasts: padding the
       family with certain-positives lowers their q. Holm's multiplier depends on how many
       tests have a LARGER p, so it is immune to that.

    It is here so the summary can show when the two corrections disagree, rather than
    leaving a reader to discover that a verdict was correction-sensitive.
    """
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted, running, m = np.empty(len(p)), 1.0, len(p)
    # Step UP: from the largest p down, each q is capped by every larger one.
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        running = min(running, m / (rank + 1) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def apply_family_corrections(rows, n_family=None):
    """
    Attach ``p_holm`` (the verdict) and ``p_bh`` (reported alongside) to one family.

    ``n_family`` pins the family size at its CONFIGURED value when ``rows`` is short -
    a contrast that raised and was recorded in ``failures`` must not shrink m, because
    that would silently flatter every contrast that did survive. The missing tests enter
    the correction at p = 1.0 and are dropped from the output.
    """
    p = [r['p_test'] for r in rows]
    full = p + [1.0] * max(0, (n_family if n_family is not None else len(p)) - len(p))
    for row, p_holm, p_bh in zip(rows, holm_adjusted(full), bh_adjusted(full)):
        row['p_holm'] = float(p_holm)
        row['p_bh'] = float(p_bh)
    return rows


#%%
# ============================================================
# Tier 1 - a-priori ROI x band
# ============================================================


def global_gain(group, stats_params, band=None):
    """
    The offset subtracted by WHOLE-HEAD BROADBAND CENTERING: one scalar per subject x condition.

    Averaged over EVERY channel, over the reference band (``gain_norm_band``, or the cell's own
    band when that is ``'matched'``), over ``active_window``.

    WHAT ZERO MEANS AFTERWARDS. Centred values are NOT ERD/ERS. Zero means "equal to this
    subject and condition's whole-head average over the reference band", so a positive centred
    value can still be a suppression relative to baseline. Anything read off centred numbers has
    to be phrased against that reference, not against the pre-cue baseline.

    IT IS A LOG OFFSET. The TFRs are logratios, so this is ``mean(log10 r) = log10(GM(r))``:
    ``10**g`` is the geometric mean of the power ratios, not ``g`` itself, and the subtraction is
    a division of ratios rather than of total scalp power.

    THE CONDITIONS DO DIFFER IN IT. On the N=20 continuous-pipeline run the whole-head 8-32 Hz
    means were MiddleHand -0.0386, RightHand -0.0310, LeftHand -0.0361, FixatedRest -0.0478, so a
    cluster spanning most of the montage could be ranking this term rather than a topography.

    IT IS NOT A FLAT OFFSET, and subtracting it is not "cleaning up". Measured per channel over
    8-32 Hz, 0.5-3.5 s, the across-channel SD (0.019-0.033) is comparable to the mean itself, and
    each condition has a clear topography - RightHand peaks at CP3, LeftHand at C4, MiddleHand at
    CP1, FixatedRest at Oz. This scalar is the whole-head AVERAGE of a structured field, so
    removing it re-references the power topography to its own spatial mean.

    WHAT IT DOES NOT ESTABLISH. Earlier text here argued that a power shift surviving CSD must be
    distributed cortical activity. That does not follow. CSD is a linear spatial Laplacian: a
    structured field scaled by ``a`` keeps its shape while its power scales by ``a**2``, so broad
    power modulation survives it, and so can residual artifact. Removing spatially uniform
    VOLTAGE is not the same as removing a widespread change in POWER, and survival identifies the
    subtracted component as neither signal nor nuisance. Spatial structure alone cannot apportion
    it either - physiology and nuisance can both be present.

    WHAT THE SECONDARY THEREFORE ESTIMATES. "Do regional/band responses differ between conditions
    after subtracting each condition's whole-head mean over the reference band?" It is NOT a test
    of spatial pattern independent of response strength: the broadband form does not remove each
    band's own spatial mean, and even the matched form leaves amplitude scaling, since two maps of
    identical shape differing by a factor of two still differ after centering. The primary
    analysis remains the un-centred one.
    """
    lo, hi = _gain_band(stats_params, band)
    tmin, tmax = stats_params['active_window']
    freq_mask = (group.freqs >= lo) & (group.freqs <= hi)
    time_mask = (group.times >= tmin) & (group.times <= tmax)
    return {(s, c): float(group.by_subject[s][c]
                          .data[:, freq_mask][:, :, time_mask].mean())
            for s in group.subjects for c in group.events}



def _reference_band_span(stats_params):
    """
    A single (lo, hi) for summaries that describe the reference band as one range.

    With ``gain_norm_band='matched'`` there is no single range - each cell uses its own band - so
    the span of the configured bands is reported instead. Only for description and for
    band-agnostic diagnostics; the centering itself always uses ``_gain_band`` per cell.
    """
    setting = stats_params.get('gain_norm_band')
    if isinstance(setting, str) and setting == 'matched':
        edges = [edge for band in stats_params['bands'].values() for edge in band]
        return (min(edges), max(edges))
    return tuple(setting)


def _gain_band(stats_params, band=None):
    """
    The frequency range the centering offset is averaged over.

    ``gain_norm_band='matched'`` centres each cell on the whole-head mean OF ITS OWN BAND;
    anything else is a literal (lo, hi) applied to every cell. The distinction matters: a
    broadband offset does not remove each band's spatial mean, so a condition difference that is
    uniform across the scalp within mu can survive it if beta behaves differently - the secondary
    result then reflects spectral as well as spatial differences.
    """
    setting = stats_params.get('gain_norm_band')
    if isinstance(setting, str) and setting == 'matched':
        if band is None:
            raise ValueError("gain_norm_band='matched' needs a band; the caller must pass the "
                             "cell's own band rather than one broadband range")
        return tuple(stats_params['bands'][band])
    return tuple(setting)



def jensen_offsets(group, tfr_params, stats_params):
    """
    The temporal Jensen gap, per subject x condition x ROI x band.

    The TFRs are ``log10(P(t,f) / B(f))`` with ``B`` the ARITHMETIC mean of ``P`` over the
    baseline window, so by concavity the mean of the logratio INSIDE that window is <= 0 even
    with no event-related change:

        mean_t log10(P/B) = mean_t log10 P - log10 mean_t P  <=  0.

    Reported per cell, not pooled, because what matters to a contrast is the DIFFERENCE of the
    two conditions' offsets, and that difference does not have to vanish: on this cohort the
    pooled gap is -0.0022 but FixatedRest's is -0.0027 against MiddleHand's -0.0019, so the
    MH-FR contrast carries ~0.0008 of it - about 9% of the 0.0092 that whole-head centering
    removes from the same contrast.

    Note this is the gap of the TRIAL-AVERAGED power: ``average=True`` averages power before the
    log, so nothing is introduced across trials. That is narrower than "there is no Jensen gap" -
    averaging first does not rule out every finite-sample bias involving a logarithm.

    Returns ``{'per_cell': {...}, 'per_condition': {...}, 'pooled': float}``.
    """
    b0, b1 = tfr_params['baseline']
    mask = (group.times >= b0) & (group.times <= b1)
    ch_index = {ch: i for i, ch in enumerate(group.ch_names)}

    per_cell, per_condition, pooled = {}, {}, []
    for condition in group.events:
        by_subject = np.array([group.by_subject[s][condition].data[:, :, mask].mean()
                               for s in group.subjects])
        per_condition[condition] = {'mean': float(by_subject.mean()),
                                    'sd': float(by_subject.std(ddof=1)),
                                    'max': float(by_subject.max())}
        pooled.append(by_subject)
        for roi, channels in stats_params['rois'].items():
            picks = [ch_index[ch] for ch in channels if ch in ch_index]
            for band, (fmin, fmax) in stats_params['bands'].items():
                fmask = (group.freqs >= fmin) & (group.freqs <= fmax)
                values = np.array([
                    group.by_subject[s][condition].data[picks][:, fmask][:, :, mask].mean()
                    for s in group.subjects])
                per_cell[f'{condition}|{roi}|{band}'] = {'mean': float(values.mean()),
                                                         'sd': float(values.std(ddof=1))}
    return {'per_cell': per_cell, 'per_condition': per_condition,
            'pooled': float(np.concatenate(pooled).mean()),
            'note': 'temporal Jensen gap of the trial-averaged power, logratio units'}


def meanlogratio_cells(group, tfr_params, stats_params):
    """
    Tier-1 cells recomputed under a ``meanlogratio`` baseline, with no TFR recomputation.

    MNE 1.6.1 has no such mode, but the conversion is exact arithmetic on the saved logratio
    TFRs, which retain their baseline samples:

        R_meanlogratio = R_logratio - mean_{t in baseline} R_logratio

    i.e. referencing each channel x frequency to the GEOMETRIC mean of its baseline power rather
    than the arithmetic one. Per subject, condition, channel and frequency, on a copy. The
    difference between the two is exactly the Jensen gap above, so this is the sensitivity
    analysis for it rather than a second opinion about anything else.
    """
    b0, b1 = tfr_params['baseline']
    bmask = (group.times >= b0) & (group.times <= b1)
    tmin, tmax = stats_params['active_window']
    tmask = (group.times >= tmin) & (group.times <= tmax)
    ch_index = {ch: i for i, ch in enumerate(group.ch_names)}

    cells = {}
    for condition in group.events:
        for roi, channels in stats_params['rois'].items():
            picks = [ch_index[ch] for ch in channels if ch in ch_index]
            for band, (fmin, fmax) in stats_params['bands'].items():
                fmask = (group.freqs >= fmin) & (group.freqs <= fmax)
                logratio, meanlog = [], []
                for subject in group.subjects:
                    data = group.by_subject[subject][condition].data[picks][:, fmask]
                    offset = data[:, :, bmask].mean(axis=2, keepdims=True)
                    logratio.append(float(data[:, :, tmask].mean()))
                    meanlog.append(float((data - offset)[:, :, tmask].mean()))
                logratio, meanlog = np.array(logratio), np.array(meanlog)
                cells[f'{condition}|{roi}|{band}'] = {
                    'logratio_mean': float(logratio.mean()),
                    'meanlogratio_mean': float(meanlog.mean()),
                    'difference': float((meanlog - logratio).mean())}
    return cells


def taper_support(group, tfr_params, stats_params):
    """
    A TAPER-SUPPORT CHECK: where each estimate's nominal window reaches on the sampled grid.

    ``T(f) = n_cycles(f) / f``; with ``n_cycles = freqs`` that is 1.000 s at every frequency, so
    the estimate centred at time ``t`` draws on ``[t - T/2, t + T/2]``.

    THIS IS NOT A PROOF OF NO LEAKAGE. It bounds the multitaper window only. Earlier stages
    filter with MNE's default zero-phase (non-causal) filters, which spread information in both
    directions in time before this stage ever runs, so post-cue activity can reach pre-cue
    samples regardless of this arithmetic. Recorded as a qualification; the baseline window is
    not moved on the strength of it.
    """
    freqs = np.asarray(tfr_params['freqs'], dtype=float)
    n_cycles = np.asarray(resolve_n_cycles(tfr_params), dtype=float)
    widths = n_cycles / freqs
    b0, b1 = tfr_params['baseline']
    a0, a1 = stats_params['active_window']
    times = np.asarray(group.times, dtype=float)
    # the sampled grid points actually used, not the nominal request
    last_baseline = float(times[times <= b1].max())
    first_active = float(times[times >= a0].min())
    half = float(widths.max()) / 2
    return {
        'window_s': {'min': float(widths.min()), 'max': float(widths.max())},
        'n_cycles': 'freqs' if tfr_params.get('n_cycles') is None else 'explicit',
        'baseline_window': [b0, b1],
        'last_baseline_sample': last_baseline,
        'last_baseline_support': [last_baseline - half, last_baseline + half],
        'active_window': [a0, a1],
        'first_active_sample': first_active,
        'first_active_support': [first_active - half, first_active + half],
        'margin_to_cue_s': float(0.0 - (last_baseline + half)),
        'margin_to_epoch_start_s': float((b0 - half) - float(times.min())),
        'caveat': ('nominal multitaper support only; zero-phase filtering upstream is '
                   'non-causal and can move information across the cue independently of this'),
    }


def baseline_diagnostics(group, tfr_params, stats_params):
    """Every baseline-side diagnostic in one record, for the summary JSON and the log."""
    diagnostics = {
        'jensen': jensen_offsets(group, tfr_params, stats_params),
        'meanlogratio_cells': meanlogratio_cells(group, tfr_params, stats_params),
        'taper_support': taper_support(group, tfr_params, stats_params),
        # under 'matched' there is no single whole-head gain - each band has its own, so report
        # them per band rather than asking global_gain for a range it does not have
        'whole_head_gain': ({band: {c: float(np.mean([global_gain(group, stats_params, band)[(s, c)]
                                                      for s in group.subjects]))
                                    for c in group.events}
                             for band in stats_params['bands']}
                            if stats_params.get('gain_norm_band') == 'matched'
                            else {c: float(np.mean([global_gain(group, stats_params)[(s, c)]
                                                    for s in group.subjects]))
                                  for c in group.events}),
    }
    jensen = diagnostics['jensen']
    support = diagnostics['taper_support']
    print(f"\n  baseline diagnostics")
    print(f"    Jensen gap (trial-averaged power): pooled {jensen['pooled']:+.5f} logratio; "
          + ', '.join(f"{c} {v['mean']:+.5f}" for c, v in jensen['per_condition'].items()))
    print(f"    taper support: T = {support['window_s']['max']:.3f} s; last baseline estimate "
          f"draws on [{support['last_baseline_support'][0]:+.2f}, "
          f"{support['last_baseline_support'][1]:+.2f}] s "
          f"(margin to cue {support['margin_to_cue_s']:+.2f} s)")
    print(f"    {support['caveat']}")
    return diagnostics



def baseline_power_by_roi(subjects=None, params_dict=None, tfr_params=None, stats_params=None,
                          paths=None, cache_path=None):
    """
    ABSOLUTE baseline power per subject x condition x channel x frequency, un-baselined.

    Only baselined TFRs are saved, and a ratio cannot be un-divided, so this recomputes the TFRs
    from the cached induced epochs and skips ``apply_baseline``. About 40 s per subject.

    THE FINITE-SAMPLE CORRECTION APPLIES HERE, unlike everywhere else in this stack. The induced
    epochs had each class's evoked estimated from its own ``n`` trials and subtracted, which
    leaves ``E[(x_i - xbar)^2] = (1 - 1/n) sigma^2``; under a baseline RATIO that factor cancels,
    but this function reports absolute power, so it does not. Each condition's power is therefore
    multiplied by ``n/(n-1)`` using the post-AutoReject count for THAT class, read from
    ``<subject>_continuous_meta.json``, and applied exactly once. With 45 MI trials against 30
    rest the two factors are 1.0227 and 1.0345, so a ratio of two conditions carries
    ``log10(1.0227/1.0345) = -0.0050`` of pure arithmetic - not negligible beside effects of
    -0.03 to -0.13, which is the whole reason it is applied here.

    Returns ``{subject: {condition: {'power': (n_ch, n_freq), 'n_trials': int,
    'correction': float}}}`` plus ``ch_names`` and ``freqs``.
    """
    from mne.time_frequency import tfr_multitaper
    from .tfr_batch import (_cache_paths, _prepare_tfr_epochs, default_params as tfr_defaults,
                            default_tfr_params as tfr_default_params, list_subjects)

    paths = paths or project_paths()
    params_dict = params_dict or tfr_defaults()
    tfr_params = tfr_params or tfr_default_params()
    stats_params = stats_params or default_stats_params()
    subjects = subjects or list_subjects(paths)
    b0, b1 = tfr_params['baseline']
    n_cycles = resolve_n_cycles(tfr_params)

    out, ch_names, freqs = {}, None, None
    for i, subject in enumerate(subjects, 1):
        cache = _cache_paths(subject, paths)
        if not cache.induced.exists():
            print(f"  !! [{subject}] no induced epochs; skipped")
            continue
        counts = {}
        if cache.continuous_meta.exists():
            counts = (json.loads(cache.continuous_meta.read_text())
                      .get('autoreject', {}).get('after', {}))
        print(f"[{i}/{len(subjects)}] {subject}: un-baselined TFR for the baseline window",
              flush=True)
        epochs, _, _, _ = _prepare_tfr_epochs(subject, params_dict, tfr_params, paths)
        out[subject] = {}
        for condition in params_dict['desired_events']:
            if condition not in epochs.event_id:
                continue
            power = tfr_multitaper(epochs[condition], freqs=tfr_params['freqs'],
                                   n_cycles=n_cycles,
                                   time_bandwidth=tfr_params['time_bandwidth'],
                                   use_fft=True, return_itc=False, average=True,
                                   decim=tfr_params['decim'], n_jobs=tfr_params['n_jobs'],
                                   verbose='error')
            mask = (power.times >= b0) & (power.times <= b1)
            n_trials = int(counts.get(condition, len(epochs[condition])))
            correction = n_trials / (n_trials - 1) if n_trials > 1 else float('nan')
            out[subject][condition] = {
                'power': power.data[:, :, mask].mean(axis=2) * correction,
                'n_trials': n_trials, 'correction': float(correction)}
            ch_names, freqs = power.ch_names, power.freqs
        del epochs

    result = {'by_subject': out, 'ch_names': ch_names, 'freqs': freqs,
              'baseline_window': [b0, b1]}
    if cache_path:
        np.savez_compressed(cache_path, **{
            f'{s}|{c}': v['power'] for s, by_c in out.items() for c, v in by_c.items()},
            ch_names=np.array(ch_names), freqs=np.array(freqs))
        print(f"  saved {cache_path}")
    return result


def paired_baseline_contrasts(baselines, stats_params, alpha=0.05):
    """
    Does a baseline difference matter to the contrast built on it? Paired, in logratio units.

    For each subject, ROI, band and condition pair:

        q_s = mean over channels, frequencies of  log10( B_{s,A} / B_{s,B} )

    the log taken BEFORE the average, matching the estimand the analysis already uses. Because
    the reported effect is ``log10(active/baseline)``, this term enters the condition contrast
    with a MINUS sign and is directly comparable to it on the same scale - which is what makes
    "different enough to matter" measurable. Between-subject spread of each condition's baseline
    does not answer that question: the design is within-subject.

    Returns ``{f'{A}-{B}|{roi}|{band}': {mean, sd, ci_low, ci_high, n}}``.
    """
    from scipy.stats import t as t_dist

    by_subject = baselines['by_subject']
    ch_index = {ch: i for i, ch in enumerate(baselines['ch_names'])}
    freqs = np.asarray(baselines['freqs'], dtype=float)
    subjects = [s for s in by_subject if by_subject[s]]
    conditions = sorted({c for s in subjects for c in by_subject[s]})

    out = {}
    for cond_a, cond_b in itertools.combinations(conditions, 2):
        for roi, channels in stats_params['rois'].items():
            picks = [ch_index[ch] for ch in channels if ch in ch_index]
            for band, (fmin, fmax) in stats_params['bands'].items():
                fmask = (freqs >= fmin) & (freqs <= fmax)
                values = []
                for subject in subjects:
                    entry = by_subject[subject]
                    if cond_a not in entry or cond_b not in entry:
                        continue
                    a = entry[cond_a]['power'][picks][:, fmask]
                    b = entry[cond_b]['power'][picks][:, fmask]
                    with np.errstate(divide='ignore', invalid='ignore'):
                        values.append(float(np.nanmean(np.log10(a / b))))
                values = np.asarray(values, dtype=float)
                if values.size < 2:
                    continue
                mean, sd = float(values.mean()), float(values.std(ddof=1))
                half = float(t_dist.ppf(1 - alpha / 2, values.size - 1) * sd / np.sqrt(values.size))
                out[f'{cond_a}-{cond_b}|{roi}|{band}'] = {
                    'mean': mean, 'sd': sd, 'ci_low': mean - half, 'ci_high': mean + half,
                    'n': int(values.size)}
    return out


def peak_desync_channels(group, stats_params):
    """
    Where each condition desynchronises most: ``{condition: (channel, value)}``.

    Per-channel mean over ``gain_norm_band`` and ``active_window``, averaged across
    subjects, then the minimum. Two lines of output, and the cheapest end-to-end check
    this pipeline has: RightHand must land on C3 and LeftHand on C4. If contralateral mu
    ERD is not there, something upstream is wrong and no stage-5 p-value is worth reading.

    It also explains the MiddleHand - FixatedRest contrast. At N=17 MiddleHand peaked at
    CP1 (medial) and FixatedRest at PO4 (occipito-parietal), so their difference is
    POSITIVE over posterior sites - which is the parietal cell that carries that contrast,
    and the reason a fixation/visual-attention account is hard to rule out.
    """
    # _gain_band, not a direct unpack: 'matched' is a sentinel, not a pair
    lo, hi = _reference_band_span(stats_params)
    tmin, tmax = stats_params['active_window']
    freq_mask = (group.freqs >= lo) & (group.freqs <= hi)
    time_mask = (group.times >= tmin) & (group.times <= tmax)

    peaks = {}
    for condition in group.events:
        per_channel = np.mean(
            [group.by_subject[s][condition].data[:, freq_mask][:, :, time_mask]
             .mean(axis=(1, 2)) for s in group.subjects], axis=0)
        idx = int(np.argmin(per_channel))
        peaks[condition] = (group.ch_names[idx], float(per_channel[idx]))
    return peaks


def roi_band_values(group, stats_params, gain_normalized=False):
    """
    One number per subject, condition, ROI and band.

    ``{(condition, roi, band): array of shape (n_subjects,)}``, in ``group.subjects``
    order so a paired difference is matched by subject. Averaging over the ROI, the
    band and the active window collapses ~112k tested points down to a handful, which
    is the entire reason tier 1 has power that tier 2 does not.

    ``gain_normalized`` applies WHOLE-HEAD CENTERING: it subtracts ``global_gain`` per subject
    and condition, re-expressing every cell relative to that subject's whole-head average over
    the reference band. Since that offset is one scalar per subject x condition, constant across
    ROIs (and across bands unless ``gain_norm_band='matched'``), it SHIFTS every cell by the same
    amount and cannot change a difference between cells: within-condition ROI contrasts, and the
    between-condition differences of those contrasts, are preserved exactly. Between-condition
    contrasts at one ROI are NOT - they move by ``(g1 - g2)``. Secondary only; see ``global_gain``.
    """
    tmin, tmax = stats_params['active_window']
    ch_index = {ch: i for i, ch in enumerate(group.ch_names)}
    time_mask = (group.times >= tmin) & (group.times <= tmax)
    matched = stats_params.get('gain_norm_band') == 'matched'
    # one offset for every cell, or one per band when the reference band is matched
    gains = ({band: global_gain(group, stats_params, band) for band in stats_params['bands']}
             if gain_normalized and matched
             else {None: global_gain(group, stats_params)} if gain_normalized else {})

    values = {}
    for condition in group.events:
        for roi, channels in stats_params['rois'].items():
            picks = [ch_index[ch] for ch in channels]
            for band, (fmin, fmax) in stats_params['bands'].items():
                gain = gains.get(band if matched else None)
                offset = (np.array([gain[(s, condition)] for s in group.subjects])
                          if gain is not None else 0.0)
                freq_mask = (group.freqs >= fmin) & (group.freqs <= fmax)
                values[(condition, roi, band)] = np.array([
                    group.by_subject[s][condition]
                    .data[picks][:, freq_mask][:, :, time_mask].mean()
                    for s in group.subjects]) - offset
    return values


def _tier1_cells(stats_params):
    """The (roi, band) cells of one tier-1 test, in a fixed reported order."""
    return [(roi, band) for roi in stats_params['rois']
            for band in stats_params['bands']]


def run_roi_tests(group, stats_params=None, verbose=True,
                  gain_normalized=False):
    """
    Tier 1: the confirmatory tests, on the configured ROI x band cells.

    Each test is one exact paired sign-flip permutation t over the ROI x band cells,
    tmax-corrected within the test. A test against ``None`` is the one-sample "is there
    any ERD" question; a pair is the paired difference ``cond1 - cond2``.

    Holm is then applied across the whole family, using each test's smallest
    tmax-corrected p as that test's p. Both the within-test and the across-family
    numbers are reported, because they answer different questions: "does this contrast
    show anything" versus "does anything in this study show anything".

    ``gain_normalized`` runs the same tests on whole-head-centred values: a DECLARED SECONDARY
    analysis with a different estimand, never the verdict - see ``global_gain``.
    """
    stats_params = stats_params or default_stats_params()
    values = roi_band_values(group, stats_params, gain_normalized=gain_normalized)
    cells = _tier1_cells(stats_params)

    tests = [(c, None) for c in stats_params['zero_conditions']]
    tests += [tuple(pair) for pair in stats_params['contrasts']]

    results = []
    for cond1, cond2 in tests:
        X = np.column_stack([
            values[(cond1, roi, band)] if cond2 is None
            else values[(cond1, roi, band)] - values[(cond2, roi, band)]
            for roi, band in cells])
        out = exact_sign_flip_test(X, stats_params['roi_n_permutations'])
        results.append({
            'contrast': cond1 if cond2 is None else f'{cond1} - {cond2}',
            'cond1': cond1, 'cond2': cond2,
            'kind': 'vs zero' if cond2 is None else 'paired difference',
            'gain_normalized': bool(gain_normalized),
            'n_permutations': int(out.n_permutations), 'exact': bool(out.exact),
            'cells': [{'roi': roi, 'band': band,
                       'mean': float(X[:, i].mean()), 'dz': float(out.dz[i]),
                       't': float(out.t[i]), 'p_raw': float(out.p_raw[i]),
                       'p_tmax': float(out.p_tmax[i])}
                      for i, (roi, band) in enumerate(cells)],
            'p_test': float(out.p_tmax.min()),
        })

    apply_family_corrections(results)

    if verbose:
        _print_roi_tests(results, group, stats_params, gain_normalized)
    return results


def _print_roi_tests(results, group, stats_params, gain_normalized=False):
    """The tier-1 table, plus the caveats that belong beside the numbers."""
    alpha = stats_params['alpha']
    n_subjects = len(group.subjects)
    exact = all(r['exact'] for r in results)
    n_perm = results[0]['n_permutations'] if results else 0

    print(f"\n{'=' * 78}")
    tag = '  [SECONDARY: whole-head broadband centering]' if gain_normalized else ''
    print(f"TIER 1 - a-priori ROI x band, paired sign-flip permutation t  "
          f"(N = {n_subjects}){tag}")
    print(f"{'=' * 78}")
    print(f"  {'EXACT' if exact else 'sampled'} test over {n_perm} sign flips; "
          f"smallest attainable two-tailed p = "
          f"{two_tailed_p_floor(n_subjects) if exact else 2 / n_perm:.4f}")
    print(f"  within a test: tmax across {len(_tier1_cells(stats_params))} ROI x band "
          f"cells.  across the {len(results)} tests: Holm.")
    bands = ', '.join(f'{name} {lo}-{hi} Hz'
                      for name, (lo, hi) in stats_params['bands'].items())
    print(f"  window {stats_params['active_window'][0]}-"
          f"{stats_params['active_window'][1]} s;  bands: {bands}")
    # _gain_band, not a direct unpack: 'matched' is a sentinel, not a pair
    lo, hi = _reference_band_span(stats_params)
    peaks = ',  '.join(f'{c} -> {ch} {v:+.3f}'
                       for c, (ch, v) in peak_desync_channels(group, stats_params).items())
    print(f"  strongest desync ({lo}-{hi} Hz):  {peaks}")
    print("  (RightHand -> C3 and LeftHand -> C4 is the end-to-end sanity check)")

    for row in results:
        verdict = 'SIGNIFICANT' if row['p_holm'] < alpha else 'n.s.'
        carrier = carrying_cell(row)
        print(f"\n  {row['contrast']}   [{row['kind']}]")
        dissent = (' [BH dissents]'
                   if (row['p_bh'] < alpha) != (row['p_holm'] < alpha)
                   else '')
        print(f"    test p = {row['p_test']:.4f} (tmax)   "
              f"Holm p = {row['p_holm']:.4f}   BH q = {row['p_bh']:.4f}"
              f"{dissent}   -> {verdict} at alpha={alpha}")
        # With a dozen cells the p-value alone says nothing about WHERE the test fired.
        print(f"    carried by: {carrier['roi']} {carrier['band']} "
              f"(mean {carrier['mean']:+.3f}, dz {carrier['dz']:+.2f})")
        print(f"    {'roi':<10}{'band':<7}{'mean':>9}{'dz':>8}{'t':>8}"
              f"{'p_raw':>9}{'p_tmax':>9}")
        for cell in row['cells']:
            star = ' *' if cell['p_tmax'] < alpha else '  '
            print(f"    {cell['roi']:<10}{cell['band']:<7}{cell['mean']:>9.3f}"
                  f"{cell['dz']:>8.2f}{cell['t']:>8.2f}"
                  f"{cell['p_raw']:>9.4f}{cell['p_tmax']:>9.4f}{star}")
        if row['cond2'] == 'FixatedRest':
            print("    NOTE: both sides are already baselined to fixation, so this is "
                  "NOT raw ERD -\n"
                  "          it is what is left after removing whatever the cue evokes "
                  "in every\n          condition alike.")
            if carrier['roi'].startswith('par_'):
                print("    CAVEAT: this result is carried by a POSTERIOR cell, and the "
                      "tier-2 cluster for\n"
                      "          this contrast is a posterior-rim effect (P/PO/O, "
                      "excluding the medial\n"
                      "          sensorimotor strip). FixatedRest desynchronises most "
                      "strongly at PO4\n"
                      "          while MiddleHand does so centrally, so a "
                      "fixation/visual-attention\n"
                      "          difference is the competing explanation and is not "
                      "excluded here.")
    print(f"\n  ('*' = p_tmax < {alpha} within its own test; the Holm column is what "
          f"survives the whole family)")


def carrying_cell(row):
    """The ROI x band cell whose ``p_tmax`` is the test's ``p_test``."""
    return min(row['cells'], key=lambda cell: cell['p_tmax'])


#%%
# ============================================================
# Tier 2 - cluster-based permutation
# ============================================================


def _eeg_info_for_adjacency(info):
    """
    A plain EEG ``Info`` carrying the same sensor positions.

    ``find_ch_adjacency`` only understands ``ch_type='eeg'``, but these TFRs are
    CSD-transformed (channel type 'csd', unit V/m^2) and ``set_channel_types`` refuses
    to convert them ("Channel ... has unknown unit (117)"). Rebuilding the Info is the
    way to get the neighbour graph - and the same trick is what lets ``plot_topomap``
    draw these channels.
    """
    eeg_info = mne.create_info(list(info['ch_names']), info['sfreq'], ch_types='eeg')
    for src, dst in zip(info['chs'], eeg_info['chs']):
        dst['loc'] = src['loc'].copy()
    return eeg_info



def _cluster_seed(stats_params, label, gain_normalized=False):
    """
    A stable per-test seed for tier 2.

    Derived from ``cluster_seed`` plus the test's own identity, so every test has its own
    reproducible stream AND adding a new variant leaves the existing tests' draws untouched -
    a single shared RNG would have re-ordered them.
    """
    base = int(stats_params.get('cluster_seed', 0))
    tag = f"{label}|{'gain' if gain_normalized else 'raw'}"
    return (base + zlib.crc32(tag.encode())) % (2 ** 31 - 1)


def run_cluster_test(group, cond1, cond2=None, stats_params=None, verbose=True,
                     gain_normalized=False):
    """
    Tier 2: one cluster-based permutation test over channels x freqs x times.

    ONE test over the whole space with an explicit 3-D adjacency, so the family-wise
    error rate is controlled across all three dimensions at once and clusters are free
    to extend across neighbouring electrodes. This is the shape that matters: an
    earlier version of this test (a) ran an independent test per channel and reported
    every p < 0.05 with no correction across channels, and (b) flattened freq x time
    into a 1-D vector, which with ``adjacency=None`` makes MNE infer a 1-D lattice -
    destroying frequency adjacency and making the last time bin of one frequency row a
    neighbour of the first bin of the next. A single broad ERD blob was therefore
    shredded into one thin sliver per frequency row, each reported as its own cluster.

    ``cond2=None`` tests ``cond1`` against zero. ``gain_normalized`` applies WHOLE-HEAD
    CENTERING first - subtracting each subject's whole-head scalar per condition, or the
    band-matched offset when ``gain_norm_band='matched'`` - as a DECLARED SECONDARY analysis. It
    asks whether a cluster was ranking that term rather than a topography; it does not establish
    that the term is nuisance, and a p-value that moves under it is sensitivity to the chosen
    reference, not evidence about which reference is right.
    """
    stats_params = stats_params or default_stats_params()
    n_subjects = len(group.subjects)
    fmin, fmax = stats_params['cluster_freq_range']
    tmin, tmax = stats_params['active_window']

    freq_mask = (group.freqs >= fmin) & (group.freqs <= fmax)
    in_window = np.where((group.times >= tmin) & (group.times <= tmax))[0]
    dt = float(np.median(np.diff(group.times)))
    stride = max(1, int(round(stats_params['cluster_time_step'] / dt)))
    time_idx = in_window[::stride]

    freqs_sel, times_sel = group.freqs[freq_mask], group.times[time_idx]
    n_freqs, n_times = len(freqs_sel), len(times_sel)
    n_channels = len(group.ch_names)
    label = cond1 if cond2 is None else f'{cond1} - {cond2}'

    # Paired within-subject difference -> (n_subj, n_freqs, n_times, n_channels).
    # by_subject keys the lookup by subject code, so the pairing cannot silently drift
    # the way indexing two parallel lists by position could.
    # A contrast is linear, so the gain scalars need no copy of the data:
    # (d1 - g1) - (d2 - g2) == (d1 - d2) - (g1 - g2).
    if gain_normalized and stats_params.get('gain_norm_band') == 'matched':
        # Tier 2 tests a freq x time x channel volume, so a band-matched offset is not one
        # scalar: each frequency takes the offset of the band it belongs to. Frequencies in no
        # configured band keep the broadband offset, so nothing is silently left uncentred.
        gain = None
        band_of = np.full(len(freqs_sel), None, dtype=object)
        for band, (blo, bhi) in stats_params['bands'].items():
            band_of[(freqs_sel >= blo) & (freqs_sel <= bhi)] = band
        band_gains = {band: global_gain(group, stats_params, band)
                      for band in stats_params['bands']}
        broadband = global_gain(group, dict(stats_params, gain_norm_band=(freqs_sel.min(),
                                                                         freqs_sel.max())))
        matched_offset = lambda subject, condition: np.array(
            [(band_gains[b][(subject, condition)] if b is not None
              else broadband[(subject, condition)]) for b in band_of])[:, None, None]
    else:
        matched_offset = None
        gain = global_gain(group, stats_params) if gain_normalized else None
    data = np.zeros((n_subjects, n_freqs, n_times, n_channels))
    for i, subject in enumerate(group.subjects):
        d1 = group.by_subject[subject][cond1].data[:, freq_mask, :][:, :, time_idx]
        # data is (channels, freqs, times); a matched offset varies along freqs, so it is
        # broadcast as (freqs, 1, 1) against the transposed view below
        if cond2 is None:
            if matched_offset is not None:
                diff = d1 - matched_offset(subject, cond1).transpose(1, 0, 2)
            else:
                diff = d1 if gain is None else d1 - gain[(subject, cond1)]
        else:
            d2 = group.by_subject[subject][cond2].data[:, freq_mask, :][:, :, time_idx]
            diff = d1 - d2
            if matched_offset is not None:
                diff = diff - (matched_offset(subject, cond1)
                               - matched_offset(subject, cond2)).transpose(1, 0, 2)
            elif gain is not None:
                diff = diff - (gain[(subject, cond1)] - gain[(subject, cond2)])
        data[i] = diff.transpose(1, 2, 0)

    df = n_subjects - 1
    threshold = t_dist.ppf(1 - stats_params['cluster_p_threshold'] / 2, df)
    n_perm = stats_params['cluster_n_permutations']
    n_exact = 2 ** n_subjects

    if verbose:
        print(f"\n{'=' * 78}\n{label}{'  [SECONDARY: whole-head centering]' if gain_normalized else ''}\n{'=' * 78}")
        print(f"  {n_freqs} freqs ({freqs_sel[0]:.0f}-{freqs_sel[-1]:.0f} Hz) x "
              f"{n_times} times ({times_sel[0]:.2f}-{times_sel[-1]:.2f} s @ "
              f"{stride * dt * 1000:.0f} ms) x {n_channels} ch"
              f"  ->  {n_freqs * n_times * n_channels} points in one family")
        print(f"  cluster-forming threshold t = {threshold:.3f} "
              f"(two-tailed p<{stats_params['cluster_p_threshold']}, df={df})")
        if n_exact <= n_perm:
            print(f"  only 2^{n_subjects} = {n_exact} sign flips exist -> EXACT test "
                  f"(n_permutations={n_perm} is never reached); smallest attainable "
                  f"two-tailed p = {two_tailed_p_floor(n_subjects):.4f}")

    # SEEDED. Tier 2 SAMPLES its sign flips (n_permutations < 2**N here), so without a seed
    # MNE draws from the global RNG and the same data gives different p-values run to run -
    # which it did: every tier-2 p reported before this line existed is unreproducible. The
    # seed is derived from the contrast and the variant, so each test has its own stable
    # stream and adding a variant cannot disturb the draws of the tests already run.
    seed = _cluster_seed(stats_params, label, gain_normalized)
    T_obs, clusters, cluster_p, _ = permutation_cluster_1samp_test(
        data, adjacency=_tfr_adjacency(group, n_freqs, n_times),
        threshold=threshold, tail=stats_params['cluster_tail'],
        n_permutations=n_perm, out_type='mask', n_jobs=stats_params['n_jobs'],
        seed=seed, verbose=False)

    found = []
    for mask, p_value in zip(clusters, cluster_p):
        f_i, t_i, c_i = np.where(mask)
        found.append({
            'mask': mask, 'p_value': float(p_value), 'size': int(mask.sum()),
            'freq_range': (float(freqs_sel[f_i.min()]), float(freqs_sel[f_i.max()])),
            'time_range': (float(times_sel[t_i.min()]), float(times_sel[t_i.max()])),
            'channels': sorted({group.ch_names[k] for k in c_i}),
            'mean_T': float(T_obs[mask].mean()),
        })
    significant = sorted([c for c in found if c['p_value'] < stats_params['alpha']],
                         key=lambda c: c['p_value'])

    result = {
        'contrast': label, 'cond1': cond1, 'cond2': cond2,
        'gain_normalized': bool(gain_normalized),
        'T_obs': T_obs, 'clusters': found, 'sig_clusters': significant,
        'freqs': freqs_sel, 'times': times_sel, 'ch_names': list(group.ch_names),
        'info': group.info, 'threshold': float(threshold),
        'n_permutations': int(min(n_perm, n_exact)), 'exact': n_exact <= n_perm,
        'p_test': float(min(cluster_p)) if len(cluster_p) else 1.0,
    }
    if verbose:
        _print_cluster_result(result, stats_params)
    return result


def _tfr_adjacency(group, n_freqs, n_times):
    """
    Neighbour graph over freq x time x channel, in the order the data's axes are in.

    The channel order is asserted against the data rather than trusted: a permuted
    list would scramble the neighbour graph silently instead of raising, and every
    cluster after that would be an artefact of the wrong topography.
    """
    ch_adjacency, names = find_ch_adjacency(_eeg_info_for_adjacency(group.info),
                                            ch_type='eeg')
    if list(names) != list(group.ch_names):
        raise ValueError("adjacency channel order does not match the data; the "
                         "neighbour graph would be built on the wrong topography.")
    return combine_adjacency(n_freqs, n_times, ch_adjacency)


def _print_cluster_result(result, stats_params):
    """The cluster table, and the inference the table does NOT license."""
    alpha = stats_params['alpha']
    print(f"  clusters found: {len(result['clusters'])}   "
          f"significant (p<{alpha}): {len(result['sig_clusters'])}")
    for cluster in result['sig_clusters']:
        print(f"    p={cluster['p_value']:.4f}  {cluster['size']:6d} bins  "
              f"{cluster['freq_range'][0]:.0f}-{cluster['freq_range'][1]:.0f} Hz  "
              f"{cluster['time_range'][0]:.2f}-{cluster['time_range'][1]:.2f} s  "
              f"mean T={cluster['mean_T']:+.2f}")
        print(f"      {len(cluster['channels'])} channels: "
              f"{', '.join(cluster['channels'])}")
    if result['sig_clusters']:
        print("  READ THIS AS: the conditions differ. NOT that they differ AT these\n"
              "  channels/times/frequencies - cluster extent is not a confidence\n"
              "  interval on the effect's location (Sassenhagen & Draschkow 2019).")
    if result['cond2'] == 'FixatedRest':
        print("  NOTE: both sides are already baselined to fixation, so this is not raw\n"
              "  ERD - it is what is left after removing the cue response common to all.")


def run_cluster_tests(group, stats_params=None, verbose=True, gain_normalized=False):
    """Every contrast in ``cluster_contrasts``, Holm-corrected across the family."""
    stats_params = stats_params or default_stats_params()
    results = []
    for cond1, cond2 in stats_params['cluster_contrasts']:
        results.append(run_cluster_test(group, cond1, cond2, stats_params, verbose,
                                        gain_normalized=gain_normalized))
    apply_family_corrections(results, len(stats_params['cluster_contrasts']))
    return results


#%%
# ============================================================
# Figures
# ============================================================


def save_roi_figure(group, stats_params, out_dir, paths=None):
    """
    Tier-1 values per condition: one panel per band, ROI on x, one line per subject.

    Individual subjects are drawn rather than only the mean, because whether an effect is
    carried by the whole cohort or by two subjects is the single most useful thing a
    reader can see, and no summary statistic shows it.

    Panel width scales with the ROI count and the labels are rotated: six ROIs with names
    as long as 'par_right' collide on a fixed-width axis.
    """
    values = roi_band_values(group, stats_params)
    rois = list(stats_params['rois'])
    bands = list(stats_params['bands'])
    conditions = group.events

    panel_width = max(3.1, 0.55 * len(rois) + 1.0)
    fig, axes = plt.subplots(len(bands), len(conditions),
                             figsize=(panel_width * len(conditions), 3.4 * len(bands)),
                             sharey='row')
    axes = np.atleast_2d(axes)
    x = np.arange(len(rois))
    for row, band in enumerate(bands):
        for col, condition in enumerate(conditions):
            ax = axes[row, col]
            block = np.column_stack([values[(condition, roi, band)] for roi in rois])
            ax.axhline(0, color='0.6', linewidth=0.8, zorder=1)
            ax.plot(x, block.T, color='0.7', linewidth=0.8, marker='o',
                    markersize=3, zorder=2)
            ax.plot(x, block.mean(axis=0), color='crimson', linewidth=2.2,
                    marker='o', markersize=6, zorder=3)
            ax.set_xticks(x)
            ax.set_xticklabels(rois, rotation=45, ha='right', fontsize=8)
            if row == 0:
                ax.set_title(condition, fontsize=12, fontweight='bold')
            if col == 0:
                ax.set_ylabel(f'{band}\n{stats_params["bands"][band]} Hz',
                              fontsize=11, fontweight='bold')
    tmin, tmax = stats_params['active_window']
    fig.suptitle(f'Tier 1 values per subject (N={len(group.subjects)}), '
                 f'{tmin}-{tmax} s — grey = subject, red = mean',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    path = _savefig(fig, out_dir / 'roi_values.png', paths, stats_params)
    plt.close(fig)
    return path



def _tier1_cells_frame(summary, gain_normalized=False):
    """
    Tier-1 cells as a tidy frame: one row per contrast x ROI x band.

    Reads the summary JSON rather than recomputing anything - the statistics are already done,
    and a figure that re-derived them could disagree with the file a manuscript quotes.
    """
    key = 'tier1_gain_normalized' if gain_normalized else 'tier1'
    rows = []
    for entry in summary.get(key) or []:
        for cell in entry.get('cells') or []:
            rows.append({'contrast': entry['contrast'], 'kind': entry.get('kind', ''),
                         'roi': cell['roi'], 'band': cell['band'],
                         'mean': cell['mean'], 'dz': cell['dz'], 't': cell['t'],
                         'p_raw': cell['p_raw'], 'p_tmax': cell['p_tmax']})
    return pd.DataFrame(rows)


def save_tier1_effect_map(summary, out_dir, stats_params, paths=None, alpha=0.05,
                          gain_normalized=False):
    """
    The tier-1 effect sizes as a map: ROI x band, per condition and per contrast.

    WHY THIS AND NOT MORE CLUSTER FIGURES. A cluster test here licenses "these conditions
    differ", not "they differ HERE": every significant cluster in this cohort spans 8-32 Hz,
    0.5-3.5 s and most of the montage, so its extent carries no localisation. Tier 1 does carry
    it - the ROIs are a priori - and its per-cell effect sizes were computed, written to
    tfr_stats_summary.json, and then shown nowhere. This is that read-out.

    SIGNIFICANCE IS MARKED FROM p_tmax, NOT p_raw. p_tmax is corrected across the ROI x band
    family; marking p_raw would roughly double the number of starred cells and would be the
    multiple-comparisons error the tmax correction exists to prevent.

    NON-SIGNIFICANT CELLS ARE STILL DRAWN. RightHand's right-ROI Mu cell being unmarked is part
    of the lateralisation claim, not an absence to tidy away: the claim is that the effect is
    contralateral, and that requires the ipsilateral cell to be visibly weak.

    Writes the figure and a CSV of the same numbers beside it.
    """
    frame = _tier1_cells_frame(summary, gain_normalized)
    if frame.empty:
        print('  !! no tier-1 cells in the summary; nothing to map')
        return None

    rois = list(stats_params['rois'])
    bands = list(stats_params['bands'])
    zero = [c for c in frame[frame.kind == 'vs zero'].contrast.unique()]
    diffs = [c for c in frame.contrast.unique() if c not in zero]
    groups = [(zero, 'conditions vs 0'), (diffs, 'contrasts')]
    vmax = float(np.nanmax(np.abs(frame.dz))) or 1.0

    n_cols = max(len(zero), len(diffs))
    fig, axes = plt.subplots(len(groups), 1,
                             figsize=(1.55 * n_cols * len(bands) + 3.0, 2.2 * len(rois) + 1.6),
                             squeeze=False)
    for row, (contrasts, label) in enumerate(groups):
        ax = axes[row][0]
        if not contrasts:
            ax.axis('off')
            continue
        columns = [(c, b) for c in contrasts for b in bands]
        grid = np.full((len(rois), len(columns)), np.nan)
        marks = np.zeros_like(grid, dtype=bool)
        for j, (contrast, band) in enumerate(columns):
            for i, roi in enumerate(rois):
                cell = frame[(frame.contrast == contrast) & (frame.roi == roi)
                             & (frame.band == band)]
                if len(cell):
                    grid[i, j] = float(cell.dz.iloc[0])
                    marks[i, j] = float(cell.p_tmax.iloc[0]) < alpha

        im = ax.imshow(grid, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
        for i in range(len(rois)):
            for j in range(len(columns)):
                if np.isnan(grid[i, j]):
                    continue
                star = ' *' if marks[i, j] else ''
                ax.text(j, i, f'{grid[i, j]:.2f}{star}', ha='center', va='center', fontsize=8,
                        fontweight='bold' if marks[i, j] else 'normal',
                        color='white' if abs(grid[i, j]) > 0.6 * vmax else 'black')
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels([f'{c}\n{b}' for c, b in columns], fontsize=8)
        ax.set_yticks(range(len(rois)))
        ax.set_yticklabels(rois, fontsize=9)
        for j in range(len(bands), len(columns), len(bands)):
            ax.axvline(j - 0.5, color='0.25', linewidth=1.2)
        ax.set_title(f"Tier 1 effect size (Cohen's dz) - {label};  "
                     f"* = p_tmax < {alpha}, corrected across the ROI x band family",
                     fontsize=11, fontweight='bold')
        fig.colorbar(im, ax=ax, shrink=0.85, label='dz')

    suffix = ' [gain-normalized]' if gain_normalized else ''
    fig.suptitle(f"A-priori ROI x band effects (N={summary.get('n_subjects')}){suffix}\n"
                 f"negative dz = desynchronisation; unmarked cells are shown on purpose - a "
                 f"weak ipsilateral cell is part of a lateralisation claim",
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    stem = 'tier1_effect_map' + ('_gain_normalized' if gain_normalized else '')
    path = _savefig(fig, out_dir / f'{stem}.png', paths, stats_params)
    plt.close(fig)
    frame.to_csv(out_dir / f'{stem}.csv', index=False)
    print(f"  saved {out_dir / f'{stem}.csv'}")
    return path


def cohort_interpolation_counts(paths=None, subjects=None):
    """
    How often each channel was interpolated across the cohort, from the pipeline's own records.

    Reads ``Cache/<subject>_channels.json``, which prepare_subject_continuous writes, so this
    describes what actually happened rather than what a config asked for. Returns
    ``(fractions, n_subjects)``.
    """
    from .tfr_batch import _cache_paths, list_subjects

    paths = paths or project_paths()
    subjects = subjects or list_subjects(paths)
    counts, seen = Counter(), 0
    for subject in subjects:
        path = _cache_paths(subject, paths).channels
        if not path.exists():
            continue
        seen += 1
        counts.update(json.loads(path.read_text()).get('final_bads') or [])
    return ({channel: n / seen for channel, n in counts.items()} if seen else {}), seen


def save_interpolation_overlay(result, out_dir, stats_params, paths=None):
    """
    Does a cluster sit where the data was reconstructed?

    Interpolation is a channel whose signal was rebuilt from its neighbours, so a cluster
    concentrated on often-interpolated channels would be a result about the interpolation as
    much as about the brain. This puts the two maps side by side and correlates them.

    Expected here: interpolation is sparse and peripheral (31 channels over 20 subjects, mean
    1.6 each, peaking near TP10/FT10) while the effects are central, so a near-zero correlation
    is the outcome that retires the question. A clearly positive one calls for a sensitivity
    analysis with those channels dropped.
    """
    from scipy.stats import spearmanr

    info = _eeg_info_for_adjacency(result['info'])
    T_obs, ch_names = result['T_obs'], result['ch_names']
    combined = np.zeros(T_obs.shape, dtype=bool)
    for cluster in result['sig_clusters']:
        combined |= cluster['mask']
    involvement = combined.sum(axis=(0, 1)) / (T_obs.shape[0] * T_obs.shape[1])

    fractions, n_subjects = cohort_interpolation_counts(paths)
    interpolated = np.array([fractions.get(name, 0.0) for name in ch_names])
    rho, p_value = spearmanr(involvement, interpolated)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    im, _ = mne.viz.plot_topomap(involvement, info, axes=axes[0], show=False, cmap='hot',
                                 vlim=(0, max(float(involvement.max()), 0.01)))
    axes[0].set_title('Cluster involvement\n(fraction of this channel\'s TF bins)', fontsize=10)
    fig.colorbar(im, ax=axes[0], shrink=0.8)

    im, _ = mne.viz.plot_topomap(interpolated, info, axes=axes[1], show=False, cmap='Reds',
                                 vlim=(0, max(float(interpolated.max()), 0.01)))
    axes[1].set_title(f'Interpolation frequency\n(fraction of {n_subjects} subjects)',
                      fontsize=10)
    fig.colorbar(im, ax=axes[1], shrink=0.8)

    axes[2].scatter(interpolated, involvement, s=22, color='steelblue')
    for name, x, y in zip(ch_names, interpolated, involvement):
        if x > 0.15 or y > np.percentile(involvement, 97):
            axes[2].annotate(name, (x, y), fontsize=7, xytext=(3, 3),
                             textcoords='offset points')
    axes[2].set_xlabel('fraction of subjects interpolated')
    axes[2].set_ylabel('cluster involvement')
    axes[2].set_title(f'Spearman rho = {rho:+.2f} (p = {p_value:.3f})', fontsize=10)
    axes[2].grid(alpha=.3)

    slug = result['contrast'].replace(' - ', '_minus_').replace(' ', '')
    fig.suptitle(f"{result['contrast']} - are the clusters where the data was reconstructed?",
                 fontsize=12, fontweight='bold')
    fig.tight_layout()
    path = _savefig(fig, out_dir / f'{slug}_interpolation.png', paths, stats_params)
    plt.close(fig)
    return path, float(rho), float(p_value)



def interpolation_overlay_from_summary(summary, out_dir, stats_params, paths=None,
                                       gain_normalized=False):
    """
    Do the significant clusters sit on the channels that were interpolated?

    Interpolation rebuilds a channel from its neighbours, so a cluster concentrated on
    often-interpolated channels would be a result about the reconstruction as much as about the
    brain. This is the check nothing else in the stack performs.

    RESOLUTION, STATED HONESTLY. The cluster MASKS are not persisted - only each cluster's
    channel list is - so involvement here is "in how many of this contrast's significant
    clusters does the channel appear", not the finer per-channel fraction of TF bins that
    ``save_cluster_figures`` draws from the in-memory masks. That is enough to answer the
    question being asked (are the clusters where the data was reconstructed?) and it needs no
    16-minute re-run of the cluster test.

    Returns ``[(contrast, path, rho, p_value), ...]``.
    """
    from scipy.stats import spearmanr
    from .preprocessing import load_montage

    paths = paths or project_paths()
    key = 'tier2_gain_normalized' if gain_normalized else 'tier2'
    fractions, n_subjects = cohort_interpolation_counts(paths)
    if not fractions:
        print('  !! no per-subject channel records found; skipping the interpolation overlay')
        return []

    montage = load_montage(paths.root)
    info = mne.create_info(list(montage.ch_names), 500., 'eeg')
    info.set_montage(montage)
    info = mne.pick_info(info, mne.pick_types(info, eeg=True, exclude=['FCz']))
    ch_names = list(info['ch_names'])
    interpolated = np.array([fractions.get(name, 0.0) for name in ch_names])

    written = []
    for entry in summary.get(key) or []:
        clusters = entry.get('sig_clusters') or []
        if not clusters:
            continue
        involvement = np.array([
            sum(name in (cluster.get('channels') or []) for cluster in clusters) / len(clusters)
            for name in ch_names])
        rho, p_value = spearmanr(involvement, interpolated)

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        im, _ = mne.viz.plot_topomap(involvement, info, axes=axes[0], show=False, cmap='hot',
                                     vlim=(0, 1))
        axes[0].set_title(f"Cluster involvement\n(share of this contrast's "
                          f"{len(clusters)} significant cluster(s))", fontsize=10)
        fig.colorbar(im, ax=axes[0], shrink=0.8)

        im, _ = mne.viz.plot_topomap(interpolated, info, axes=axes[1], show=False, cmap='Reds',
                                     vlim=(0, max(float(interpolated.max()), 0.01)))
        axes[1].set_title(f'Interpolation frequency\n(fraction of {n_subjects} subjects)',
                          fontsize=10)
        fig.colorbar(im, ax=axes[1], shrink=0.8)

        axes[2].scatter(interpolated, involvement, s=24, color='steelblue')
        for name, x, y in zip(ch_names, interpolated, involvement):
            if x > 0.15:
                axes[2].annotate(name, (x, y), fontsize=7, xytext=(3, 3),
                                 textcoords='offset points')
        axes[2].set_xlabel('fraction of subjects interpolated')
        axes[2].set_ylabel('cluster involvement')
        axes[2].set_title(f'Spearman rho = {rho:+.2f} (p = {p_value:.3f})', fontsize=10)
        axes[2].grid(alpha=.3)

        slug = entry['contrast'].replace(' - ', '_minus_').replace(' ', '')
        fig.suptitle(f"{entry['contrast']} - are the clusters where the data was "
                     f"reconstructed?", fontsize=12, fontweight='bold')
        fig.tight_layout()
        path = _savefig(fig, out_dir / f'{slug}_interpolation.png', paths, stats_params)
        plt.close(fig)
        written.append((entry['contrast'], path, float(rho), float(p_value)))
    return written


def save_cluster_figures(result, out_dir, stats_params, paths=None):
    """
    Two views of one cluster test, both explicitly descriptive.

    An earlier version had a 'mean T per channel' panel that averaged t over every
    freq x time bin, the large majority of which carry no effect, so it diluted a real
    effect toward zero. It is not a valid summary statistic and is not here. What
    remains describes where the significant clusters fell and how strong the effect is
    inside them - useful for reading the result, never a claim about localisation.
    """
    info = _eeg_info_for_adjacency(result['info'])
    T_obs, ch_names = result['T_obs'], result['ch_names']
    n_bins = T_obs.shape[0] * T_obs.shape[1]
    slug = result['contrast'].replace(' - ', '_minus_').replace(' ', '')

    combined = np.zeros(T_obs.shape, dtype=bool)
    for cluster in result['sig_clusters']:
        combined |= cluster['mask']

    extent_frac = combined.sum(axis=(0, 1)) / n_bins
    mean_T = np.array([T_obs[:, :, c][combined[:, :, c]].mean()
                       if combined[:, :, c].any() else 0.0
                       for c in range(len(ch_names))])

    paths_out = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im, _ = mne.viz.plot_topomap(extent_frac, info, axes=axes[0], show=False,
                                 cmap='hot', vlim=(0, max(float(extent_frac.max()), 0.01)))
    axes[0].set_title('Where the significant bins fell\n(fraction of this channel\'s '
                      'TF bins)', fontsize=10)
    fig.colorbar(im, ax=axes[0], shrink=0.8, label='fraction')

    vmax = max(float(np.abs(mean_T).max()), 1.0)
    im, _ = mne.viz.plot_topomap(mean_T, info, axes=axes[1], show=False,
                                 cmap='RdBu_r', vlim=(-vmax, vmax))
    axes[1].set_title('Mean T inside significant clusters', fontsize=10)
    fig.colorbar(im, ax=axes[1], shrink=0.8, label='T')

    fig.suptitle(f"{result['contrast']} — {len(result['sig_clusters'])} significant "
                 f"cluster(s)\nDESCRIPTIVE ONLY: a cluster shows the conditions differ, "
                 f"not that they differ HERE",
                 fontsize=12, fontweight='bold')
    fig.tight_layout()
    paths_out.append(_savefig(fig, out_dir / f'{slug}_topo.png', paths, stats_params))
    plt.close(fig)

    channels = [ch for ch in stats_params['tf_channels'] if ch in ch_names]
    if channels:
        freqs, times = result['freqs'], result['times']
        extent = [times[0], times[-1], freqs[0], freqs[-1]]
        fig, axes = plt.subplots(1, len(channels), figsize=(4.6 * len(channels), 4),
                                 squeeze=False)
        for ax, ch in zip(axes[0], channels):
            idx = ch_names.index(ch)
            T_map = T_obs[:, :, idx]
            vmax = max(float(np.abs(T_map).max()), 1.0)
            ax.imshow(T_map, aspect='auto', origin='lower', extent=extent,
                      cmap='RdBu_r', vmin=-vmax, vmax=vmax, alpha=0.35)
            mask = combined[:, :, idx]
            if mask.any():
                ax.imshow(np.where(mask, T_map, np.nan), aspect='auto', origin='lower',
                          extent=extent, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
                ax.set_title(f'{ch} — faded = all T, solid = inside a cluster')
            else:
                ax.set_title(f'{ch} — in no significant cluster')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Frequency (Hz)')
        fig.suptitle(f"{result['contrast']} — T-statistic per channel",
                     fontsize=13, fontweight='bold')
        fig.tight_layout()
        paths_out.append(_savefig(fig, out_dir / f'{slug}_tf.png', paths, stats_params))
        plt.close(fig)
    return paths_out


#%%
# ============================================================
# Driver
# ============================================================


def stats_dir(paths, subdir=None):
    """
    ``Figures/<label>/Group/Stats[/<subdir>]/``, created on demand.

    ``subdir`` keeps runs that differ only in ``stats_params`` apart. Everything here is named
    for its contrast, not for the window or the ROI set it was computed over, so two runs over
    different active windows would otherwise overwrite each other silently and leave a directory
    whose figures came from two different analyses.
    """
    out_dir = paths.figures / 'Group' / 'Stats'
    if subdir:
        out_dir = out_dir / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def tested_tree_params(paths):
    """
    The TFR params the tested tree was actually built with, read from its own
    ``tfr_run.json``.

    Not the notebook's ``TFR`` dict: stage 5 deliberately reads a different tree from
    the one the figures were last rendered into, so the in-memory dict can describe
    'percent' while the tests run on logratio. Taking the mode from the tree itself is
    the only way the summary cannot lie about what was tested.
    """
    run_path = paths.tfrs / 'tfr_run.json'
    if not run_path.exists():
        return None
    try:
        return json.loads(run_path.read_text()).get('tfr_params')
    except (OSError, ValueError):
        return None


def observed_tree_facts(group, paths):
    """
    What the TESTED DATA says about itself, plus whether ``tfr_run.json`` still describes
    it.

    ``tested_tree_params`` reads ``tfr_run.json``, whose docstring calls it "the only way
    the summary cannot lie about what was tested". It can: that file is written by ONE
    run and overwrites whatever was there, so it describes that run and not the tree. In
    the logratio tree it lists 12 subjects while 18 sit on disk, five of them among the
    ones stage 5 went on to test.

    So the subject list is checked against the subjects actually tested, and the CSD
    question is answered from the loaded data rather than from any sidecar.

    NOTE that ``params['PerformCsd'] == False`` is NOT a contradiction with CSD data and
    must never be flagged as one: that flag only controls CSD *inside EEG_Preprocessing*,
    and this pipeline deliberately leaves it off and applies CSD after ICA instead
    (tfr_batch.compute_subject_tfrs, and tfr_batch line ~629 which forces the flag off).
    """
    run_path = paths.tfrs / 'tfr_run.json'
    recorded = None
    if run_path.exists():
        try:
            recorded = json.loads(run_path.read_text())
        except (OSError, ValueError):
            recorded = None

    units = {int(ch['unit']) for ch in group.info['chs']}
    types = sorted(set(group.info.get_channel_types()))
    facts = {
        # 117 == FIFF_UNIT_V_M2, i.e. the data really is current source density.
        'channel_types': types,
        'channel_units': sorted(units),
        'is_csd': types == ['csd'],
        'recorded_params': jsonable((recorded or {}).get('params')),
        'recorded_subjects': list((recorded or {}).get('subjects') or []),
        'run_json_timestamp': (recorded or {}).get('timestamp'),
    }
    # Staleness is judged ONLY on subject coverage. PerformCsd is not evidence either
    # way - see the note above.
    missing = sorted(set(group.subjects) - set(facts['recorded_subjects']))
    facts['subjects_not_in_run_json'] = missing
    facts['run_json_is_stale'] = bool(missing)
    return facts


def _stats_provenance(group, stats_params, tfr_params, roi_results, cluster_results,
                      paths, roi_gain=None, cluster_gain=None):
    """
    What produced these numbers, written beside them.

    Records which TREE the tests ran on, because that is the one thing a reader cannot
    recover from the p-values and the one most likely to differ between runs: the
    logratio and percent trees hold the same subjects on the same grid and produce
    different statistics. ``observed_tree_facts`` adds what the data itself says, and
    flags a ``tfr_run.json`` that no longer describes the tree.
    """
    tested = tested_tree_params(paths)
    return {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'tfr_tree': str(paths.tfrs.relative_to(paths.root)),
        'label': paths.label,
        # From the tree on disk, NOT from the caller's dict - see tested_tree_params.
        'baseline_mode': (tested or {}).get('mode'),
        'tested_tree_params': jsonable(tested) if tested else None,
        # Read off the loaded data rather than any sidecar file.
        'observed': observed_tree_facts(group, paths),
        'n_subjects': len(group.subjects),
        'subjects': list(group.subjects),
        'conditions': list(group.events),
        'stats_params': jsonable(stats_params),
        # The caller's dict, kept separately and never conflated with the tested tree's:
        # it describes whichever tree the FIGURES were last rendered into.
        'notebook_tfr_params': jsonable(tfr_params) if tfr_params else None,
        'tier1': [dict(row) for row in roi_results],
        'tier2': [_cluster_row(row) for row in cluster_results],
        'tier1_gain_normalized': [dict(row) for row in (roi_gain or [])],
        'tier2_gain_normalized': [_cluster_row(row) for row in (cluster_gain or [])],
    }


def _cluster_row(row):
    """One tier-2 result, minus the arrays that do not belong in a JSON summary."""
    keep = {k: v for k, v in row.items()
            if k not in ('T_obs', 'clusters', 'sig_clusters', 'freqs', 'times',
                         'info', 'ch_names')}
    return keep | {'sig_clusters': [{k: v for k, v in c.items() if k != 'mask'}
                                    for c in row['sig_clusters']],
                   'n_clusters': len(row['clusters'])}


def run_tfr_stats(subjects=None, events=None, stats_params=None, tfr_params=None,
                  run_cluster=True, save_figs=True, batch_backend='Agg', paths=None,
                  out_subdir=None):
    """
    Stage 5 end to end: tier 1, then tier 2, then figures and provenance.

    Tier 1 runs first on purpose. It costs seconds and it is the sanity check: if
    lateralisation does not come out there, something upstream is wrong and the
    expensive cluster pass is not worth starting.

    A failing contrast is reported and skipped rather than aborting the run, and
    figures render on a non-interactive backend by default with the previous one
    restored - the same contract as ``tfr_group.run_tfr_group``.
    """
    paths = paths or project_paths()
    stats_params = stats_params or default_stats_params()
    group = load_group_tfrs(subjects, events=events, paths=paths)
    check_stats_params(stats_params, tfr_params=tfr_params, group=group)

    # State the baseline mode of the tree actually being tested, read from the tree
    # rather than from tfr_params - those describe whichever tree the FIGURES were last
    # rendered into, and stage 5 is normally pointed somewhere else on purpose.
    tested = tested_tree_params(paths) or {}
    print(f"\ntests run on : {paths.tfrs.relative_to(paths.root)}   "
          f"baseline mode: {tested.get('mode', 'unrecorded')!r}")
    if tfr_params and tested.get('mode') and tested['mode'] != tfr_params.get('mode'):
        print(f"  (the notebook's TFR dict says {tfr_params['mode']!r}; that is the "
              f"figure tree, not this one)")

    previous_backend = matplotlib.get_backend()
    switching = batch_backend is not None and \
        previous_backend.lower() != batch_backend.lower()
    if switching:
        plt.close('all')
        matplotlib.use(batch_backend, force=True)
        print(f"rendering figures on '{batch_backend}' "
              f"(restoring '{previous_backend}' afterwards)")

    out_dir = stats_dir(paths, out_subdir)
    cluster_results, failures = [], {}
    roi_gain, cluster_gain = [], []
    secondary = stats_params.get('gain_normalized_secondary', False)
    try:
        roi_results = run_roi_tests(group, stats_params)
        if save_figs:
            save_roi_figure(group, stats_params, out_dir, paths)

        # The declared secondary. Tier 1 costs seconds, so it always runs when asked;
        # tier 2 doubles the expensive half and is gated separately.
        if secondary:
            roi_gain = run_roi_tests(group, stats_params, gain_normalized=True)

        if run_cluster:
            for cond1, cond2 in stats_params['cluster_contrasts']:
                try:
                    result = run_cluster_test(group, cond1, cond2, stats_params)
                    cluster_results.append(result)
                    if save_figs:
                        save_cluster_figures(result, out_dir, stats_params, paths)
                except Exception as err:
                    label = f'{cond1} - {cond2}'
                    failures[label] = f'{type(err).__name__}: {err}'
                    print(f"  !! FAILED [{label}]: {failures[label]}")
                finally:
                    plt.close('all')
            if cluster_results:
                # m stays at the configured family size even when a contrast failed.
                apply_family_corrections(
                    cluster_results, len(stats_params['cluster_contrasts']))

            if secondary and stats_params.get('gain_normalized_cluster', False):
                for cond1, cond2 in stats_params['cluster_contrasts']:
                    try:
                        cluster_gain.append(run_cluster_test(
                            group, cond1, cond2, stats_params, gain_normalized=True))
                    except Exception as err:
                        label = f'{cond1} - {cond2} [whole-head centred]'
                        failures[label] = f'{type(err).__name__}: {err}'
                        print(f"  !! FAILED [{label}]: {failures[label]}")
                    finally:
                        plt.close('all')
                if cluster_gain:
                    apply_family_corrections(
                        cluster_gain, len(stats_params['cluster_contrasts']))
    finally:
        if switching:
            matplotlib.use(previous_backend, force=True)

    summary = _stats_provenance(group, stats_params, tfr_params, roi_results,
                                cluster_results, paths,
                                roi_gain=roi_gain, cluster_gain=cluster_gain)
    try:
        summary['baseline_diagnostics'] = jsonable(
            baseline_diagnostics(group, tfr_params or default_tfr_params(), stats_params))
    except Exception as err:
        failures['baseline diagnostics'] = f'{type(err).__name__}: {err}'
        print(f"  !! FAILED [baseline diagnostics]: {err}")
    summary['failures'] = failures
    summary_path = out_dir / 'tfr_stats_summary.json'
    summary_path.write_text(json.dumps(summary, indent=1))
    print(f"\n  saved {summary_path.relative_to(paths.root)}")

    # Read back out of the summary, deliberately: these describe the numbers just written,
    # so a figure and the file a manuscript quotes cannot drift apart.
    if save_figs:
        try:
            save_tier1_effect_map(summary, out_dir, stats_params, paths)
            if summary.get('tier1_gain_normalized'):
                save_tier1_effect_map(summary, out_dir, stats_params, paths,
                                      gain_normalized=True)
        except Exception as err:
            failures['tier-1 effect map'] = f'{type(err).__name__}: {err}'
            print(f"  !! FAILED [tier-1 effect map]: {err}")
        for result in cluster_results:
            if not result.get('sig_clusters'):
                continue
            try:
                _, rho, p_value = save_interpolation_overlay(result, out_dir, stats_params,
                                                             paths)
                print(f"  {result['contrast']}: cluster involvement vs interpolation "
                      f"frequency, Spearman rho = {rho:+.2f} (p = {p_value:.3f})")
            except Exception as err:
                failures[f"interpolation overlay [{result['contrast']}]"] = (
                    f'{type(err).__name__}: {err}')
                print(f"  !! FAILED [interpolation overlay]: {err}")

    _print_final_summary(roi_results, cluster_results, stats_params,
                         roi_gain=roi_gain, cluster_gain=cluster_gain)
    return {'group': group, 'tier1': roi_results, 'tier2': cluster_results,
            'tier1_gain_normalized': roi_gain,
            'tier2_gain_normalized': cluster_gain, 'summary': summary}

def _print_final_summary(roi_results, cluster_results, stats_params,
                         roi_gain=None, cluster_gain=None):
    """
    One table for the whole study, corrected within each tier.

    The verdict column reads ``p_holm`` and nothing else. ``p_bh`` is printed beside it so
    a correction-sensitive result announces itself here rather than being found later, and
    '+' marks every row where the two disagree - see ``bh_adjusted`` for why Holm decides.
    """
    alpha = stats_params['alpha']
    print(f"\n{'=' * 78}\nSTAGE 5 SUMMARY\n{'=' * 78}")
    dissent = _print_summary_block(roi_results, cluster_results, alpha)
    print("\nTier 1 is confirmatory; tier 2 is exploratory and its clusters describe "
          "THAT the\nconditions differ, never WHERE - which is why a tier-2 'sig (expl)' "
          "never\nconfirms a contrast that tier 1 left n.s.")
    print("Verdicts follow Holm; the BH column is reported only (see bh_adjusted).")
    if dissent:
        print(f"  '+' Holm and BH disagree on: {', '.join(dissent)}")

    if roi_gain or cluster_gain:
        # _gain_band, not a direct unpack: 'matched' is a sentinel, not a pair
        lo, hi = _reference_band_span(stats_params)
        print(f"\n{'-' * 78}")
        print("SECONDARY - whole-head level removed (a different question, not the verdict)")
        print(f"{'-' * 78}")
        print(f"Each subject's whole-head {lo}-{hi} Hz active-window mean is subtracted "
              f"per\ncondition first. That CHANGES THE ESTIMAND to band power relative "
              f"to the\nwhole-head average. What is removed is NOT a flat offset and NOT "
              f"an artefact -\nthe epochs are average-referenced and CSD-transformed, so "
              f"it is distributed\nphysiology. This removes signal; the primary above is "
              f"the headline.")
        _print_summary_block(roi_gain or [], cluster_gain or [], alpha)


def _print_summary_block(roi_results, cluster_results, alpha):
    """The two-tier table. Returns the contrasts where Holm and BH disagree."""
    print(f"{'tier':<7}{'contrast':<32}{'p (within)':>12}{'p (Holm)':>11}"
          f"{'q (BH)':>10}{'verdict':>13}")
    dissent = []
    for tier, rows, label in (('1', roi_results, 'significant'),
                              ('2', cluster_results, 'sig (expl)')):
        for row in rows:
            p_holm = row.get('p_holm', 1.0)
            p_bh = row.get('p_bh', float('nan'))
            verdict = label if p_holm < alpha else 'n.s.'
            mark = ' '
            if p_bh == p_bh and (p_bh < alpha) != (p_holm < alpha):
                mark = '+'
                dissent.append(f"tier {tier} {row['contrast']}")
            print(f"{tier:<7}{row['contrast']:<32}{row['p_test']:>12.4f}"
                  f"{p_holm:>11.4f}{p_bh:>9.4f}{mark}{verdict:>12}")
    return dissent