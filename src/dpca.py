#%%
"""
Demixed PCA (Kobak et al. 2016, eLife 5:e10989), implemented here rather than installed.

dPCA splits condition-averaged data into components that each carry variance from ONE
marginalization. For this project's design - one categorical condition (which limb) plus
time - that is the split the ERD figures cannot make: how much of the desynchronization
is CONDITION-INDEPENDENT ("I am imagining movement", shared by every limb) versus
CONDITION-DEPENDENT (what actually distinguishes MiddleHand / LeftHand / RightHand, and
so the only thing a decoder can key on).

Two things it gives us that PCA does not:

  * ``marginal_variance_ratio_`` - the headline number. A property of the DATA, not of
    the components: what fraction of the total variance lives in each marginalization.
    This is what answers the science question, and it is fixed before any component is
    computed.
  * ``D_`` - a decoder matrix, ``(n_components, n_features)``. Purely SPATIAL: it carries
    no time axis at all, which is what lets src/training.py fit it on one epoch length
    and apply it to another (see DemixedPCASpatialFilter there).

Unlike PCA the components are NOT orthogonal, and encoder (``F_``) and decoder (``D_``)
differ - dPCA is a reduced-rank regression, not an eigendecomposition.

WHY THIS IS NOT THE REFERENCE PACKAGE
Kobak's PyPI ``dPCA`` ships a Cython ``nan_shuffle.pyx`` that needs a compiler on
Windows, is unmaintained against numpy >= 1.24, and this repo has no requirements.txt or
pyproject.toml to declare a dependency in. The algorithm is ~100 lines of numpy; the NaN
handling the extension exists for is ``np.nanmean``.

HOW THE RANK-q STEP IS SOLVED, and why it is worth checking before comparing numbers
against another dPCA implementation, is documented at ``_fit_at``. The short version:
this minimises the regularized reduced-rank objective exactly, and at the lambdas
``regularizer='auto'`` picks on this data that is a materially different rotation from
the obvious alternative - though barely a better fit, which is itself the finding.

Depends on numpy only, so unlike most of src/ this module runs under a bare `python`
(no IPython kernel needed) and its test can be run directly.
"""

import itertools

import numpy as np

#%%
# ============================================================
# Marginalization
# ============================================================


def marginalization_sets(labels):
    """Every non-empty subset of the axis labels, smallest first."""
    return [frozenset(combo)
            for size in range(1, len(labels) + 1)
            for combo in itertools.combinations(labels, size)]


def _marg_name(subset, labels):
    """A subset as a string, in the axis order of ``labels`` - so 'ct', never 'tc'."""
    return ''.join(ch for ch in labels if ch in subset)


def marginalize(X, labels='ct', mean=None):
    """
    Split ``X`` into the hierarchical marginal decomposition, ``{name: array}``.

    ``X`` is ``(n_features, <one axis per label>)``; ``labels`` names those axes, e.g.
    'ct' for (features, conditions, times). Each marginal is the average over the axes
    it does NOT name, minus every lower-order marginal below it - which is what makes
    the pieces sum back to the centred data exactly once each, rather than each
    re-counting the grand mean and the lower-order structure.

    The returned arrays are broadcast to the full shape of ``X`` (the averages
    themselves have singleton axes) so callers can flatten them against ``X`` without
    thinking about it, and they sum to ``X - mean``.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != len(labels) + 1:
        raise ValueError(
            f"marginalize expects one axis per label plus a leading feature axis: "
            f"labels={labels!r} implies {len(labels) + 1} dimensions, got shape {X.shape}.")
    if len(set(labels)) != len(labels):
        raise ValueError(f"labels must be distinct, got {labels!r}.")

    axis_of = {ch: i + 1 for i, ch in enumerate(labels)}
    if mean is None:
        mean = X.mean(axis=tuple(axis_of.values()), keepdims=True)
    centred = X - mean

    marginals = {}
    for subset in marginalization_sets(labels):
        drop = tuple(ax for ch, ax in axis_of.items() if ch not in subset)
        avg = centred.mean(axis=drop, keepdims=True) if drop else centred
        for other in marginalization_sets(labels):
            if other < subset:          # proper subset: strictly lower order
                avg = avg - marginals[_marg_name(other, labels)]
        marginals[_marg_name(subset, labels)] = np.broadcast_to(avg, centred.shape).copy()
    return marginals


def default_join(labels='ct', time_label='t'):
    """
    Group the raw marginals by which NON-TIME axes they involve.

    For labels='ct' this returns ``{'t': ['t'], 'c': ['c', 'ct']}``: the pure time
    marginal stays alone as the condition-independent part, and the time-independent
    condition effect ('c') is pooled with the condition-by-time interaction ('ct') into
    one condition-dependent part. Splitting those two apart is possible but rarely
    interpretable - a limb difference that is genuinely constant across the whole epoch
    is not something this paradigm can distinguish from a baseline offset.
    """
    groups = {}
    for subset in marginalization_sets(labels):
        conds = frozenset(subset) - {time_label}
        key = _marg_name(conds, labels) if conds else time_label
        groups.setdefault(key, []).append(_marg_name(subset, labels))
    return groups


#%%
# ============================================================
# Building the tensors
# ============================================================


def condition_tensor(trials, conditions, order=None):
    """
    ``(n_trials, n_features, n_times)`` + per-trial labels -> the two arrays ``DPCA`` wants.

    Returns ``(X, trial_X, order)``:
        X        (n_features, n_conditions, n_times)   the condition means
        trial_X  (n_trials_max, n_features, n_conditions, n_times), NaN-padded
        order    the condition labels, in the column order of both

    NaN padding, not truncation to the smallest class. Trial counts here are unequal by
    design (45/45/45/30 for the four-class runs) and dropping a third of MiddleHand to
    match FixatedRest would throw away real data for a cosmetic rectangle. Every
    consumer below averages with ``np.nanmean`` and counts with ``np.isfinite``.
    """
    trials = np.asarray(trials, dtype=float)
    conditions = np.asarray(conditions)
    if trials.ndim != 3:
        raise ValueError(f"trials must be (n_trials, n_features, n_times), "
                         f"got shape {trials.shape}.")
    if len(conditions) != len(trials):
        raise ValueError(f"got {len(trials)} trials but {len(conditions)} condition "
                         f"labels; they must line up.")

    order = list(order) if order is not None else sorted(set(conditions.tolist()))
    missing = set(order) - set(conditions.tolist())
    if missing:
        raise ValueError(f"no trials for condition(s) {sorted(missing)}; drop them from "
                         f"'order' or the decomposition has an all-NaN column.")

    n_features, n_times = trials.shape[1], trials.shape[2]
    per_condition = [np.flatnonzero(conditions == cond) for cond in order]
    n_max = max(len(idx) for idx in per_condition)

    trial_X = np.full((n_max, n_features, len(order), n_times), np.nan)
    for col, idx in enumerate(per_condition):
        trial_X[:len(idx), :, col, :] = trials[idx]

    X = np.nanmean(trial_X, axis=0)
    return X, trial_X, order


#%%
# ============================================================
# dPCA
# ============================================================


class DPCA:
    """
    Demixed PCA for ``(n_features, n_conditions, n_times)`` data.

    Parameters
    ----------
    n_components : int
        Components kept PER marginalization (not in total).
    labels : str
        One character per axis after the feature axis. Only 'ct' is exercised here;
        the marginalization machinery is general, but ``regularizer='auto'`` and
        ``significance`` assume the single condition axis ``condition_tensor`` produces.
    join : dict or None
        ``{name: [raw marginal names]}``. None -> ``default_join(labels)``.
    regularizer : float or 'auto'
        Ridge lambda. 'auto' cross-validates over trials and needs ``trial_X``.
    n_lambdas, n_splits, random_state
        Controls for that cross-validation.

    Attributes (after ``fit``)
    --------------------------
    marginal_variance_ratio_ : {name: float}
        Share of total variance in each marginalization. THE headline number, and a
        property of the data alone - it does not depend on n_components.
    D_ : {name: (n_components, n_features)}      decoder (what to project WITH)
    F_ : {name: (n_features, n_components)}      encoder (what a component LOOKS like;
                                                 plot these as topomaps)
    explained_variance_ratio_ : {name: (n_components,)}
        Share of TOTAL data variance each single component reconstructs. These do not
        sum to marginal_variance_ratio_ and may be slightly negative - the components
        are not orthogonal, so their contributions are not additive.
    lambda_ : float
    """

    def __init__(self, n_components=10, labels='ct', join=None, regularizer=0.0,
                 n_lambdas=12, n_splits=5, random_state=22):
        # Assigned unchanged, sklearn clone contract - nothing derived here.
        self.n_components = n_components
        self.labels = labels
        self.join = join
        self.regularizer = regularizer
        self.n_lambdas = n_lambdas
        self.n_splits = n_splits
        self.random_state = random_state

    # -- internals ------------------------------------------------------------

    def _joins(self):
        return self.join if self.join is not None else default_join(self.labels)

    def _fit_at(self, X, lam):
        """Solve every marginalization at one lambda. Returns (D, F, evr, marg_ratio)."""
        marginals = marginalize(X, self.labels, mean=self.mean_)
        joined = {name: sum(marginals[m] for m in members)
                  for name, members in self._joins().items()}

        n_features = X.shape[0]
        flat = (X - self.mean_).reshape(n_features, -1)
        total_var = float((flat ** 2).sum())

        # X X^T + lambda^2 I, the ridge normal-equation matrix, shared by every
        # marginalization: only the regression TARGET changes between them.
        gram = flat @ flat.T + (lam ** 2) * np.eye(n_features)

        decoders, encoders, evr, marg_ratio = {}, {}, {}, {}
        for name, target in joined.items():
            target_flat = target.reshape(n_features, -1)
            marg_ratio[name] = float((target_flat ** 2).sum()) / total_var

            # B is the unconstrained ridge map X -> X_phi. Solving against the
            # symmetric gram beats forming an explicit inverse.
            B = np.linalg.solve(gram, (target_flat @ flat.T).T).T

            # Rank-q truncation. The objective ||X_phi - F D X||^2 + lambda^2||F D||^2
            # is exactly the plain reduced-rank problem on the AUGMENTED data
            # [X, lambda*I]: substituting it gives back both terms. So the left basis
            # comes from the SVD of B @ [X, lambda*I], not of B @ X alone.
            #
            # THIS IS WORTH KNOWING WHEN COMPARING AGAINST ANOTHER IMPLEMENTATION.
            # Truncating on B @ X alone (dropping the lambda*B block) is a different
            # solution. It is never better on the objective above - measured on this
            # repo's own data it loses at every lambda tried - but only by 0.00-0.03%,
            # while the two five-dimensional CONDITION subspaces sit up to 29 degrees
            # apart at lambda = 8, which is inside the range 'auto' selects here.
            #
            # A near-flat objective across a 29-degree rotation is the real message:
            # at these lambdas the data pins down the condition SUBSPACE much better
            # than it pins down individual directions inside it. Read component 1,
            # which is stable; treat the ordering and orientation of the trailing
            # components as weakly determined, and check dpca_subject_stability before
            # building an interpretation on any of them.
            fitted = np.hstack([B @ flat, lam * B])
            U, sing, _ = np.linalg.svd(fitted, full_matrices=False)
            rank = int((sing > sing[0] * 1e-12).sum()) if sing.size and sing[0] > 0 else 0
            q = max(1, min(self.n_components, rank or 1))

            enc = U[:, :q]
            dec = enc.T @ B
            decoders[name], encoders[name] = dec, enc

            # Per-component share of TOTAL variance, one component at a time.
            evr[name] = np.array([
                1.0 - float(((flat - np.outer(enc[:, k], dec[k] @ flat)) ** 2).sum())
                / total_var
                for k in range(q)])
        return decoders, encoders, evr, marg_ratio

    def _reconstruct(self, decoders, encoders, source_flat):
        """Sum of every marginalization's rank-q reconstruction of ``source_flat``."""
        out = np.zeros_like(source_flat)
        for name, dec in decoders.items():
            out += encoders[name] @ (dec @ source_flat)
        return out

    def _split_trial_means(self, trial_X, rng):
        """One random half/half split of the trials, as two condition-mean tensors."""
        n_max, n_features, n_conditions, n_times = trial_X.shape
        train = np.full((n_features, n_conditions, n_times), np.nan)
        test = np.full((n_features, n_conditions, n_times), np.nan)
        for cond in range(n_conditions):
            # A trial slot is real if it is not all-NaN; padding never is.
            valid = np.flatnonzero(np.isfinite(trial_X[:, 0, cond, 0]))
            if len(valid) < 2:
                raise ValueError(
                    f"condition {cond} has {len(valid)} trial(s); cross-validating "
                    f"lambda needs at least 2 so both halves are non-empty.")
            shuffled = rng.permutation(valid)
            half = len(shuffled) // 2
            train[:, cond, :] = np.nanmean(trial_X[shuffled[:half], :, cond, :], axis=0)
            test[:, cond, :] = np.nanmean(trial_X[shuffled[half:], :, cond, :], axis=0)
        return train, test

    def _optimize_lambda(self, trial_X):
        """
        Pick lambda by held-out reconstruction error over trials.

        Fit on one half of the trials, score the reconstruction against the OTHER half's
        condition means. Scoring against the fitted half would pick lambda=0 every time,
        since more flexibility always fits the data it saw better.
        """
        rng = np.random.RandomState(self.random_state)
        scale = float(np.linalg.norm(np.nanmean(trial_X, axis=0) - self.mean_)
                      / np.sqrt(trial_X.shape[1]))
        lambdas = np.concatenate([[0.0],
                                  np.logspace(-4, 1, self.n_lambdas - 1) * scale])

        errors = np.zeros(len(lambdas))
        for _ in range(self.n_splits):
            train, test = self._split_trial_means(trial_X, rng)
            train_flat = (train - self.mean_).reshape(train.shape[0], -1)
            test_flat = (test - self.mean_).reshape(test.shape[0], -1)
            for i, lam in enumerate(lambdas):
                decoders, encoders, _, _ = self._fit_at(train, lam)
                recon = self._reconstruct(decoders, encoders, train_flat)
                errors[i] += float(((test_flat - recon) ** 2).sum())

        self.lambda_scores_ = errors / self.n_splits
        self.lambdas_ = lambdas
        return float(lambdas[int(np.argmin(errors))])

    # -- public ---------------------------------------------------------------

    def fit(self, X, trial_X=None):
        """
        Fit on the condition means ``X``; ``trial_X`` is required for regularizer='auto'.

        Both come out of ``condition_tensor``.
        """
        X = np.asarray(X, dtype=float)
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or inf. condition_tensor pads trial_X, but "
                             "X itself is a plain mean and must be complete - a NaN here "
                             "means some condition has no trials at some time point.")
        self.mean_ = X.mean(axis=tuple(range(1, X.ndim)), keepdims=True)

        if isinstance(self.regularizer, str):
            if self.regularizer != 'auto':
                raise ValueError(f"regularizer must be a number or 'auto', got "
                                 f"{self.regularizer!r}.")
            if trial_X is None:
                raise ValueError("regularizer='auto' cross-validates over trials and "
                                 "needs trial_X. Pass one, or set a numeric lambda.")
            self.lambda_ = self._optimize_lambda(trial_X)
        else:
            self.lambda_ = float(self.regularizer or 0.0)

        (self.D_, self.F_, self.explained_variance_ratio_,
         self.marginal_variance_ratio_) = self._fit_at(X, self.lambda_)
        return self

    def transform(self, X):
        """Project onto every marginalization: ``{name: (n_components, ...)}``."""
        X = np.asarray(X, dtype=float)
        # The FITTED mean, not this array's own: a held-out batch re-centred on itself
        # would be projected in different coordinates from the ones D was learned in.
        centred = X - self.mean_
        flat = centred.reshape(centred.shape[0], -1)
        return {name: (dec @ flat).reshape((dec.shape[0],) + centred.shape[1:])
                for name, dec in self.D_.items()}

    def fit_transform(self, X, trial_X=None):
        return self.fit(X, trial_X).transform(X)


#%%
# ============================================================
# Significance by condition shuffling
# ============================================================


def _component_accuracy(projected, rng):
    """
    Time-resolved condition-decoding accuracy of one component, split-half CV.

    ``projected`` is ``(n_trials_max, n_conditions, n_times)`` with NaN padding: one
    scalar per trial per time point. Class means come from one half of the trials and
    are scored on the other, because means fitted on the very trials being classified
    would report high accuracy for a component carrying nothing but noise.
    """
    n_max, n_conditions, n_times = projected.shape
    train_mask = np.zeros((n_max, n_conditions), dtype=bool)
    for cond in range(n_conditions):
        valid = np.flatnonzero(np.isfinite(projected[:, cond, 0]))
        shuffled = rng.permutation(valid)
        train_mask[shuffled[:len(shuffled) // 2], cond] = True
    test_mask = np.isfinite(projected[:, :, 0]) & ~train_mask

    # (n_conditions, n_times) class means from the training half
    means = np.stack([np.nanmean(np.where(train_mask[:, [cond]], projected[:, cond, :],
                                          np.nan), axis=0)
                      for cond in range(n_conditions)])

    correct = np.zeros(n_times)
    total = 0
    for cond in range(n_conditions):
        rows = np.flatnonzero(test_mask[:, cond])
        if not len(rows):
            continue
        # |value - class mean| for every class, at every time point
        distance = np.abs(projected[rows, cond, :][:, None, :] - means[None, :, :])
        correct += (np.argmin(distance, axis=1) == cond).sum(axis=0)
        total += len(rows)
    return correct / max(total, 1)


def significance(trial_X, marginalization='c', n_components=3, n_shuffles=100,
                 alpha=0.05, random_state=22, **dpca_kwargs):
    """
    Shuffle test for which time points a condition component genuinely separates limbs.

    Refits dPCA from scratch on each shuffle - permuting the condition labels ACROSS
    trials and rebuilding the condition means - because the components themselves are
    fitted to the condition structure. Permuting only the labels used for scoring, and
    keeping the components from the real fit, would test a null that has already seen
    the effect.

    Returns ``{'accuracy', 'null', 'threshold', 'significant', 'model', 'chance'}``
    where ``accuracy`` is ``(n_components, n_times)``, ``null`` is
    ``(n_shuffles, n_components, n_times)``, and ``significant`` is the boolean mask
    ``accuracy > threshold`` at the ``1 - alpha`` quantile of the pooled null.
    """
    trial_X = np.asarray(trial_X, dtype=float)
    rng = np.random.RandomState(random_state)
    n_max, n_features, n_conditions, n_times = trial_X.shape

    def fit_and_score(tensor, score_rng):
        model = DPCA(n_components=n_components, random_state=random_state,
                     **dpca_kwargs).fit(np.nanmean(tensor, axis=0), tensor)
        decoder = model.D_[marginalization]
        # (n_components, n_trials, n_conditions, n_times) - one projection per trial
        projected = np.einsum('kf,nfct->knct', decoder, tensor)
        return np.stack([_component_accuracy(projected[k], score_rng)
                         for k in range(decoder.shape[0])]), model

    accuracy, model = fit_and_score(trial_X, np.random.RandomState(random_state))
    n_kept = accuracy.shape[0]

    # Flatten (trial, condition) to a list of real trials, so a shuffle can move a trial
    # between conditions while preserving the per-condition counts exactly.
    slots = [(k, c) for c in range(n_conditions) for k in range(n_max)
             if np.isfinite(trial_X[k, 0, c, 0])]
    counts = [int(np.isfinite(trial_X[:, 0, c, 0]).sum()) for c in range(n_conditions)]

    null = np.full((n_shuffles, n_kept, n_times), np.nan)
    for shuffle in range(n_shuffles):
        order = rng.permutation(len(slots))
        shuffled = np.full_like(trial_X, np.nan)
        cursor = 0
        for cond, count in enumerate(counts):
            for row, slot in enumerate(order[cursor:cursor + count]):
                src_k, src_c = slots[slot]
                shuffled[row, :, cond, :] = trial_X[src_k, :, src_c, :]
            cursor += count
        scores, _ = fit_and_score(shuffled, np.random.RandomState(random_state + shuffle))
        null[shuffle, :scores.shape[0], :] = scores[:n_kept]

    threshold = float(np.nanpercentile(null, 100 * (1 - alpha)))
    return {'accuracy': accuracy, 'null': null, 'threshold': threshold,
            'significant': accuracy > threshold, 'model': model,
            'chance': 1.0 / n_conditions}
