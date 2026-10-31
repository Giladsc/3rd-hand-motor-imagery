#%%

# Some standard pythonic imports
import warnings
warnings.filterwarnings('ignore')
import logging
import os,numpy as np,pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly
from fractions import Fraction
from collections import OrderedDict
import seaborn as sns
from matplotlib import pyplot as plt
import itertools
from tqdm import tqdm
import json

# MNE library for EEG data analysis
import mne
from mne import Epochs,find_events
from mne.decoding import CSP, Vectorizer
from mne.io import concatenate_raws, read_raw_edf
from mne.datasets import eegbci

# XDF file format support in MNE
import pyxdf
from .mne_import_xdf import *

# Scikit-learn and Pyriemann for feature extraction and machine learning functionalities
from sklearn.metrics import f1_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis 
from sklearn.svm import SVC  # Support Vector Classifier
from sklearn.multiclass import OneVsOneClassifier
from sklearn.model_selection import ShuffleSplit, cross_val_score,train_test_split
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score, StratifiedShuffleSplit, train_test_split
from pyriemann.estimation import ERPCovariances, XdawnCovariances, Xdawn, Covariances
from pyriemann.tangentspace import TangentSpace,FGDA
from pyriemann.classification import MDM,FgMDM
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import invsqrtm



# For path manipulation
import pathlib
from os import listdir
from os.path import isfile, join

# For interactive plots
import PyQt5
# For interactive plots. Guarded: get_ipython() returns None outside IPython, so
# an unguarded call makes `import src.preprocessing` fail in a plain interpreter.
try:
    from IPython import get_ipython
    _ipython = get_ipython()
    if _ipython is not None:
        _ipython.run_line_magic('matplotlib', 'qt')
except ImportError:
    pass

#imports for precision_recall_curve related plot: 
from sklearn.preprocessing import label_binarize
from sklearn.metrics import average_precision_score, precision_recall_curve,PrecisionRecallDisplay
from sklearn.preprocessing import label_binarize
from itertools import cycle
import matplotlib.pyplot as plt
import pickle

import copy
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin

from .dpca import DPCA, condition_tensor


class PairwiseCSP(BaseEstimator, TransformerMixin):
    """One-vs-One CSP: fits a separate CSP for every pair of classes,
    then concatenates their log-variance features.

    Parameters
    ----------
    n_components : int
        Number of CSP components *per class pair*.
    reg : str | None
        Covariance regularization passed to each MNE CSP instance.
    log : bool
        Whether to apply log-variance transformation.
    norm_trace : bool
        Whether to normalise the covariance trace.
    """

    def __init__(self, n_components=4, reg='oas', log=True, norm_trace=True):
        self.n_components = n_components
        self.reg = reg
        self.log = log
        self.norm_trace = norm_trace

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.pairs_ = list(itertools.combinations(self.classes_, 2))
        self.csps_ = []

        for c1, c2 in self.pairs_:
            mask = np.isin(y, [c1, c2])
            csp = CSP(
                n_components=self.n_components,
                reg=self.reg,
                log=self.log,
                norm_trace=self.norm_trace,
            )
            csp.fit(X[mask], y[mask])
            self.csps_.append(csp)
        return self

    def transform(self, X):
        features = [csp.transform(X) for csp in self.csps_]
        return np.hstack(features)


class MutualInfoSelector(BaseEstimator, TransformerMixin):
    """MIBIF: keep the k most informative features, plus each one's CSP partner.

    The stage that makes FBCSP more than a bank of CSPs (Ang et al. 2008, sec. II-C).
    Without it every band's components reach the classifier and the bands carrying
    nothing dilute the ones that do.

    Selection is by mutual information with the label, fitted on the training fold
    only. The paired feature is then added for every survivor: a CSP component is
    only interpretable against its opposite number - maximal variance for one class
    against maximal variance for the other - so keeping one without the other throws
    away the contrast the filter was built to express. Pairing by ``j ^ 1`` is exact
    because the CSPs emit adjacent pairs (see FBCSPFeatures) and every band block has
    even length, so no block boundary falls between a pair.

    Output width is between k and 2k columns.
    """

    def __init__(self, k=4, random_state=42):
        self.k = k
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        if X.shape[1] % 2:
            raise ValueError(f"expected an even number of features so columns pair as "
                             f"j^1, got {X.shape[1]}")
        # mutual_info_classif is a kNN estimator that adds noise to break ties, so it
        # is only reproducible across folds with the seed pinned.
        info = mutual_info_classif(X, y, random_state=self.random_state)
        best = np.argsort(info)[::-1][:min(self.k, X.shape[1])]
        self.selected_ = np.unique(np.concatenate([best, best ^ 1]))
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.selected_]


class FBCSPFeatures(BaseEstimator, TransformerMixin):
    """FBCSP: per-class CSP over a filter bank, each class keeping its own MIBIF picks.

    Takes the 4-D ``(trials, channels, times, bands)`` array BandPassFilterBank
    produces and returns the selected feature matrix. For every class, one-vs-rest:

        for each band: CSP on (X_band, y == c) -> 2m log-variance features
        concatenate the bands -> n_bands * 2m features for this class
        MIBIF -> the k most informative of them, plus their pairs

    then the surviving features of every class are concatenated.

    THE SELECTION IS PER CLASS, and that is the whole point of doing it this way.
    Ang et al. 2012 run MIBIF inside each one-vs-rest problem, scoring features
    against that problem's BINARY label. Selecting k features globally against the
    4-class label instead - the obvious simplification - leaves roughly k/n_classes
    features per class and measurably decodes worse, because a filter that separates
    one class from the rest scores poorly against a label it was never built to
    predict.

    Parameters
    ----------
    n_components : int
        Components per band and class, so ``n_components // 2`` filter pairs. Must be
        even, or MutualInfoSelector's j^1 pairing is meaningless. FBCSP's m=2 is 4,
        which also measured better than 8 on every subject and every k tried here.
    k : int
        MIBIF features kept per class, before their pairs are added back. 4 is both
        the paper's value and the best measured. Setting it past n_bands *
        n_components disables selection, and that is the worst setting there is:
        on S01 it fell to 0.291 against a 0.25 chance level, which is what the
        previous no-selection implementation of this pipeline amounted to.
    reg : str | float | None
        Covariance regularisation for each CSP. 'oas' rather than the paper's plain
        covariance: one 4 Hz band over a 3.8 s crop carries about 2*BW*T ~= 30 degrees
        of freedom against 36 channels, so the class covariance is rank deficient and
        an unregularised CSP is solving a singular problem.
    """

    def __init__(self, n_components=4, k=4, reg='oas', random_state=42):
        self.n_components = n_components
        self.k = k
        self.reg = reg
        self.random_state = random_state

    @staticmethod
    def _check_4d(X):
        X = np.asarray(X)
        if X.ndim != 4:
            raise ValueError(f"FBCSPFeatures expects (trials, channels, times, bands); "
                             f"got shape {X.shape}. BandPassFilterBank makes that axis.")
        return X

    def fit(self, X, y):
        X = self._check_4d(X)
        if self.n_components % 2:
            raise ValueError(f"n_components must be even (it is m filter PAIRS, and the "
                             f"MIBIF pairing is by j^1), got {self.n_components}")
        self.classes_ = np.unique(y)
        self.csps_, self.selectors_ = {}, {}
        for cls in self.classes_:
            binary = (y == cls).astype(int)
            csps = []
            for band in range(X.shape[-1]):
                # component_order='alternate' is allowed only for a two-class problem,
                # which is exactly what one-vs-rest gives, and it interleaves the
                # largest and smallest eigenvalues - so components come out in ADJACENT
                # pairs and MIBIF can pair them as j^1.
                csp = CSP(n_components=self.n_components, reg=self.reg, log=True,
                          norm_trace=False, component_order='alternate')
                csp.fit(X[..., band], binary)
                csps.append(csp)
            self.csps_[cls] = csps
            # MI is scored against the BINARY label, not the multiclass one.
            self.selectors_[cls] = MutualInfoSelector(
                k=self.k, random_state=self.random_state).fit(
                    self._band_features(X, cls), binary)
        return self

    def _band_features(self, X, cls):
        """Every band's CSP features for one class, concatenated band-major."""
        return np.hstack([csp.transform(X[..., band])
                          for band, csp in enumerate(self.csps_[cls])])

    def transform(self, X):
        X = self._check_4d(X)
        return np.hstack([self.selectors_[cls].transform(self._band_features(X, cls))
                          for cls in self.classes_])


class RiemannianRecentering(BaseEstimator, TransformerMixin):
    """Whiten a batch of covariances by their own Riemannian mean (Zanini et al. 2018).

    Unsupervised domain adaptation for the tangent-space pipelines, and the standard
    answer to the thing that actually breaks this system in use: a model trained on
    one session meets a different electrode impedance, cap placement and baseline the
    next day, so the whole cloud of covariances sits somewhere else on the manifold.
    Recentering maps each batch's mean to the identity, so what reaches the tangent
    space is each trial's departure from ITS OWN session's baseline rather than from
    the training session's.

    It uses NO LABELS, which is what makes it legal online - the live loop can centre
    on whatever calibration data the session has produced so far.

    TRANSDUCTIVE, and that is the caveat to keep in view: ``transform`` depends on the
    other trials in the same call, so a batch of one trial is centred on itself and
    the transform collapses. Offline that is fine, because the runners hand whole
    folds over at once. Online it means the decoder needs a buffer of recent trials to
    centre against, not a single window. ``fit`` deliberately learns nothing - using a
    reference from the training set would defeat the purpose, which is precisely to
    let each session speak in its own coordinates.

    Sits between Covariances and TangentSpace (or FGDA).
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X)
        if X.ndim != 3 or X.shape[-1] != X.shape[-2]:
            raise ValueError(f"RiemannianRecentering expects (trials, n, n) covariance "
                             f"matrices; got shape {X.shape}. Put it after Covariances.")
        if len(X) == 1:
            # Centring one matrix on itself yields the identity for every class, which
            # silently destroys the features rather than erroring downstream.
            raise ValueError("RiemannianRecentering needs more than one trial per call: "
                             "a single matrix is its own mean and would transform to the "
                             "identity. Give the live decoder a buffer of recent trials.")
        whitener = invsqrtm(mean_riemann(X))
        return np.array([whitener @ cov @ whitener for cov in X])


DEFAULT_SFREQ = 500.0   # the XDF nominal_srate; nothing in this repo resamples


class DemixedPCASpatialFilter(BaseEstimator, TransformerMixin):
    """Supervised spatial filter from dPCA's condition marginalization.

    (trials, ch, times) -> (trials, n_components, times), for a rank cut BEFORE
    Covariances. The problem it exists for is stated in ``_make_lda``: ts+FGDA hands
    LDA a 666-dimensional tangent vector fitted on ~130 trials a fold. At 12
    components that becomes 78.

    WHY IT FITS ON POWER AND TRANSFORMS VOLTAGE. Motor imagery here is INDUCED, not
    phase-locked (see the caveat in windowed_batch): trial-averaged band-passed
    voltage tends to zero, so a dPCA fitted on the voltage would be demixing noise.
    So ``fit`` derives an envelope first - Hilbert, log, smoothed - and decomposes
    THAT, where the condition marginalization actually has something in it. What
    comes back is a purely SPATIAL matrix, ``(n_components, n_channels)``, which then
    applies to the voltage unchanged. Deriving a spatial filter from band power and
    applying it to voltage is what CSP does too.

    That the decoder is spatial is also what makes this legal in the sliding-window
    runners at all: ``fit`` sees the 1901-sample crop and ``transform`` sees 1000-
    sample windows, and a matrix with no time axis does not care.

    NOT VALID ON THE 'centered' EPOCH VARIANT. ``CenterByClass`` with
    ``CenterMode='class'`` subtracts each class's own mean across epochs, which sets
    the condition marginal to identically zero and leaves dPCA nothing to demix.
    Passing ``center_by_class=True`` is a hard error rather than a quiet collapse to
    noise. ``CenterMode='grand'`` is fine and does not set the flag: it removes the
    mean over ALL epochs, which leaves the between-class differences intact - and
    neither does ``CenterMode='trial'``, which only re-references each trial to
    its own channel mean. So of the four epoch variants only 'centered' is
    refused; 'uncentered', 'grand' and 'trial' all reach dPCA intact.

    Parameters
    ----------
    n_components : int
        Kept from the condition marginalization.
    sfreq : float
        Sampling rate of ``X``. Nothing here can infer it and a wrong value mis-sizes
        the smoothing window, so callers pass the real one.
    lam : float or 'auto'
        dPCA's ridge lambda. 'auto' cross-validates it within the training fold.
    smooth_s : float
        Envelope smoothing, seconds. The envelope of an 8-32 Hz signal still carries
        the carrier's ripple; this is what turns it into a power time course.
    center_by_class : bool
        Passed through from params so the guard above can fire with a real message.
    """

    def __init__(self, n_components=12, sfreq=DEFAULT_SFREQ, lam='auto', smooth_s=0.2,
                 center_by_class=False):
        self.n_components = n_components
        self.sfreq = sfreq
        self.lam = lam
        self.smooth_s = smooth_s
        self.center_by_class = center_by_class

    def _log_envelope(self, X):
        """(trials, ch, times) voltage -> smoothed log power, the same shape."""
        envelope = np.abs(hilbert(X, axis=-1))
        # A floor before the log: the envelope of a band-passed signal can touch zero,
        # and one -inf poisons the whole condition mean it lands in.
        floor = max(float(np.median(envelope)) * 1e-6, np.finfo(float).tiny)
        log_power = np.log10(np.maximum(envelope, floor))

        width = int(round(self.smooth_s * float(self.sfreq)))
        if width < 2:
            return log_power
        # mode='nearest' extends the edge sample rather than padding with zeros: zero
        # padding would pull the first and last half-window toward zero, which reads as
        # an ERD at both ends of every epoch. uniform_filter1d rather than a convolution
        # because this runs inside every CV fold, on (n_trials, n_ch, n_times).
        return uniform_filter1d(log_power, size=width, axis=-1, mode='nearest')

    _CENTERED_MESSAGE = (
        "DemixedPCASpatialFilter cannot run on the CENTERED epoch variant: per-class "
        "mean removal sets the condition marginalization to exactly zero, so there is "
        "nothing left for dPCA to demix and the filter would be fitted to noise. Run "
        "the uncentered variant (the 'u2u' / 'u2c' modes in windowed_batch).")

    @staticmethod
    def _class_mean_ratio(X, y):
        """Largest per-class mean, relative to the data's own scale.

        Near zero means the per-class means have been subtracted. This is a SECOND
        guard behind the params flag, and a partial one: after ``_balance_indices``
        drops trials the surviving subset's class mean is no longer exactly zero, so
        centered-and-balanced data can read like uncentered data here. It has no false
        positives in the other direction - genuine uncentered data never lands at 1e-6
        of its own magnitude - so it can only ever add a catch, never remove one.
        """
        scale = float(np.mean(np.abs(X)))
        if scale == 0:
            return 0.0
        return max(float(np.mean(np.abs(X[y == cls].mean(axis=0))))
                   for cls in np.unique(y)) / scale

    def fit(self, X, y=None):
        if self.center_by_class:
            raise ValueError(self._CENTERED_MESSAGE)
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError(f"DemixedPCASpatialFilter expects (trials, channels, "
                             f"times), got shape {X.shape}.")
        if y is None:
            raise ValueError("DemixedPCASpatialFilter is supervised: it needs the "
                             "class labels to build the condition marginalization.")

        labels = np.asarray(y)
        ratio = self._class_mean_ratio(X, labels)
        if ratio < 1e-6:
            raise ValueError(
                f"{self._CENTERED_MESSAGE}\n(Detected from the data: the largest "
                f"per-class mean is {ratio:.1e} of the signal's own magnitude, i.e. "
                f"already subtracted. params_dict['CenterByClass'] said otherwise, so "
                f"whichever caller built this array is threading the variant wrongly.)")

        power = self._log_envelope(X)
        tensor, trial_tensor, self.classes_ = condition_tensor(power, labels)
        model = DPCA(n_components=self.n_components,
                     regularizer=self.lam).fit(tensor, trial_tensor)

        self.dpca_ = model
        self.decoder_ = np.asarray(model.D_['c'], dtype=float)
        self.pattern_ = np.asarray(model.F_['c'], dtype=float)
        self.lambda_ = model.lambda_
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError(f"DemixedPCASpatialFilter expects (trials, channels, "
                             f"times), got shape {X.shape}.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"DemixedPCASpatialFilter was fitted on {self.n_features_in_} channels "
                f"but got {X.shape[1]}. The spatial filter is per-electrode, so a "
                f"different channel set cannot be projected through it.")
        # Applied to the VOLTAGE, not to the envelope fit derived it from: what goes
        # downstream must still be a signal Covariances can take a covariance of.
        return np.einsum('nct,kc->nkt', X, self.decoder_)


# Filter banks for the 'fbrk+svm' pipeline (Zhang & Chen 2022, ITM Web Conf. 47 02013).
# The epoch cache is built with a LowPass/HighPass band-pass already applied
# (8-32 Hz by default), so a bank whose bands fall outside that range sees
# attenuated noise: the paper's full 4-40 Hz bank needs LowPass=4 / HighPass=40,
# which rebuilds the cache and, for the batch analyses, wants its own LABEL.
FBRK_BANDS_INBAND = [[8, 12], [12, 16], [16, 20], [20, 24], [24, 28], [28, 32]]
FBRK_BANDS_PAPER = [[4, 8], [8, 12], [12, 16], [16, 20], [20, 24],
                    [24, 28], [28, 32], [32, 36], [36, 40]]

# The fbcsp+lda bank, used only when params_dict carries no 'filters_bands' (a
# hand-built dict; default_params always supplies it). Same list default_params has
# had all along, so a params cell that never touched the key keeps its meaning.
FBCSP_BANDS_DEFAULT = [[7, 12], [12, 20], [20, 28], [28, 35]]


class BandPassFilterBank(BaseEstimator, TransformerMixin):
    """Split trials into a bank of bands: (trials, ch, times) -> (trials, ch, times, bands).

    This is the filter-bank stage of FBRK-SVM, done INSIDE the sklearn pipeline
    rather than in preprocessing. That matters for three reasons: every caller can
    keep passing the ordinary 3-D array (the ``filter_bank_epochs`` route only ever
    reached Main_Experiment, never the batch modules), a saved model carries its own
    filters and so needs no extra live-loop step, and the transform is STATELESS -
    ``fit`` learns nothing, so no fold can leak through it.

    Zero-phase (``sosfiltfilt``), unlike the single band-pass in preprocessing, which
    runs ``phase='forward'``. Zero-phase is the right call here because these are
    already-cut epochs rather than a continuous recording: there is no causality
    requirement, and the group delay of a causal filter would smear band-specific
    latencies against each other.

    Parameters
    ----------
    bands : list of [low, high] in Hz
        Defaults to FBRK_BANDS_INBAND.
    sfreq : float
        Sampling rate of ``X``. Nothing here can infer it, and a wrong value silently
        shifts every band, so callers must pass the real one.
    order : int
        Butterworth order per band. The paper uses 1; 4 matches this repo's own
        band-pass, and with ``sosfiltfilt`` the effective order doubles.
    """

    def __init__(self, bands=None, sfreq=DEFAULT_SFREQ, order=4):
        self.bands = bands
        self.sfreq = sfreq
        self.order = order

    def _sos(self):
        """One SOS filter per band, with the band checks stated in our own terms."""
        bands = self.bands if self.bands is not None else FBRK_BANDS_INBAND
        nyquist = float(self.sfreq) / 2.0
        sos_per_band = []
        for band in bands:
            low, high = float(band[0]), float(band[1])
            if not 0 < low < high < nyquist:
                raise ValueError(
                    f"band {band} is not 0 < low < high < nyquist ({nyquist} Hz at "
                    f"sfreq={self.sfreq}). Check params_dict['fbrk_bands'] and 'sfreq'.")
            sos_per_band.append(butter(self.order, [low, high], btype='bandpass',
                                       fs=float(self.sfreq), output='sos'))
        return sos_per_band

    def fit(self, X, y=None):
        self._sos()          # fail on a bad band at fit time, not mid-CV
        return self

    def transform(self, X):
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError(f"BandPassFilterBank expects (trials, channels, times), "
                             f"got shape {X.shape}")
        sos_per_band = self._sos()
        # sosfiltfilt pads by 3 * (2 * n_sections + 1) samples at each end; a window
        # shorter than that raises from inside scipy with nothing about our params in
        # the message. The windowed runner predicts on 2 s slices, so this only fires
        # on a misconfigured windowed_prediction_params['win_len'].
        padlen = 3 * (2 * len(sos_per_band[0]) + 1)
        if X.shape[2] <= padlen:
            raise ValueError(
                f"segments of {X.shape[2]} samples are too short for an order-"
                f"{self.order} zero-phase filter (needs > {padlen}). At "
                f"sfreq={self.sfreq} that is {padlen / float(self.sfreq):.2f} s; "
                f"widen windowed_prediction_params['win_len'] or lower 'order'.")
        return np.stack([sosfiltfilt(sos, X, axis=-1) for sos in sos_per_band], axis=-1)


# torch, skorch and braindecode are optional extras (requirements-optional.txt), so
# they are imported inside fit(): a session that never touches a convnet neither pays
# for loading them nor needs them installed.


class BraindecodeClassifier(BaseEstimator, ClassifierMixin):
    """A braindecode convnet behind the same contract as every other pipeline here.

    Takes ``(trials, channels, times)`` float arrays and string labels, exactly like
    the sklearn pipelines, and returns string labels from ``predict`` - so it drops
    into classifier_training and the CV runners without special-casing. The previous
    ShallowFBCSPNetWrapper could not: it expected mne.Epochs (it called
    ``X.get_data()`` and ``create_from_mne_epochs``) while every caller hands it a
    numpy array, it built its model twice, and it hard-coded ``.cuda()``.

    WHEN THIS IS WORTH USING. Not within-subject: ~130 trials per fold will not train
    a convnet, and the Riemannian pipelines win comfortably there. It is for the
    pooled cross-subject setting (src/cross_subject.py), where the training set is
    thousands of trials.

    RESAMPLING. Everything else in this repo runs at the recording's 500 Hz. Here the
    data is decimated to ``resample_to`` first: EEGNet's kernels are specified in
    samples and were designed at 128 Hz, and on the CPU this machine has (no CUDA) the
    4x reduction in sequence length is the difference between minutes and hours.

    FIXED INPUT LENGTH. A convnet's input width is baked in when the model is built,
    unlike every other pipeline here, which will take a window of any length. So this
    cannot be used with the sliding-window runners unless the prediction window equals
    the training crop; ``predict`` says so rather than failing inside torch.
    """

    def __init__(self, model='EEGNetv4', sfreq=DEFAULT_SFREQ, resample_to=128.0,
                 n_epochs=100, batch_size=64, lr=1e-3, patience=15, random_state=42,
                 verbose=0):
        self.model = model
        self.sfreq = sfreq
        self.resample_to = resample_to
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.random_state = random_state
        self.verbose = verbose

    def _prepare(self, X, fit=False):
        """Decimate, standardise per channel, and cast to the float32 torch wants.

        STANDARDISATION IS NOT OPTIONAL HERE. MNE keeps EEG in volts, so this data
        arrives at ~1e-5. Feeding that to a convnet leaves the first layer's
        activations and gradients at numerical zero and the net sits at chance
        forever - which is exactly what it did before this was added, on data with a
        pattern planted loudly enough to be trivially separable. Per-channel mean and
        scale are learned on the TRAINING fold only and reused at predict time, so no
        test statistic leaks backwards.
        """
        X = np.asarray(X, dtype=np.float64)
        if self.resample_to and self.resample_to != self.sfreq:
            # resample_poly's rational ratio avoids the phase drift a naive stride
            # would introduce, and Fraction keeps up/down small (500->128 is 32/125).
            ratio = Fraction(self.resample_to / float(self.sfreq)).limit_denominator(1000)
            X = resample_poly(X, ratio.numerator, ratio.denominator, axis=-1)
        if fit:
            self.chan_mean_ = X.mean(axis=(0, 2), keepdims=True)
            scale = X.std(axis=(0, 2), keepdims=True)
            self.chan_scale_ = np.where(scale > 0, scale, 1.0)   # a dead channel is
                                                                 # left alone, not
                                                                 # amplified to noise
        X = (X - self.chan_mean_) / self.chan_scale_
        return np.ascontiguousarray(X, dtype=np.float32)

    def fit(self, X, y):
        import torch
        from braindecode.models import EEGNetv4, ShallowFBCSPNet
        from braindecode import EEGClassifier
        from skorch.callbacks import EarlyStopping
        from skorch.dataset import ValidSplit

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X = self._prepare(X, fit=True)
        self.classes_ = np.unique(y)
        y_int = np.searchsorted(self.classes_, y).astype(np.int64)
        self.n_times_ = X.shape[2]

        builders = {'EEGNetv4': EEGNetv4, 'ShallowFBCSPNet': ShallowFBCSPNet}
        if self.model not in builders:
            raise ValueError(f"model must be one of {sorted(builders)}, got {self.model!r}")
        module = builders[self.model](
            in_chans=X.shape[1], n_classes=len(self.classes_),
            input_window_samples=self.n_times_, final_conv_length='auto')

        self.net_ = EEGClassifier(
            module,
            criterion=torch.nn.NLLLoss,       # braindecode models end in log_softmax
            optimizer=torch.optim.AdamW,
            optimizer__lr=self.lr,
            batch_size=self.batch_size,
            max_epochs=self.n_epochs,
            # A held-out slice of the TRAINING data only; the caller's test set is
            # never touched. Early stopping on it is what keeps a convnet honest at
            # this data size.
            train_split=ValidSplit(0.2, stratified=True, random_state=self.random_state),
            callbacks=[('early', EarlyStopping(monitor='valid_loss',
                                               patience=self.patience))],
            device='cuda' if torch.cuda.is_available() else 'cpu',
            verbose=self.verbose,
        )
        self.net_.fit(X, y_int)
        return self

    def predict(self, X):
        X = self._prepare(X)
        if X.shape[2] != self.n_times_:
            raise ValueError(
                f"{self.model} was built for {self.n_times_} samples "
                f"({self.n_times_ / self.resample_to:.2f} s at {self.resample_to} Hz) "
                f"but got {X.shape[2]}. A convnet's input width is fixed at fit time, "
                f"so train and predict windows must match - use it with equal-length "
                f"windows rather than the sliding-window runners.")
        return self.classes_[self.net_.predict(X)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))


_BANDS_WARNED = set()


def _make_lda(params_dict):
    """The LDA every pipeline here classifies with, regularised or not.

    ``params_dict['lda_shrinkage']`` is None by default, which is sklearn's plain
    ``solver='svd'`` LDA and reproduces every number this repo has ever recorded.
    Set it to 'auto' (Ledoit-Wolf) or a float in [0, 1] and the solver switches to
    'lsqr', which is the only one that accepts shrinkage.

    WHY IT IS WORTH SETTING: the tangent-space pipelines hand LDA one vector per
    trial of length n_ch*(n_ch+1)/2 - 666 for 36 channels - fitted on about 130
    trials per fold. The within-class scatter is singular by a factor of five, which
    is the regime shrinkage exists for.

    NOTE FOR BATCH RUNS: the per-subject metric filenames carry only pipeline_name
    (see group_analysis._save_subject_metrics), so a run with shrinkage on lands on
    disk indistinguishable from one without, and the group JSONs merge rather than
    replace. Give such a run its own LABEL.
    """
    shrinkage = params_dict.get('lda_shrinkage')
    if shrinkage is None:
        return LinearDiscriminantAnalysis()
    return LinearDiscriminantAnalysis(solver='lsqr', shrinkage=shrinkage)


def _warn_bands_outside_passband(bands, params_dict):
    """Say so when a filter-bank band asks for frequencies the epochs no longer carry.

    The epochs reaching any classifier are already band-passed to
    [LowPass, HighPass] (preprocessing.EEG_Preprocessing), so a band outside that
    range yields attenuated noise rather than an error - the exact failure that looks
    like "the paper's bank just performs worse here". Prints rather than warns
    (this module calls warnings.filterwarnings('ignore') at import), once per
    configuration rather than once per fold.
    """
    low_pass, high_pass = params_dict.get('LowPass'), params_dict.get('HighPass')
    if low_pass is None or high_pass is None:
        return
    low_pass, high_pass = float(low_pass), float(high_pass)
    # A band the pass-band misses ENTIRELY is decoding noise; one it merely clips is
    # narrower than it reads, which is worth saying once but is not an error - the
    # default fbcsp bank straddles 8-32 at both ends by design.
    empty = [band for band in bands if band[1] <= low_pass or band[0] >= high_pass]
    clipped = [band for band in bands
               if band not in empty
               and (band[0] < low_pass or band[1] > high_pass)]
    key = (tuple(map(tuple, empty)), tuple(map(tuple, clipped)), low_pass, high_pass)
    if (empty or clipped) and key not in _BANDS_WARNED:
        _BANDS_WARNED.add(key)
        if empty:
            print(f"WARNING: filter-bank bands {empty} lie entirely outside the epochs' "
                  f"{low_pass}-{high_pass} Hz band-pass, so they carry attenuated noise "
                  f"and nothing else. Set LowPass/HighPass to cover them (this rebuilds "
                  f"the epoch cache) or drop them from the bank.")
        if clipped:
            effective = [[max(band[0], low_pass), min(band[1], high_pass)]
                         for band in clipped]
            print(f"NOTE: filter-bank bands {clipped} extend past the epochs' "
                  f"{low_pass}-{high_pass} Hz band-pass; they are effectively "
                  f"{effective}.")


# Suffixes a pipeline_name may carry, and the params_dict flag each one sets.
_PIPELINE_SUFFIXES = {'rct': ('recenter', True), 'slda': ('lda_shrinkage', 'auto')}


def _normalize_pipeline_name(params_dict):
    """Split a pipeline_name like 'ts+lda+slda+rct' into a base name and its flags.

    WHY THE NAME AND NOT JUST THE FLAGS. `recenter` and `lda_shrinkage` work perfectly
    well as their own params keys, and still do - this changes nothing about them. But
    pipeline_name is the ONLY one of the three that reaches disk: the per-subject
    metric filenames are built from it (group_analysis._save_subject_metrics), and the
    group JSONs are MERGED rather than replaced. So a recentered batch run and a plain
    one would land in the same files and silently average together. Saying it in the
    name is what keeps two configurations apart without forking LABEL, which would
    also fork the multi-GB epoch cache for byte-identical epochs.

    Returns the base name; sets the flags on a COPY of params_dict, which the caller
    uses from there on. An explicit flag already in params_dict wins, so a cell that
    sets recenter=True keeps working whatever the name says.
    """
    name = params_dict['pipeline_name']
    base = name.split('+')
    flags = {}
    while len(base) > 1 and base[-1] in _PIPELINE_SUFFIXES:
        key, value = _PIPELINE_SUFFIXES[base.pop()]
        flags[key] = value
    if not flags:
        return name, params_dict
    # An unknown suffix is left on the base name, so 'ts+lda+rtc' reaches the branch
    # table and raises there rather than quietly running a plain ts+lda under a name
    # that claims to be recentered.
    updated = dict(params_dict)
    for key, value in flags.items():
        updated.setdefault(key, value)      # an explicit params entry wins
    return '+'.join(base), updated



# Pipelines that build CSP without shrinkage. CenterMode 'trial' re-references each
# trial to its own channel mean, which drops the covariance rank by exactly one - an
# unshrunk SCM is then singular (min eigenvalue ~-8e-29, condition ~4e289) and CSP's
# generalized eigenproblem is undefined. It does not raise; it returns garbage
# filters, which is why this refuses rather than warns. Every other pipeline here
# already estimates with 'oas', which handles the deficiency (condition ~1e4).
UNREGULARIZED_PIPELINES = ('csp+svm', 'csp_ovo+svm')


def _refuse_unregularized_on_trial_car(classifier_name, params_dict):
    """Raise if an unshrunk CSP pipeline meets the rank-deficient 'trial' variant."""
    if classifier_name not in UNREGULARIZED_PIPELINES:
        return
    if params_dict.get('CenterMode') != 'trial' or not params_dict.get('CenterByClass'):
        return
    raise ValueError(
        f"pipeline {classifier_name!r} builds CSP with reg=None, and CenterMode "
        f"'trial' (the 'trial' epoch variant) leaves the covariances rank-deficient "
        f"by one, so the eigenproblem is singular and the filters are meaningless. "
        f"Use a shrunk pipeline - 'csp+lda', 'csp_ovo+lda', 'ts+FGDA', 'fbcsp+lda' - "
        f"or pass reg='oas' at that call site. Do NOT drop a channel to restore the "
        f"rank: the epoch variants must stay channel-aligned "
        f"(analysis_common._assert_variants_aligned).")

def build_classifier(params_dict):
    """The UNFITTED estimator for ``params_dict['pipeline_name']``: ``(clf, csp, lda)``.

    Split out of classifier_training so a caller can wrap the pipeline before fitting
    it - a hyperparameter search (src/benchmark.py) needs the unfitted estimator to
    clone per inner fold. classifier_training is this plus the label mapping and the
    fit, so every existing caller gets the identical pipeline it always did.

    ``csp`` and ``lda`` are the step objects inside ``clf`` where a branch exposes
    them (None otherwise); they are fitted exactly when ``clf`` is.
    """
    curr_classifier_name, params_dict = _normalize_pipeline_name(params_dict)
    _refuse_unregularized_on_trial_car(curr_classifier_name, params_dict)
    csp = lda = None
    if curr_classifier_name=='csp+lda':  
        #define the classifier components:  
        lda = _make_lda(params_dict)
        csp = CSP(n_components=params_dict['n_components'], reg='oas', log=True, norm_trace=True)
        scaler = StandardScaler() 
        #define the pipeline: 
        clf = Pipeline([('csp',csp),('scaler', scaler), ('classifier_LDA',lda)])
    elif curr_classifier_name in ('eegnet', 'shallowfbcspnet'):
        # A braindecode convnet. Worth reaching for only when the training set is the
        # pooled cohort (src/cross_subject.py) - a few hundred within-subject trials
        # will not train one, and the Riemannian pipelines beat it comfortably there.
        # Fixed input width, so train and predict windows must be the same length:
        # this does not go through the sliding-window runners.
        clf = BraindecodeClassifier(
            model='EEGNetv4' if curr_classifier_name == 'eegnet' else 'ShallowFBCSPNet',
            sfreq=float(params_dict.get('sfreq') or DEFAULT_SFREQ),
            resample_to=params_dict.get('dl_resample_to', 128.0),
            n_epochs=params_dict.get('dl_epochs', 100),
            batch_size=params_dict.get('dl_batch_size', 64),
            lr=params_dict.get('dl_lr', 1e-3))
    elif curr_classifier_name=='csp+svm':
        #define the classifier components:  
        csp = CSP(n_components=params_dict['n_components'], reg=None, log=True, norm_trace=False)
        #define the pipeline: 
        clf = Pipeline([('csp',csp), ('ovo_svm', OneVsOneClassifier(SVC(kernel='linear', random_state=42)))])
    elif curr_classifier_name=='ts+lda':
        #define the classifier components:  
        cov = Covariances(estimator="oas")
        ts = TangentSpace()
        scaler = StandardScaler() 
        lda = _make_lda(params_dict)
        #define the pipeline:
        # params_dict['recenter'] inserts the unsupervised session recentering between
        # the covariances and the tangent space; off by default, so this is the
        # historical pipeline unchanged.
        steps = [('cov', cov)]
        if params_dict.get('recenter'):
            steps.append(('recenter', RiemannianRecentering()))
        clf = Pipeline(steps + [('ts', ts), ('scaler', scaler), ('LDA', lda)])
    elif curr_classifier_name == 'ts+FGDA':
        steps = [('cov', Covariances(estimator="oas"))]
        if params_dict.get('recenter'):
            # Before FGDA on purpose: FGDA fits its discriminative filtering in the
            # tangent space at the batch's own mean, so recentring first is what makes
            # that filtering comparable across sessions.
            steps.append(('recenter', RiemannianRecentering()))
        clf = Pipeline(steps + [
            ('fgda', FGDA(metric='riemann', tsupdate=False)),
            ('ts', TangentSpace()),
            ('scaler', StandardScaler()),
            ('lda', _make_lda(params_dict))
        ])

    elif curr_classifier_name == 'dpca+ts+lda':
        # ts+FGDA with a dPCA rank cut in front of it. The tangent space is
        # n(n+1)/2 wide, so the saving is quadratic: 36 channels -> 666 features,
        # 12 dPCA components -> 78. See DemixedPCASpatialFilter for why the filter is
        # fitted on the envelope and applied to the voltage, and why this pipeline is
        # only meaningful on the uncentered epoch variant.
        steps = [('dpca', DemixedPCASpatialFilter(
            n_components=params_dict.get('dpca_n_components', 12),
            sfreq=params_dict.get('sfreq', DEFAULT_SFREQ),
            lam=params_dict.get('dpca_lambda', 'auto'),
            smooth_s=params_dict.get('dpca_smooth_s', 0.2),
            # Read from the params rather than inferred: by the time the array reaches
            # here the per-class mean removal has already happened in preprocessing and
            # nothing in X says so. CenterMode is half of that answer - only the 'class'
            # recipe zeroes the condition marginalization. Grand-mean centering removes
            # the condition-INDEPENDENT mean, which is a step dPCA takes internally
            # anyway, so it must not trip the guard.
            center_by_class=(bool(params_dict.get('CenterByClass', False))
                             and params_dict.get('CenterMode', 'class') == 'class'))),
            ('cov', Covariances(estimator="oas"))]
        if params_dict.get('recenter'):
            steps.append(('recenter', RiemannianRecentering()))
        clf = Pipeline(steps + [
            ('fgda', FGDA(metric='riemann', tsupdate=False)),
            ('ts', TangentSpace()),
            ('scaler', StandardScaler()),
            ('lda', _make_lda(params_dict))
        ])

    elif curr_classifier_name == 'MDM':
        clf = Pipeline([
            ('cov', Covariances(estimator="oas")),
            ('mdm', MDM(metric=dict(mean="riemann", distance="riemann")))
        ])

    elif curr_classifier_name == 'FgMDM':
        clf = Pipeline([
            ('cov', Covariances(estimator="oas")),
            ('fgmdm', FgMDM(metric='riemann', tsupdate=False, n_jobs=1))
        ])
    elif curr_classifier_name=='csp_ovo+lda':
        pairwise_csp = PairwiseCSP(n_components=params_dict['n_components'], reg='oas', log=True, norm_trace=True)
        scaler = StandardScaler()
        lda = _make_lda(params_dict)
        clf = Pipeline([('pairwise_csp', pairwise_csp), ('scaler', scaler), ('classifier_LDA', lda)])
    elif curr_classifier_name=='csp_ovo+svm':
        pairwise_csp = PairwiseCSP(n_components=params_dict['n_components'], reg=None, log=True, norm_trace=False)
        clf = Pipeline([('pairwise_csp', pairwise_csp), ('ovo_svm', OneVsOneClassifier(SVC(kernel='linear', random_state=42)))])
    elif curr_classifier_name=='fbcsp+lda':
        # FBCSP, Ang et al. 2008: a band-pass bank, CSP per band, mutual-information
        # selection of the few features that carry the class, then LDA. The selection
        # is the method - without it the bands that carry nothing dilute the ones that
        # do, which is what this branch used to do.
        #
        # Like fbrk+svm this takes the ordinary 3-D (trials, ch, times) array and makes
        # the band axis inside the pipeline. The filter_bank_epochs route it used to
        # need was reachable from one notebook cell, and that cell read a name no cell
        # defined, so this pipeline could not run at all.
        sfreq = float(params_dict.get('sfreq') or DEFAULT_SFREQ)
        bands = params_dict.get('filters_bands') or FBCSP_BANDS_DEFAULT
        _warn_bands_outside_passband(bands, params_dict)
        # moabb is an optional extra (requirements-optional.txt); only this pipeline
        # needs its FilterBank wrapper, so the import lives here.
        from moabb.pipelines.utils import FilterBank
        clf = Pipeline([
            ('fbank', BandPassFilterBank(bands=bands, sfreq=sfreq)),
            # One CSP per class per band (one-vs-rest), then MIBIF inside each class.
            ('fbcsp', FBCSPFeatures(
                n_components=params_dict.get('n_components_fbcsp', 4),
                k=params_dict.get('fbcsp_k', 4), reg='oas')),
            ('scaler', StandardScaler()),
            ('classifier_LDA', _make_lda(params_dict)),
        ])
    elif curr_classifier_name=='fbrk+svm':
        # FBRK-SVM, Zhang & Chen 2022 (ITM Web Conf. 47 02013): a bank of band-passes,
        # an OAS-shrunk covariance per band, each projected to its own tangent space,
        # the half-vectorised tangent vectors concatenated, then one SVM.
        # Unlike 'fbcsp+lda' this takes the ordinary 3-D (trials, ch, times) array -
        # BandPassFilterBank makes the 4th axis inside the pipeline - so it needs no
        # filter_bank_epochs and works wherever classifier_training is called.
        sfreq = float(params_dict.get('sfreq') or DEFAULT_SFREQ)
        bands = params_dict.get('fbrk_bands') or FBRK_BANDS_INBAND
        _warn_bands_outside_passband(bands, params_dict)
        clf = Pipeline([
            ('fbank', BandPassFilterBank(bands=bands, sfreq=sfreq)),
            # pyriemann's TangentSpace IS the paper's Riemannian kernel: it whitens by
            # the training set's Riemannian mean (the reference point C_t, eq. 7) and
            # half-vectorises the matrix logarithm (eq. 8).
            ('fbrk', FilterBank(make_pipeline(Covariances(estimator='oas'),
                                              TangentSpace(metric='riemann')))),
            ('scaler', StandardScaler()),
            # SVC is one-vs-one internally, so no OneVsOneClassifier wrapper. Linear
            # because the concatenated feature vector is n_bands * n_ch*(n_ch+1)/2
            # wide - ~4000 for 36 channels and 6 bands - against a few hundred trials.
            # In that regime the training folds come out perfectly separable, every
            # sample is a support vector and the dual coefficients sit far below the
            # box constraint, so svm_C is inert: sweeping it 0.01 -> 100 measurably
            # changes nothing (identical coef_ and predictions). Narrow the feature
            # count - fewer bands, fewer channels - before reaching for C. An rbf
            # kernel scored worse than linear on every subject tried.
            # probability=False keeps the fit cheap; decision_function still works,
            # which is what the precision-recall plots use. Turn it on for a model
            # destined for a live loop that reads predict_proba - it costs an internal
            # 5-fold Platt calibration on every fit.
            ('svm', SVC(kernel=params_dict.get('svm_kernel', 'linear'),
                        C=params_dict.get('svm_C', 1.0),
                        probability=params_dict.get('svm_probability', False),
                        random_state=42)),
        ])
    elif curr_classifier_name == 'ts+lr':
        # Tangent space + L2 logistic regression: MOABB's TS+LR, the strongest
        # general-purpose Riemannian baseline in its MI benchmarks. The same features
        # as ts+lda, a different linear classifier. C is the one hyperparameter that
        # matters - 666 tangent features against ~130 trials is the regime where the
        # penalty does the work - so src/benchmark.py tunes it in an inner CV on the
        # training fold; 'lr_C' is the untuned value. No class weighting, so the
        # priors are the empirical ones, as they are for every LDA here.
        clf = Pipeline([
            ('cov', Covariances(estimator="oas")),
            ('ts', TangentSpace()),
            ('scaler', StandardScaler()),
            ('lr', LogisticRegression(C=params_dict.get('lr_C', 1.0), max_iter=1000)),
        ])
    else:
        raise Exception(f'the requested classifier is not defined in "run_windowed_classification_on_fold": {curr_classifier_name}')
    return clf, csp, lda


def classifier_training(fold_train_data_x,fold_train_data_y,params_dict, BinaryClassification = False):
    #note that this is currently the  function that really does the classification and extracts the performance measure (the previous calls to run_lda.... for example, are just tests)
    clf, csp, lda = build_classifier(params_dict)

    #get string labels instead of numeric (so the classifier will have an informative clf.classes_ )
    triggers_label_dict={val:key for key,val in params_dict['events_trigger_dict'].items()} 
    fold_train_data_y_labels=np.array([triggers_label_dict[cur_y] for cur_y in fold_train_data_y])  
    A, B , C = 'RightHand','LeftHand', 'MiddleHand'  # Replace with actual trigger names/values
    combined_labels_train = np.array(['motor_imagery' if label in [A, B,C] else label for label in fold_train_data_y_labels])
    
    
    # Define class weights based on class distribution
    if BinaryClassification:
        clf.fit(fold_train_data_x, combined_labels_train)
    else:
        clf.fit(fold_train_data_x, fold_train_data_y_labels)
    # running classifier: test classifier on sliding window
    return clf,csp,lda

def compute_block_weights(block_epoch_counts, alpha=0.7):
    """Compute per-trial sample weights with exponential decay over blocks.

    More recent blocks receive higher weight. Weights are normalised so that
    the mean weight equals 1.0 (preserves the effective sample size signal).

    Parameters
    ----------
    block_epoch_counts : list of int
        Number of trials in each block, in chronological order.
        e.g. [20, 18, 22] for 3 blocks.
    alpha : float in (0, 1)
        Decay factor. Older blocks are weighted by alpha^k where k is the
        number of blocks ago. alpha=1.0 means equal weights (no decay).

    Returns
    -------
    sample_weight : np.ndarray, shape (sum(block_epoch_counts),)
    """
    n_blocks = len(block_epoch_counts)
    weights = []
    for k, n_trials in enumerate(block_epoch_counts):
        block_age = n_blocks - 1 - k
        w = alpha ** block_age
        weights.extend([w] * n_trials)
    sample_weight = np.array(weights, dtype=float)
    sample_weight /= sample_weight.mean()
    return sample_weight


def resample_by_weights(X, y, sample_weight, random_state=42):
    """Resample a dataset by duplicating trials proportional to their weights.

    Model-agnostic alternative to sample_weight — works with any estimator.
    Total dataset size is approximately preserved (exactly preserved when all
    weights are equal).

    Per-trial duplicate counts use stochastic rounding: floor(norm_weight)
    copies, plus one more with probability equal to the fractional part.
    This is unbiased (E[count] == norm_weight) and reduces to an exact,
    deterministic 1-copy-each pass-through when weights are uniform.

    NOTE: an earlier version of this function instead took floor(norm_weight)
    copies and then deterministically topped up the exact remainder count by
    giving one extra copy to the highest-fraction trials. For weights close to
    1.0 (e.g. mean-normalised exponential block-decay weights with few
    blocks), every count floored to 0 or 1 and that top-up step always ended
    up handing back out exactly the deficit it created — silently collapsing
    to "1 copy each" regardless of the actual weight values. Independent
    per-trial stochastic rounding avoids that collapse.

    Parameters
    ----------
    X : np.ndarray, shape (n_trials, ...)
    y : np.ndarray, shape (n_trials,)
    sample_weight : np.ndarray, shape (n_trials,)
    random_state : int

    Returns
    -------
    X_resampled, y_resampled : np.ndarray
    """
    rng = np.random.default_rng(random_state)
    n = len(y)
    norm_weights = sample_weight / sample_weight.sum() * n
    counts = np.floor(norm_weights).astype(int)
    fractions = norm_weights - counts
    counts = counts + (rng.random(n) < fractions).astype(int)
    indices = np.repeat(np.arange(n), counts)
    rng.shuffle(indices)
    return X[indices], y[indices]


def assert_same_label_space(y, classes):
    diff = np.setdiff1d(np.unique(y), classes)
    assert diff.size == 0, f"Test labels {diff.tolist()} not in trained classes {classes.tolist()}"
def run_windowed_pretrained_classifier(clf, x_uncropped, y, w_start, w_length, verbose=False,
                                       collect=None):
    """``collect``, when a list, receives each window's predicted labels in window order -
    the per-trial record that vote and latency metrics need, at no extra predict call."""
    scores_per_time_window = []
    confusion_matrices_per_window = []
    classes = np.array(clf.classes_)
    if verbose:
        print("Class order in confusion matrix:", classes)

    # Sanity: label space match
    assert_same_label_space(y, classes)

    for n in w_start:
        fold_data = _slice_window_block(x_uncropped, n, w_length)  # keeps rank consistent
        y_pred = clf.predict(fold_data)
        if collect is not None:
            collect.append(np.asarray(y_pred))
        scores_per_time_window.append(np.mean(y_pred == y))
        cm = confusion_matrix(y, y_pred, labels=classes)
        confusion_matrices_per_window.append((cm, classes))

    return scores_per_time_window, confusion_matrices_per_window
def _slice_window_block(x4, start, length):
    # x4 expected: (epochs, ch, T, filters)  or (epochs, ch, T) -> promote to 4D
    if x4.ndim == 3:
        x4 = x4[..., None]  # add filterbank dim
    window = x4[:, :, start:start+length, :]          # (E, C, L, F)
    if window.shape[-1] == 1:
        window = window[..., 0]                       # back to (E, C, L) if no FB
    return window

ALIGN_MIN_TRIALS = 10   # +drct: fewer training trials in a recording -> pooled reference
                        # (the benchmark's MIN_RECORDING_TRIALS; kept equal on purpose)


def run_windowed_classification_aug_cv(epochs, epochs_cropped, cv_split, params_dict, BinaryClassification=False, labels_override=None,
                                       recording=None, align_log=None, collect=None,
                                       held_out_refs=None):
    """
    Train-and-evaluate windowed classifiers with in-fold augmentation, avoiding leakage.

    epochs:            MNE Epochs (UNCROPPED) used for windowed testing (x_test_uncropped)
    epochs_cropped:    MNE Epochs (CROPPED)  used for training/augmentation source
    cv_split:          iterable of (train_idx, test_idx)
    params_dict:       dict with keys:
                       - 'augmentation_params': {'win_len': seconds, 'win_step': seconds}
                       - 'windowed_prediction_params': {'win_len': seconds, 'win_step': seconds}
                       - 'epoch_tmin': float
                       - 'pipeline_name', etc. (used by classifier_training)
                       - optionally 'binary_positive_classes' for BinaryClassification
                       - optionally 'align_by_recording' (+drct, below)
    BinaryClassification: bool
    recording:         per-trial recording id, required by 'align_by_recording': each
                       fold whitens every trial of recording r by M_r^-1/2, M_r being the
                       Riemannian mean of that recording's TRAINING crops
                       (benchmark_core.align_fold). No test sample enters a reference.
    align_log:         list; receives each fold's {recording: training trials | fallback}
    collect:           list; receives each fold's {'test_idx', 'y_pred'} with y_pred of
                       shape (n_windows, n_test_trials) - the per-trial predictions that
                       the scores and confusion matrices summarise - and 'n_train_crops',
                       the classifier's training rows per label after augmentation.
    held_out_refs:     +drct only: {test recording: (reference, log text)} for recordings
                       with no training rows (a held-out block's warm-up mean), used in
                       place of the pooled training mean (benchmark_core.align_fold).

    With none of these set, this is the historical code path unchanged.
    """
    from .preprocessing import augment_data

    augmentation_params = params_dict['augmentation_params']
    windowed_prediction_params = params_dict['windowed_prediction_params']
    win_len = float(windowed_prediction_params['win_len'])
    win_step = float(windowed_prediction_params['win_step'])

    # Pull data once
    epochs_cropped_data = epochs_cropped.get_data()  # training/augmentation view
    epochs_data = epochs.get_data()                  # windowed test view

    # ---------- Alignment & consistency checks ----------
    assert epochs.events.shape[0] == epochs_cropped.events.shape[0], "Epoch count mismatch"
    # Ensure identical trial order & labels (last col usually encodes event id)
    assert np.all(epochs.events[:, -1] == epochs_cropped.events[:, -1]), "Mismatch epochs vs epochs_cropped"

    # Use sfreq from the object you actually window (epochs)
    sfreq = epochs.info['sfreq']
    # Hand the real rate down: classifier_training only ever sees arrays, and
    # 'fbrk+svm' needs sfreq to place its filter bank. Copy, never mutate - the
    # caller's dict is shared across folds, subjects and modes.
    params_dict = {**params_dict, 'sfreq': sfreq}

    # Window params in samples
    w_length = int(round(sfreq * win_len))
    w_step_samp = int(round(sfreq * win_step))

    # Defensive: window step must be >= 1 and length must be <= trial length
    assert w_length > 0, f"win_len too small; got {win_len}s -> {w_length} samples"
    assert w_step_samp >= 1, f"win_step too small; got {win_step}s -> {w_step_samp} samples"
    assert epochs_data.shape[2] >= w_length, "Trials shorter than window length"

    # Start indices INCLUDING the last window that fits exactly
    # shape[2] = n_times; valid starts are [0 .. n_times - w_length]
    w_start = np.arange(0, epochs_data.shape[2] - w_length + 1, w_step_samp)

    scores_windows = []
    folds_confusion_matrices_per_window = []

    # ---------- Cross-validation ----------
    for train_idx, test_idx in cv_split:
        # Labels (ints) per fold
        _labels = labels_override if labels_override is not None else epochs_cropped.events[:, -1]
        y_train = _labels[train_idx]
        y_test  = _labels[test_idx]

        # Training features slice (support 3D or 4D with filterbanks)
        if epochs_cropped_data.ndim == 3:
            x_train_source = epochs_cropped_data[train_idx, :, :]
        elif epochs_cropped_data.ndim == 4:
            x_train_source = epochs_cropped_data[train_idx, :, :, :]
        else:
            raise ValueError(f"Unexpected epochs_cropped_data ndim={epochs_cropped_data.ndim}")

        x_test_uncropped = epochs_data[test_idx, ...]

        # --- +drct: per-recording references from this fold's TRAINING crops only ---
        if params_dict.get('align_by_recording'):
            if recording is None:
                raise ValueError("align_by_recording needs the per-trial `recording` ids")
            if x_train_source.ndim != 3:
                raise ValueError("align_by_recording supports (trials, ch, time) data only")
            from .benchmark_core import align_fold
            recording = np.asarray(recording)
            x_train_source, x_test_uncropped, fold_log = align_fold(
                x_train_source, recording[train_idx], x_test_uncropped, recording[test_idx],
                min_trials=ALIGN_MIN_TRIALS, held_out_refs=held_out_refs)
            if align_log is not None:
                align_log.append(fold_log)
        elif held_out_refs:
            raise ValueError("held_out_refs is a +drct reference; this pipeline does not align")

        # --- Augment TRAIN ONLY (no leakage) ---
        augmented_x, augmented_y = augment_data(augmentation_params, x_train_source, y_train, sfreq)

        # --- Fit classifier INSIDE the fold ---
        clf, _, _ = classifier_training(
            augmented_x,
            augmented_y,
            params_dict,
            BinaryClassification=BinaryClassification  # propagate flag correctly
        )

        # --- Windowed evaluation on the UNCROPPED TEST trials ---
        fold_predictions = [] if collect is not None else None
        curr_scores_windows, confusion_matrices_per_window = run_windowed_classification_on_fold(
            augmented_x,                 # (not used for predicting; kept for signature parity)
            augmented_y,                 # (same)
            x_test_uncropped,
            y_test,
            params_dict,
            w_start,
            w_length,
            clf,
            BinaryClassification=BinaryClassification,
            collect=fold_predictions
        )
        if collect is not None:
            codes, counts = np.unique(augmented_y, return_counts=True)
            collect.append({'test_idx': np.asarray(test_idx),
                            'y_pred': np.array(fold_predictions),
                            'n_train_crops': {int(c): int(n) for c, n in zip(codes, counts)}})

        scores_windows.append(curr_scores_windows)
        folds_confusion_matrices_per_window.append(confusion_matrices_per_window)


    
    # Window end times (s) relative to epoch_tmin — time when prediction is made after processing full window
    w_times = (w_start + w_length ) / sfreq + params_dict['epoch_tmin']
    
    return scores_windows, folds_confusion_matrices_per_window, w_times


def run_permutation_test(
    epochs,
    epochs_cropped,
    params_dict,
    n_permutations=100,
    score_method='majority_vote',
    eval_tmin=0.0,
    eval_tmax=5.0,
    BinaryClassification=False,
    random_state=None,
):
    """
    Validate classifier performance against a null distribution of shuffled labels.

    Runs the full CV pipeline N times with randomly permuted labels to build a
    null distribution, then computes a p-value as the fraction of permutations
    that matched or exceeded the true accuracy.

    Parameters
    ----------
    epochs : mne.Epochs          Uncropped epochs.
    epochs_cropped : mne.Epochs  Cropped epochs used for training.
    params_dict : dict           Pipeline configuration.
    n_permutations : int         Number of label shuffles. Default 100; use >=1000 for publication.
    score_method : str
        'majority_vote' (default) — uses run_full_epoch_classification_cv: majority vote across
            windows in [eval_tmin, eval_tmax], one prediction per trial. Matches what
            run_full_epoch_classification_cv returns and gives a score comparable to what you
            see when calling that function directly.
        'windowed_mean' — uses run_windowed_classification_aug_cv: mean accuracy across all
            windows and folds. Lower than majority_vote for the same data.
    eval_tmin : float  Start of the evaluation window (s, relative to event onset). Default 0.0.
    eval_tmax : float  End of the evaluation window (s). Default 5.0.
    BinaryClassification : bool  Passed through to the CV function.
    random_state : int or None   Seeds numpy RNG for reproducibility.

    Returns
    -------
    true_score : float           Scalar accuracy from real labels.
    perm_scores : np.ndarray     Shape (n_permutations,) — accuracy for each permuted run.
    p_value : float              (count >= true_score + 1) / (n_permutations + 1).
    """
    try:
        from tqdm.auto import tqdm as _tqdm
    except ImportError:
        from tqdm import tqdm as _tqdm

    if score_method not in ('majority_vote', 'windowed_mean'):
        raise ValueError(f"score_method must be 'majority_vote' or 'windowed_mean', got {score_method!r}")

    rng = np.random.default_rng(random_state)
    true_labels = epochs_cropped.events[:, -1].copy()
    X_for_split = epochs_cropped.get_data()

    def _run_and_score(cv_split_iter, labels_override=None):
        """Returns (scalar_score, fold_confusion_matrices or None)."""
        if score_method == 'majority_vote':
            fold_accs, fold_cms = run_full_epoch_classification_cv(
                epochs, epochs_cropped, cv_split_iter, params_dict,
                tmin=eval_tmin, tmax=eval_tmax,
                BinaryClassification=BinaryClassification,
                labels_override=labels_override,
            )
            return float(np.mean(fold_accs)), fold_cms
        else:
            scores_windows, fold_cms_per_window, w_times = run_windowed_classification_aug_cv(
                epochs, epochs_cropped, cv_split_iter, params_dict,
                BinaryClassification=BinaryClassification,
                labels_override=labels_override,
            )
            arr = np.array(scores_windows)
            lo, hi = eval_tmin, eval_tmax
            mask = (w_times >= lo) & (w_times <= hi)
            if not mask.any():
                raise ValueError(
                    f"No windows in [{lo}, {hi}] s. "
                    f"w_times range: [{w_times[0]:.2f}, {w_times[-1]:.2f}]"
                )
            return float(np.mean(arr[:, mask])), fold_cms_per_window

    print(f"Starting permutation test: {n_permutations} permutations × 10 CV folds "
          f"(score_method='{score_method}', eval window [{eval_tmin}, {eval_tmax}] s). "
          f"Expected runtime ≈ {n_permutations}× a single CV run.")

    cv_true = StratifiedShuffleSplit(10, test_size=0.2, random_state=42)
    true_score, true_fold_cms = _run_and_score(cv_true.split(X_for_split, true_labels))

    def _cms_to_flat(fold_cms):
        """Yield every (cm, classes) pair regardless of format (flat or windowed)."""
        for item in fold_cms:
            if isinstance(item, tuple) and isinstance(item[0], np.ndarray):
                yield item                          # majority_vote: (cm, classes)
            else:
                for sub in item:                    # windowed_mean: (cm, classes) per window
                    yield sub

    perm_scores = np.zeros(n_permutations)
    perm_cm_sum = None
    perm_classes = None
    for i in _tqdm(range(n_permutations), desc="Permutations", unit="perm"):
        perm_labels = rng.permutation(true_labels)
        cv_perm = ShuffleSplit(10, test_size=0.2, random_state=int(rng.integers(0, 2**31)))
        perm_scores[i], perm_fold_cms = _run_and_score(cv_perm.split(X_for_split), labels_override=perm_labels)
        for cm, classes in _cms_to_flat(perm_fold_cms):
            if perm_cm_sum is None:
                perm_cm_sum = cm.astype(float).copy()
                perm_classes = list(classes)
            else:
                perm_cm_sum += cm

    p_value = (np.sum(perm_scores >= true_score) + 1) / (n_permutations + 1)
    return true_score, perm_scores, p_value, true_fold_cms, perm_cm_sum, perm_classes


def run_windowed_classification_on_fold(fold_train_data_x,fold_train_data_y,fold_test_data_x_uncropped,fold_test_data_y,params_dict,w_start,w_length, clf, BinaryClassification = False, collect=None):
    triggers_label_dict={val:key for key,val in params_dict['events_trigger_dict'].items()}
    fold_test_data_y_labels=np.array([triggers_label_dict[cur_y] for cur_y in fold_test_data_y])
    if BinaryClassification:
        A, B , C = 'RightHand','LeftHand', 'MiddleHand'  # Replace with actual trigger names/values
        combined_labels_test = np.array(['motor_imagery' if label in [A, B, C] else label for label in fold_test_data_y_labels])
        fold_windowed_scores,confusion_matrices_per_window=run_windowed_pretrained_classifier(clf,fold_test_data_x_uncropped,combined_labels_test,w_start,w_length,collect=collect)
    else:
        fold_windowed_scores,confusion_matrices_per_window=run_windowed_pretrained_classifier(clf,fold_test_data_x_uncropped,fold_test_data_y_labels,w_start,w_length,collect=collect)
    return fold_windowed_scores,confusion_matrices_per_window


def sanity_check_trained_clf(trained_clf, epochs, params_dict, BinaryClassification=False):
    """
    Sanity-check a pre-trained classifier using the windowed prediction approach
    on the provided (uncropped) epochs — same method used in CV evaluation.

    Parameters
    ----------
    trained_clf : fitted sklearn Pipeline / classifier
        The classifier to evaluate (e.g. from classifier_training()).
    epochs : mne.Epochs
        UNCROPPED epochs to evaluate on (the full trial length).
    params_dict : dict
        Must contain:
        - 'windowed_prediction_params': {'win_len': float, 'win_step': float}
        - 'epoch_tmin': float
        - 'events_trigger_dict': {str: int} mapping event names to trigger codes
    BinaryClassification : bool
        If True, collapse MI classes into a single 'motor_imagery' label.

    Returns
    -------
    scores_windows : list of float
        Accuracy at each time window.
    confusion_matrices_per_window : list of (cm, classes) tuples
        Confusion matrix and class labels at each time window.
    w_times : np.ndarray
        Time (in seconds, relative to epoch onset) for each window.
    """
    windowed_prediction_params = params_dict['windowed_prediction_params']
    win_len = float(windowed_prediction_params['win_len'])
    win_step = float(windowed_prediction_params['win_step'])

    sfreq = epochs.info['sfreq']
    epochs_data = epochs.get_data()

    w_length = int(round(sfreq * win_len))
    w_step_samp = int(round(sfreq * win_step))
    w_start = np.arange(0, epochs_data.shape[2] - w_length + 1, w_step_samp)

    # Map integer trigger codes to string labels
    triggers_label_dict = {val: key for key, val in params_dict['events_trigger_dict'].items()}
    y_labels = np.array([triggers_label_dict[code] for code in epochs.events[:, -1]])

    if BinaryClassification:
        A, B, C = 'RightHand', 'LeftHand', 'MiddleHand'
        y_labels = np.array(['motor_imagery' if label in [A, B, C] else label for label in y_labels])

    scores_windows, confusion_matrices_per_window = run_windowed_pretrained_classifier(
        trained_clf, epochs_data, y_labels, w_start, w_length
    )

    w_times = (w_start + w_length) / sfreq + params_dict['epoch_tmin']

    # Wrap in a list to match the CV output format (list of folds)
    return [scores_windows], [confusion_matrices_per_window], w_times


def evaluate_full_epoch(clf, epochs, params_dict, tmin=0.0, tmax=5.0, BinaryClassification=False):
    """
    Classify each trial using majority vote across all sliding windows within [tmin, tmax].

    The classifier sees the same window size it was trained on; the final
    per-trial label is decided by a majority vote across every window that
    fits inside the specified epoch range.  This gives one decision per
    trial rather than one score per time window.

    Parameters
    ----------
    clf : fitted sklearn pipeline / classifier
        Must expose `.predict()` and `.classes_`.
    epochs : mne.Epochs
        UNCROPPED epochs to evaluate on (must cover [tmin, tmax]).
    params_dict : dict
        Must contain:
        - 'windowed_prediction_params': {'win_len': float, 'win_step': float}
        - 'epoch_tmin': float  (start of the epoch relative to event onset)
        - 'events_trigger_dict': {str: int}
    tmin, tmax : float
        Time range in seconds, relative to event onset (t=0), to use for
        the majority vote.  Default 0–5 s (the MI execution window).
    BinaryClassification : bool
        Collapse MI classes into 'motor_imagery' if True.

    Returns
    -------
    accuracy : float
        Fraction of trials correctly classified by majority vote.
    cm_tuple : (np.ndarray, np.ndarray)
        (confusion_matrix, class_labels).
    trial_predictions : np.ndarray of str
        Majority-vote label for every trial.
    """
    windowed_prediction_params = params_dict['windowed_prediction_params']
    win_len = float(windowed_prediction_params['win_len'])
    win_step = float(windowed_prediction_params['win_step'])

    sfreq = epochs.info['sfreq']
    epoch_tmin = params_dict['epoch_tmin']
    epochs_data = epochs.get_data()

    # Convert tmin/tmax to sample indices relative to the start of the stored epoch
    start_sample = int(round((tmin - epoch_tmin) * sfreq))
    end_sample = int(round((tmax - epoch_tmin) * sfreq))
    start_sample = max(0, start_sample)
    end_sample = min(epochs_data.shape[2], end_sample)

    w_length = int(round(sfreq * win_len))
    w_step_samp = int(round(sfreq * win_step))

    w_start = np.arange(start_sample, end_sample - w_length + 1, w_step_samp)
    if len(w_start) == 0:
        raise ValueError(
            f"No windows fit in [{tmin}, {tmax}]s with win_len={win_len}s. "
            f"Sample range [{start_sample}, {end_sample}], w_length={w_length}."
        )

    # Map integer trigger codes to string labels
    triggers_label_dict = {val: key for key, val in params_dict['events_trigger_dict'].items()}
    y_labels = np.array([triggers_label_dict[code] for code in epochs.events[:, -1]])
    if BinaryClassification:
        A, B, C = 'RightHand', 'LeftHand', 'MiddleHand'
        y_labels = np.array(['motor_imagery' if lbl in [A, B, C] else lbl for lbl in y_labels])

    classes = np.array(clf.classes_)
    assert_same_label_space(y_labels, classes)

    # Collect per-trial predictions from every window → shape (n_windows, n_trials)
    all_window_preds = []
    for n in w_start:
        window_data = _slice_window_block(epochs_data, n, w_length)
        all_window_preds.append(clf.predict(window_data))

    all_window_preds = np.array(all_window_preds).T  # (n_trials, n_windows)

    # Majority vote: one label per trial (np.unique works on string arrays)
    trial_preds = np.array([
        vals[np.argmax(counts)]
        for vals, counts in (np.unique(row, return_counts=True) for row in all_window_preds)
    ])

    accuracy = float(np.mean(trial_preds == y_labels))
    cm = confusion_matrix(y_labels, trial_preds, labels=classes)

    return accuracy, (cm, classes), trial_preds


def run_full_epoch_classification_cv(epochs, epochs_cropped, cv_split, params_dict,
                                      tmin=0.0, tmax=5.0, BinaryClassification=False,
                                      labels_override=None):
    """
    CV loop that trains on the cropped window (with augmentation) and evaluates
    each test trial using majority vote across all windows in [tmin, tmax].

    Returns per-fold trial-level accuracy and confusion matrices rather than
    per-window scores.  Use this alongside (or instead of)
    run_windowed_classification_aug_cv when you want a single classification
    decision per epoch.

    Parameters
    ----------
    epochs : mne.Epochs
        UNCROPPED epochs (used for test evaluation).
    epochs_cropped : mne.Epochs
        CROPPED epochs (used for training / augmentation).
    cv_split : iterable of (train_idx, test_idx)
    params_dict : dict
        Same structure as for run_windowed_classification_aug_cv.
    tmin, tmax : float
        Epoch range (seconds, relative to event onset) to use for the
        majority-vote classification.  Default 0–5 s.
    BinaryClassification : bool

    Returns
    -------
    fold_accuracies : list of float
        One accuracy per CV fold.
    fold_confusion_matrices : list of (cm, classes)
        One confusion matrix per CV fold.
    """
    from .preprocessing import augment_data

    augmentation_params = params_dict['augmentation_params']
    windowed_prediction_params = params_dict['windowed_prediction_params']
    win_len = float(windowed_prediction_params['win_len'])
    win_step = float(windowed_prediction_params['win_step'])

    sfreq = epochs.info['sfreq']
    # Hand the real rate down: classifier_training only ever sees arrays, and
    # 'fbrk+svm' needs sfreq to place its filter bank. Copy, never mutate - the
    # caller's dict is shared across folds, subjects and modes.
    params_dict = {**params_dict, 'sfreq': sfreq}
    epoch_tmin = params_dict['epoch_tmin']

    epochs_data = epochs.get_data()
    epochs_cropped_data = epochs_cropped.get_data()

    assert epochs.events.shape[0] == epochs_cropped.events.shape[0], "Epoch count mismatch"
    assert np.all(epochs.events[:, -1] == epochs_cropped.events[:, -1]), "Label mismatch epochs vs epochs_cropped"

    w_length = int(round(sfreq * win_len))
    w_step_samp = int(round(sfreq * win_step))

    # Sample range for [tmin, tmax]
    start_sample = max(0, int(round((tmin - epoch_tmin) * sfreq)))
    end_sample = min(epochs_data.shape[2], int(round((tmax - epoch_tmin) * sfreq)))
    w_start_eval = np.arange(start_sample, end_sample - w_length + 1, w_step_samp)

    if len(w_start_eval) == 0:
        raise ValueError(
            f"No windows fit in [{tmin}, {tmax}]s with win_len={win_len}s."
        )

    triggers_label_dict = {val: key for key, val in params_dict['events_trigger_dict'].items()}

    fold_accuracies = []
    fold_confusion_matrices = []

    for train_idx, test_idx in cv_split:
        _labels = labels_override if labels_override is not None else epochs_cropped.events[:, -1]
        y_train = _labels[train_idx]
        y_test = _labels[test_idx]

        if epochs_cropped_data.ndim == 3:
            x_train_source = epochs_cropped_data[train_idx]
        else:
            x_train_source = epochs_cropped_data[train_idx]

        augmented_x, augmented_y = augment_data(augmentation_params, x_train_source, y_train, sfreq)

        clf, _, _ = classifier_training(augmented_x, augmented_y, params_dict,
                                        BinaryClassification=BinaryClassification)

        x_test = epochs_data[test_idx]
        y_test_labels = np.array([triggers_label_dict[c] for c in y_test])
        if BinaryClassification:
            A, B, C = 'RightHand', 'LeftHand', 'MiddleHand'
            y_test_labels = np.array(['motor_imagery' if lbl in [A, B, C] else lbl
                                       for lbl in y_test_labels])

        classes = np.array(clf.classes_)
        assert_same_label_space(y_test_labels, classes)

        # Collect window predictions for test trials
        all_window_preds = []
        for n in w_start_eval:
            window_data = _slice_window_block(x_test, n, w_length)
            all_window_preds.append(clf.predict(window_data))

        all_window_preds = np.array(all_window_preds).T  # (n_test_trials, n_windows)

        trial_preds = np.array([
            vals[np.argmax(counts)]
            for vals, counts in (np.unique(row, return_counts=True) for row in all_window_preds)
        ])

        fold_acc = float(np.mean(trial_preds == y_test_labels))
        cm = confusion_matrix(y_test_labels, trial_preds, labels=classes)

        fold_accuracies.append(fold_acc)
        fold_confusion_matrices.append((cm, classes))

    return fold_accuracies, fold_confusion_matrices


def run_adaptive_cv(all_epochs, adaptive_block_epochs, cv_split, params_dict,
                    alpha=0.7, tmin=0.0, tmax=5.0, BinaryClassification=False):
    """
    CV evaluation for the co-adaptive classifier with block-weighted training.

    Replicates the block-weighted augment-and-resample training from the online
    retraining cell inside a proper CV loop so each test fold is held out from
    the weighted training set.

    Parameters
    ----------
    all_epochs : mne.Epochs
        Concatenation of all adaptive_block_epochs (same trial order, uncropped).
    adaptive_block_epochs : list of mne.Epochs
        One Epochs object per block, in chronological order.
    cv_split : iterable of (train_idx, test_idx)
    params_dict : dict
        Must contain 'classifier_window_s', 'classifier_window_e',
        'augmentation_params', 'windowed_prediction_params', 'epoch_tmin',
        'events_trigger_dict'.
    alpha : float
        Exponential decay factor (same value used in the online retraining cell).
    tmin, tmax : float
        Epoch range (s, relative to event onset) for majority-vote evaluation.
    BinaryClassification : bool

    Returns
    -------
    fold_accuracies : list of float
    fold_confusion_matrices : list of (cm, classes)
        Same format as run_full_epoch_classification_cv — one entry per fold.
    """
    from .preprocessing import augment_data

    block_counts = [len(e) for e in adaptive_block_epochs]
    sample_weight_all = compute_block_weights(block_counts, alpha=alpha)

    sfreq = all_epochs.info['sfreq']
    # Hand the real rate down: classifier_training only ever sees arrays, and
    # 'fbrk+svm' needs sfreq to place its filter bank. Copy, never mutate - the
    # caller's dict is shared across folds, subjects and modes.
    params_dict = {**params_dict, 'sfreq': sfreq}
    epoch_tmin = params_dict['epoch_tmin']

    epochs_data = all_epochs.get_data()
    epochs_cropped_data = all_epochs.copy().crop(
        tmin=params_dict['classifier_window_s'],
        tmax=params_dict['classifier_window_e']
    ).get_data()

    labels = all_epochs.events[:, -1]
    triggers_label_dict = {val: key for key, val in params_dict['events_trigger_dict'].items()}

    win_len = float(params_dict['windowed_prediction_params']['win_len'])
    win_step = float(params_dict['windowed_prediction_params']['win_step'])
    w_length = int(round(sfreq * win_len))
    w_step_samp = int(round(sfreq * win_step))

    start_sample = max(0, int(round((tmin - epoch_tmin) * sfreq)))
    end_sample = min(epochs_data.shape[2], int(round((tmax - epoch_tmin) * sfreq)))
    w_start_eval = np.arange(start_sample, end_sample - w_length + 1, w_step_samp)

    if len(w_start_eval) == 0:
        raise ValueError(f"No windows fit in [{tmin}, {tmax}]s with win_len={win_len}s.")

    fold_accuracies = []
    fold_confusion_matrices = []

    for train_idx, test_idx in cv_split:
        y_train = labels[train_idx]
        y_test = labels[test_idx]

        x_train_source = epochs_cropped_data[train_idx]
        train_weights = sample_weight_all[train_idx]

        augmented_x, augmented_y = augment_data(
            params_dict['augmentation_params'], x_train_source, y_train, sfreq
        )

        aug_factor = len(augmented_x) // len(x_train_source)
        remainder = len(augmented_x) % len(x_train_source)
        aug_weights = np.concatenate([
            np.tile(train_weights, aug_factor),
            train_weights[:remainder]
        ])
        aug_x_r, aug_y_r = resample_by_weights(augmented_x, augmented_y, aug_weights)

        clf, _, _ = classifier_training(aug_x_r, aug_y_r, params_dict,
                                        BinaryClassification=BinaryClassification)

        x_test = epochs_data[test_idx]
        y_test_labels = np.array([triggers_label_dict[c] for c in y_test])
        if BinaryClassification:
            A, B, C = 'RightHand', 'LeftHand', 'MiddleHand'
            y_test_labels = np.array(['motor_imagery' if lbl in [A, B, C] else lbl
                                      for lbl in y_test_labels])

        classes = np.array(clf.classes_)
        assert_same_label_space(y_test_labels, classes)

        all_window_preds = []
        for n in w_start_eval:
            window_data = _slice_window_block(x_test, n, w_length)
            all_window_preds.append(clf.predict(window_data))

        all_window_preds = np.array(all_window_preds).T
        trial_preds = np.array([
            vals[np.argmax(counts)]
            for vals, counts in (np.unique(row, return_counts=True) for row in all_window_preds)
        ])

        fold_acc = float(np.mean(trial_preds == y_test_labels))
        cm = confusion_matrix(y_test_labels, trial_preds, labels=classes)
        fold_accuracies.append(fold_acc)
        fold_confusion_matrices.append((cm, classes))

    return fold_accuracies, fold_confusion_matrices


def run_trial_count_sweep_cv(epochs, epochs_cropped, cv_split, params_dict,
                              n_trials_list=None,
                              n_repeats=5,
                              tmin=0.0, tmax=5.0,
                              BinaryClassification=False,
                              labels_override=None):
    """
    Learning curve sweep: vary the number of training trials and measure accuracy.

    For each value in n_trials_list, draws n_repeats stratified subsamples of that
    size from each CV fold's training set, trains the classifier, and evaluates on
    the same held-out test fold.  Averaging across folds and repeats yields a
    robust accuracy-vs-n_trials learning curve.

    The test set is held constant across all trial counts within each fold so that
    accuracy comparisons are apples-to-apples.

    Parameters
    ----------
    epochs : mne.Epochs
        UNCROPPED epochs used for test evaluation.
    epochs_cropped : mne.Epochs
        CROPPED epochs used for training / augmentation.
    cv_split : iterable of (train_idx, test_idx)
        Must be materialise-able (iterated multiple times internally).
    params_dict : dict
        Same structure as run_full_epoch_classification_cv.
    n_trials_list : list of int or None
        Trial counts to sweep over.  Defaults to [5, 10, 20, 30, 50, 80, 120].
    n_repeats : int
        Random draws per (fold, n_trials) pair.  Ignored when n_trials covers all
        available training data (no randomness).
    tmin, tmax : float
        Epoch range (seconds relative to event onset) for majority-vote evaluation.
    BinaryClassification : bool

    Returns
    -------
    sweep_results : dict
        Keyed by n_trials (int):
        {
          n_trials: {
            'all_accs': list[float],   # one entry per (fold x repeat)
            'mean_acc': float,
            'std_acc':  float,
            'sem_acc':  float,
          }
        }
    """
    from .preprocessing import augment_data
    from scipy.stats import sem as scipy_sem

    if n_trials_list is None:
        n_trials_list = [5, 10, 20, 30, 50, 80, 120]

    augmentation_params = params_dict['augmentation_params']
    windowed_prediction_params = params_dict['windowed_prediction_params']
    win_len = float(windowed_prediction_params['win_len'])
    win_step = float(windowed_prediction_params['win_step'])

    sfreq = epochs.info['sfreq']
    # Hand the real rate down: classifier_training only ever sees arrays, and
    # 'fbrk+svm' needs sfreq to place its filter bank. Copy, never mutate - the
    # caller's dict is shared across folds, subjects and modes.
    params_dict = {**params_dict, 'sfreq': sfreq}
    epoch_tmin = params_dict['epoch_tmin']

    epochs_data = epochs.get_data()
    epochs_cropped_data = epochs_cropped.get_data()

    assert epochs.events.shape[0] == epochs_cropped.events.shape[0], "Epoch count mismatch"
    assert np.all(epochs.events[:, -1] == epochs_cropped.events[:, -1]), "Label mismatch"

    w_length = int(round(sfreq * win_len))
    w_step_samp = int(round(sfreq * win_step))

    start_sample = max(0, int(round((tmin - epoch_tmin) * sfreq)))
    end_sample = min(epochs_data.shape[2], int(round((tmax - epoch_tmin) * sfreq)))
    w_start_eval = np.arange(start_sample, end_sample - w_length + 1, w_step_samp)

    if len(w_start_eval) == 0:
        raise ValueError(
            f"No windows fit in [{tmin}, {tmax}]s with win_len={win_len}s."
        )

    triggers_label_dict = {val: key for key, val in params_dict['events_trigger_dict'].items()}
    n_classes = len(params_dict['desired_events'])

    sweep_results = {n: {'all_accs': []} for n in n_trials_list}

    cv_list = list(cv_split)

    for fold_i, (train_idx, test_idx) in enumerate(cv_list):
        _labels = labels_override if labels_override is not None else epochs_cropped.events[:, -1]
        y_train_full = _labels[train_idx]
        y_test = _labels[test_idx]

        x_test = epochs_data[test_idx]
        y_test_labels = np.array([triggers_label_dict[c] for c in y_test])
        if BinaryClassification:
            A, B, C = 'RightHand', 'LeftHand', 'MiddleHand'
            y_test_labels = np.array(
                ['motor_imagery' if lbl in [A, B, C] else lbl for lbl in y_test_labels]
            )

        n_train_available = len(train_idx)

        for n_trials in n_trials_list:
            if n_trials < n_classes:
                # Cannot form a stratified sample with fewer trials than classes
                continue

            if n_trials >= n_train_available:
                # Use all available training data; repeats are identical so run once
                subsample_indices_list = [np.arange(n_train_available)]
            else:
                # Generate n_repeats independent stratified subsamples
                subsample_indices_list = []
                for rep_seed in range(n_repeats):
                    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_trials,
                                                 random_state=rep_seed)
                    sub_idx, _ = next(sss.split(np.zeros(n_train_available), y_train_full))
                    subsample_indices_list.append(sub_idx)

            for sub_idx in subsample_indices_list:
                x_sub = epochs_cropped_data[train_idx[sub_idx]]
                y_sub = y_train_full[sub_idx]

                augmented_x, augmented_y = augment_data(augmentation_params, x_sub, y_sub, sfreq)

                try:
                    clf, _, _ = classifier_training(augmented_x, augmented_y, params_dict,
                                                    BinaryClassification=BinaryClassification)
                except Exception as e:
                    print(f"  Fold {fold_i + 1}, n_trials={n_trials}: training failed ({e}), skipping")
                    continue

                classes = np.array(clf.classes_)
                assert_same_label_space(y_test_labels, classes)

                all_window_preds = []
                for n in w_start_eval:
                    window_data = _slice_window_block(x_test, n, w_length)
                    all_window_preds.append(clf.predict(window_data))

                all_window_preds = np.array(all_window_preds).T  # (n_test_trials, n_windows)
                trial_preds = np.array([
                    vals[np.argmax(counts)]
                    for vals, counts in (np.unique(row, return_counts=True) for row in all_window_preds)
                ])

                fold_acc = float(np.mean(trial_preds == y_test_labels))
                sweep_results[n_trials]['all_accs'].append(fold_acc)

        print(f"Fold {fold_i + 1}/{len(cv_list)} complete.")

    # Aggregate statistics across all folds and repeats
    for n_trials in n_trials_list:
        accs = sweep_results[n_trials]['all_accs']
        if len(accs) > 0:
            sweep_results[n_trials]['mean_acc'] = float(np.mean(accs))
            sweep_results[n_trials]['std_acc'] = float(np.std(accs))
            sweep_results[n_trials]['sem_acc'] = float(scipy_sem(accs))
        else:
            sweep_results[n_trials]['mean_acc'] = float('nan')
            sweep_results[n_trials]['std_acc'] = float('nan')
            sweep_results[n_trials]['sem_acc'] = float('nan')

    return sweep_results
