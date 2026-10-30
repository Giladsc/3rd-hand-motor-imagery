# Architecture

How the pipeline fits together, and the decisions inside it that are load-bearing.
Parameter-level reference lives in [QUICK_REFERENCE.md](QUICK_REFERENCE.md).

## The shape of the system

One preprocessing path serves two consumers — offline analysis and the online
decoder — and the whole design follows from keeping those two identical.

```mermaid
flowchart TD
    XDF[".xdf recordings"] --> PRE
    LSL["LSL stream (live)"] --> PRE

    subgraph PRE["src/preprocessing.py — shared by both paths"]
        M["load_montage<br/>REF → FCz"]
        R["apply_montage_and_reference<br/>+FCz · drop bads · average ref"]
        S["select_electrodes<br/>fixes the channel ORDER"]
        M --> R --> S
    end

    PRE --> OFF
    PRE --> ON

    subgraph OFF["Offline"]
        EP["epoch · balance · centre"] --> DEC["src/training.py<br/>Covariances → FGDA → TangentSpace → LDA<br/>(+ CSP, FBCSP, recentering)"]
        DEC --> ANL["windowed · full_epoch · session<br/>benchmark · held-out block (LORO)<br/>(src/analysis_common.py)"]
        EP --> TFR["tfr_batch → tfr_group → tfr_stats<br/>ERD/ERS + permutation tests · sensor_maps"]
    end

    subgraph ON["Online — src/live/"]
        GATE["gate_chunk"] --> CONTRACT["assert_channel_contract"]
        CONTRACT --> PRED["predict"] --> OUT["LSL markers → Unity"]
    end
```

The arrow that matters is the one feeding both `OFF` and `ON` from the same box.
`src/live/loop.py` does not reimplement referencing; it calls
`apply_montage_and_reference` and `select_electrodes` directly. A divergence
there would not raise — it would just make the model worse online than it tested
offline, with nothing in the logs to say why.

## Layout

| Path | Role |
|---|---|
| `src/preprocessing.py` | XDF import, montage, referencing, filtering, epoching, centering recipes, ASR, ICA/ICLabel, CSD |
| `src/training.py` | The Riemannian classifier stack, CSP/FBCSP, recentering, dPCA filters, deep-learning baselines |
| `src/evaluation.py` | Metrics, permutation tests, tangent-space interpretability plots |
| `src/analysis_common.py` | The contract the batch analyses share: caching, balancing, folds, ICA setup |
| `src/windowed_batch.py` | Accuracy as a function of time within the trial |
| `src/windowed_stats.py` | Real-time metrics: onset, trial votes, latency against a permutation null |
| `src/full_epoch_batch.py` | One cross-validated decision per trial |
| `src/session_batch.py` | Leave-one-recording-out |
| `src/protocol_eval.py` | One decoder under four protocols: within, within-matched, held-out recording, held-out subject |
| `src/benchmark.py`, `benchmark_core.py` | Nine pipelines on identical folds, with paired statistics and a pre-cue canary |
| `src/loro_windowed.py` | The online split replayed offline: calibration blocks 1–2 → feedback block 3 |
| `src/block_analysis.py` | Decoding block by block within the sitting |
| `src/bad_channels.py` | Cohort-wide bad-channel detection (runs in its own environment) |
| `src/tfr_batch.py` | Per-subject TFR/ERD-ERS, staged around a one-off human ICA review |
| `src/tfr_group.py` | Stage 4: descriptive group aggregates, time-binned maps, group dPCA |
| `src/tfr_stats.py` | Stage 5: ROI sign-flip and cluster permutation tests |
| `src/sensor_maps.py` | Exact sign-flip step-down max-\|t\| maps per contrast × band |
| `src/csp_interpret.py`, `csp_core.py` | Are CSP components sensorimotor or artefact? |
| `src/dpca.py`, `csd_cache.py`, `cross_subject.py` | Demixed PCA, a CSD copy of a cache, pooled leave-one-subject-out |
| `src/subject_ids.py` | Pseudonym ↔ recording-prefix registry |
| `src/live/` | The real-time decoder (see below) |
| `tools/check_identifiers.py` | Privacy gate over the files and the history |

## The online path

`src/live/` is a small package rather than one module because acquisition,
gating, decoding and publishing each have a different reason to change:

| Module | Role |
|---|---|
| `config.py` | `LiveConfig` — every tunable, so none are literals inside the loop |
| `sources.py` | `LSLSource` (amplifier) and `ReplaySource` (.xdf), one interface |
| `gating.py` | `gate_chunk` artifact rejection, `check_thresholds` decision logic |
| `decoder.py` | Loads the model/channels/params bundle; owns the channel contract |
| `loop.py` | The loop: acquire → buffer → reference → filter → gate → predict → publish |
| `__main__.py` | CLI |

Two properties are deliberate:

**Replay is not a simulation.** The `.xdf` was recorded from the same LSL stream,
so it carries the same 67 channels in the same order and units. `ReplaySource`
feeds them through the identical loop. A bug in preprocessing, gating or the
channel contract reproduces under `--replay`, which is what makes it useful for
debugging rather than just for demos.

**Filtering is causal.** `phase='forward'` everywhere in the online path. A
zero-phase filter needs future samples, which do not exist online — and using one
offline makes validation optimistic in a way that does not survive deployment. So
every offline analysis that makes a real-time claim (the windowed and held-out-block
runs) reads a causally filtered epoch cache too. The time-frequency analysis, which
makes no such claim, filters zero-phase.

### The channel contract

A classifier handed the right number of channels in the wrong order does not
fail. It returns confident nonsense, and online there is no ground truth to
catch it. So a model is never loaded alone: it comes as a bundle of classifier +
the channel list it was fit on + the `params_dict` that produced them, and
`Decoder.assert_channel_contract` compares the live montage against that list on
the first chunk and raises on any mismatch — membership *or* order.

The corollary is that the three artefacts must be re-dumped **together**. A model
paired with a stale channel list is exactly the failure the check exists for.

## Analysis decisions worth knowing

**Centering is a recipe, and each recipe has a leakage property.**
`preprocessing.center_epochs` subtracts a mean from every epoch, and `CenterMode`
decides which: the epoch's own class mean (`'class'`, the historical default), the
recording's grand mean (`'grand'`), the trial's own channel mean (`'trial'`), or
nothing. A class mean needs the trial's label, so the online loop cannot apply it,
and a model trained with it is served uncentered data in deployment. The batch
analyses therefore build a copy of every participant's epochs per recipe and pair
them into `<train>2<test>` modes (`c2c`, `c2u`, `u2u`, ...), with fold-local
variants that estimate the means from training trials only. That is where the cost
of a transform at inference time is measured; the mode letters are listed in
[QUICK_REFERENCE.md](QUICK_REFERENCE.md#centering-centerbyclass-centermode).

**A held-out block is the deployment-like split, within one sitting.**
Trial-level cross-validation puts trials from every recording in both train and
test folds. `session_batch` holds out whole recordings, and `loro_windowed` replays
the split the live system actually used: train on calibration blocks 1–2, decode
feedback block 3. Every participant's blocks were recorded in one sitting, 20–40
minutes apart, so these measure drift within a session, not transfer across days.

## Validation machinery

- **Pre-cue canary.** Every decoding analysis also scores windows that end before
  the cue, where no label information can exist. Above-chance accuracy there
  flags a leak.
- **Chance per participant.** Labels are permuted against the fixed held-out
  predictions. The test's false-positive rate is measured on the canary, which
  gives a calibrated threshold alongside the nominal one.
- **Paired comparisons.** Pipelines are compared on identical folds with exact
  sign-flip tests, max-statistic correction across each comparison family, and a
  sign test on the count of participants improving.
- **Exact sensor maps.** `sensor_maps` enumerates every one of the 2**(N-1)
  sign vectors rather than sampling them, so its p-values carry no Monte Carlo
  error.

## Reproducibility

Caches are fingerprinted against the parameters that produced them. Re-running a
stage under changed settings will not silently reuse a stale artefact:
`tfr_batch` refuses to proceed against an ICA review recorded under different
parameters, and `analysis_common` keys its output tree by the class set
(`Analysis/<label>/`) so two `desired_events` configurations cannot overwrite or
inherit from each other.

## Participant identifiers

Everything in the repository refers to participants as `S01`, `S02`, … (pilots
as `P01`, …). The map from a pseudonym to the identifier that names files in
`Recordings/` lives in `configs/subjects.local.json`, which is gitignored.
`src/subject_ids.py` is the only place that reads it, and it raises rather than
falling back — a silent fallback would look for `Recordings/S01_MI1.xdf`, find
nothing, and report an empty cohort instead of a missing registry entry.

Per-session notes (block overrides, recording start times) stay local the same
way. `tools/check_identifiers.py` reads the real identifiers from those local files
and fails if any of them, a home path, an e-mail address, a recording timestamp or
a stored notebook output reaches a tracked file or any commit.

---

## Reference Handling and the FCz Channel

The amplifier records with **FCz as the online reference**, so FCz is a physical
electrode but never appears in the XDF/LSL stream — the data carries only the 64
differential channels. `Montages/CACS-64_REF.bvef` names that position `REF`
(Theta=23, Phi=90).

`params_dict['AddRefChannel']` (**default `False`**) reconstructs it. When enabled,
FCz is re-added as a zero-filled channel *before* average referencing, so the
average reference leaves it holding `-(sum of every other channel)`, i.e.
`-(64/65) * mean(recorded channels)` — the estimated potential at the reference
site. `FC+C+CP+P` then yields **30 channels instead of 29**.

Three functions in `src/preprocessing.py` own this, and are called by **both** the
offline pipeline and the live-stream loop so the two cannot drift:

| Function | Role |
|---|---|
| `load_montage(current_path)` | Reads the .bvef and renames `REF` → `FCz`. The montage file itself is never modified. |
| `apply_montage_and_reference(inst, montage, params_dict)` | montage + optional FCz reconstruction + bad-electrode drop + average reference. Returns `(inst, elecs_to_drop)`. |
| `select_electrodes(inst, params_dict, elecs_to_drop)` | The pick list, single-sourced. Defines the channel *order* the classifier sees. |

### The step order is load-bearing

Inside `apply_montage_and_reference`: **`add_reference_channels` must run before
`set_montage`, and both before the average reference.**

- `add_reference_channels` refuses to run at all once an average-reference
  projection is active.
- It positions the new channel from an EEG dig point with `ident==0`. A
  bvef-derived montage has none, so if `set_montage` has already run, FCz's
  location is left **NaN** — silently, since MNE 1.6 emits no catchable warning.
  You only discover it when `compute_current_source_density` dies with
  `Zero or infinite position found in chs`.

The regression check is therefore on the *location*, not on a warning: after
preprocessing, `raw.info['chs'][idx]['loc'][:3]` for FCz must be finite and
non-zero (it should be `(0, 37.1, 87.4)` mm).

### Why this is safe online

Average referencing is per-time-sample and purely spatial, so the reconstructed
FCz is **bit-identical** whether computed over a whole recording or a 55-sample
live chunk — verified against a single recording with `np.array_equal`. What must
match between training and inference is the channel *set* at referencing time,
which is exactly what calling the shared helper from both places guarantees.

### Caveats

- **FCz is not an independent measurement.** It is the common-mode estimate, so
  against the *full* 64-channel set it adds no information to a linear model. It
  adds real information only to a channel subset, where it carries the aggregate
  of the electrodes the subset excludes.
- **Rank.** After average referencing the 65-channel set is exactly rank 64
  (`FCz = -Σ(others)`). Picking a 30-of-65 subset is generically full rank and
  safe. Anything consuming the *full* set is not: `CSP(reg=None)`,
  `Covariances(estimator='scm'|'lwf')`, ICA (pass `n_components ≤ 64`), and
  `compute_covariance` (pass `rank='info'`).
- **Artifact compatibility.** Existing models and TFR caches were built on 29
  channels. Enabling the flag requires retraining, and model, channel list and
  `params_dict` must be re-dumped **together** — `src/live/decoder.py` loads all
  three and asserts they agree.
- **ICA breaks the identity.** After component removal `FCz = -Σ(others)` no
  longer holds unless the average reference is re-applied post-ICA. Keep the flag
  off for the ICA path.

Currently enabled only in `notebooks/Main_Experiment.ipynb`.
`Main_Experiment_ICA.ipynb`, `TFR_Analysis.ipynb` and `src/tfr_batch.py` do not
set it and are bit-for-bit unaffected.
