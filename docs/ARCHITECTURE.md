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
        EP["epoch · balance · centre"] --> DEC["src/training.py<br/>Covariances → FGDA → TangentSpace → LDA"]
        DEC --> ANL["windowed · full_epoch · session<br/>(src/analysis_common.py)"]
        EP --> TFR["tfr_batch → tfr_group → tfr_stats<br/>ERD/ERS + permutation tests"]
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
| `src/preprocessing.py` | XDF import, montage, referencing, filtering, epoching, CSD, ICA helpers |
| `src/training.py` | The Riemannian classifier stack, plus deep-learning baselines |
| `src/evaluation.py` | Metrics, permutation tests, tangent-space interpretability plots |
| `src/analysis_common.py` | The contract the three batch analyses share: caching, balancing, folds |
| `src/windowed_batch.py` | Accuracy as a function of time within the trial |
| `src/full_epoch_batch.py` | One cross-validated decision per trial |
| `src/session_batch.py` | Leave-one-recording-out — the deployment-realistic split |
| `src/tfr_batch.py` | Per-subject TFR/ERD-ERS, staged around a one-off human ICA review |
| `src/tfr_group.py` | Stage 4: descriptive group aggregates |
| `src/tfr_stats.py` | Stage 5: ROI sign-flip and cluster permutation tests |
| `src/subject_ids.py` | Pseudonym ↔ recording-prefix registry |
| `src/live/` | The real-time decoder (see below) |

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

**Filtering is causal.** `phase='forward'` everywhere. A zero-phase filter needs
future samples, which do not exist online — and using one offline makes
validation optimistic in a way that does not survive deployment.

### The channel contract

A classifier handed the right number of channels in the wrong order does not
fail. It returns confident nonsense, and online there is no ground truth to
catch it. So a model is never loaded alone: it comes as a bundle of classifier +
the channel list it was fit on + the `params_dict` that produced them, and
`Decoder.assert_channel_contract` compares the live montage against that list on
the first chunk and raises on any mismatch — membership *or* order.

The corollary is that the three artefacts must be re-dumped **together**. A model
paired with a stale channel list is exactly the failure the check exists for.

## Two analysis decisions worth knowing

**`CenterByClass` is label-dependent.** `EEG_Preprocessing` subtracts from each
epoch the mean of its own class, computed per recording. You must know a trial's
class to centre it — so the online loop cannot apply it, and a model trained with
it on is served uncentered data in deployment. The batch analyses therefore build
both a centered and an uncentered copy of every participant's epochs and pair
them into `<train>2<test>` modes (`c2c`, `c2u`, `u2c`, `u2u`), which is where the
cost of that transform at inference time is actually measured.

**Leave-one-recording-out is the honest split.** Trial-level cross-validation
puts trials from every recording in both train and test folds, so it measures
nothing about the situation the live system is always in: a session it has never
seen. `session_batch` holds out whole recordings, and reports the gap between the
two.

## Reproducibility

Caches are fingerprinted against the parameters that produced them. Re-running a
stage under changed settings will not silently reuse a stale artefact:
`tfr_batch` refuses to proceed against an ICA review recorded under different
parameters, and `analysis_common` keys its output tree by the class set
(`Analysis/<label>/`) so two `desired_events` configurations cannot overwrite or
inherit from each other.

## Participant identifiers

Everything in the repository refers to participants as `S01`, `S02`, … The map
from a pseudonym to the identifier that names files in `Recordings/` lives in
`configs/subjects.local.json`, which is gitignored. `src/subject_ids.py` is the
only place that reads it, and it raises rather than falling back — a silent
fallback would look for `Recordings/S01_MI1.xdf`, find nothing, and report an
empty cohort instead of a missing registry entry.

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
