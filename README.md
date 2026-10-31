# Motor imagery control of a supernumerary third hand

An EEG brain–computer interface that decodes imagined movement of a third
hand, a novel limb, alongside imagined movement of their own left and right
hands, and drives it in real time.

[![tests](https://github.com/Giladsc/3rd-hand-motor-imagery/actions/workflows/tests.yml/badge.svg)](https://github.com/Giladsc/3rd-hand-motor-imagery/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10-blue)
![MNE](https://img.shields.io/badge/MNE-1.6.1-blue)
![License](https://img.shields.io/badge/license-MIT-green)

The repository covers the whole path: raw `.xdf` recordings → preprocessing →
decoding → group-level time-frequency statistics, and the same
preprocessing → a live LSL loop that pushes control markers to the effector.

```bash
conda env create -f environment.yml && conda activate 3rd-arm-mi
python -m src.live --replay Recordings/<file>.xdf --dry-run
```

That second command runs the actual real-time decoder — acquisition, artifact
gating, preprocessing, classification — against a recording instead of an
amplifier, so it works with no hardware attached.

---

## The research question

Motor imagery BCIs decode imagined movement from the user's existing motor
repertoire, relying on an existing cortical representation. A supernumerary
limb has no such representation. The question is whether imagined movement of a
*third* hand produces a sensorimotor signature that is separable from the
natural hands — and stable enough to drive a device.

**Paradigm.** Four classes: `MiddleHand` (the supernumerary hand), `LeftHand`,
`RightHand`, `FixatedRest` (control class). 64-channel EEG at 500 Hz (LiveAmp,
FCz online reference), N = 21, one session each: calibration (3 blocks × 55
trials, feedback in block 3), then real-time control in AR.

### What the analyses measure

The decoding analyses share one preprocessing contract and one epoch cache
(`src/analysis_common.py`):

| Module | Question |
|---|---|
| `full_epoch_batch` | Given the whole trial, how well does it classify? |
| `windowed_batch` | How much information do we need for reliable classification? Sliding window, cross-validated at every position. Relevant for real-time performance, as well as BCI-induced neuroplasticity. |
| `benchmark` | Which pipeline? Nine of them on identical folds, compared with paired statistics. |
| `loro_windowed` | What does the live system's split cost? Train on calibration blocks 1–2, decode feedback block 3. |

On top of that, a time-frequency stack (`tfr_batch` → `tfr_group` → `sensor_maps`)
maps event-related desynchronization (ERD):

- **Per participant.** After ICA and current source density, multitaper power
  over 4–34 Hz (a 1 s window at every frequency), as log10 power change from
  baseline (−2 to −0.5 s), averaged over 0.5–4.5 s within Mu (8–13 Hz) and Beta
  (13–30 Hz).
- **Group maps.** Each condition against its baseline, and four pre-specified
  differences: third hand − right hand, third hand − left hand, third hand −
  fixated rest, right hand − left hand.
- **Statistics.** Each difference × band map (65 sensors) is tested with an
  **exact paired sign-flip step-down max-|t|**, family-wise error rate .05 within
  each map. Every one of the 2^(N−1) sign vectors is enumerated, so the p-values
  carry no Monte Carlo error.

The contrasts are fixed in the design and recorded in every output, because a
contrast chosen after looking at the maps is a different test with a different
error rate. `tfr_stats` adds a-priori ROI tests and cluster-based permutation over
channels × frequencies × times.

### Key Findings

- **Third-hand imagery is decodable.** Four-class balanced accuracy 66% ± 4%
  (chance 25%; within-session cross-validation), above chance in all 21
  participants, with third-hand recall on par with the natural hands.
- **It has its own signature.** Third-hand imagery elicited less contralateral and
  more midline parietal mu ERD than natural-hand imagery, and central beta ERD
  relative to fixated rest.
- **Real-time control decoding.** Third hand vs idle in sliding 2 s windows:
  77% ± 2% balanced accuracy (offline replay, within-session cross-validation);
  18 of 21 participants at 70% or above.
- **Object manipulation in real time** (N = 15): 68% mean success and 4.6 s mean
  time to pickup. Success held when the natural hands were in use too (66% vs
  70%), at the cost of slower pickup (4.3 vs 5.3 s). Held-out decoding accuracy
  predicted single-hand task success (Spearman ρ = .55, p = .036).
- **Embodiment.** Participants reported agency, somatosensation and ownership of
  the virtual arm.

Where each number comes from: [docs/RESULTS.md](docs/RESULTS.md).

<p align="center">
  <a href="https://giladsc.github.io/3rd-hand-motor-imagery/erd-viewer/"><img width="800" alt="Group-average ERD/ERS for third hand, right hand, left hand and fixated rest, Mu and Beta bands, stepping through the 5 s of imagery" src="docs/img/erd_over_time.gif" /></a>
  <br>
  <sub>Group-average ERD (blue) and ERS (red) for each condition, Mu and Beta, in 0.2 s steps through the 5 s of imagery (N = 21).<br>
  Pause and step through it in the <a href="https://giladsc.github.io/3rd-hand-motor-imagery/erd-viewer/">interactive viewer</a>.</sub>
</p>

### Validity checks

- **Held-out block.** Training on calibration blocks 1–2 and testing on block 3,
  as the live system did, costs 0.04–0.06 balanced accuracy for every pipeline
  compared with random folds on the same trials. All blocks come from one
  sitting, so this is drift within a session, not transfer across days.
- **Pre-cue canary.** Windows that end before the cue decode at chance for every
  pipeline, so no preprocessing step leaks the label backwards in time.
- **Benchmark.** Across nine pipelines on identical folds, the Riemannian
  pipeline is not beaten; deep networks did not beat it at this data scale.
- **Cue confound.** The visual cue differs by class, so the first second of
  decoding can carry cue-evoked responses as well as imagery.

---

## The system
<img width="838" height="170" alt="image" src="https://github.com/user-attachments/assets/38797df6-953c-41f9-bb9f-069b566b3d27" />

### Real-time decoding

```bash
python -m src.live --list                                  # available decoder bundles
python -m src.live --replay REC.xdf --dry-run              # no hardware
python -m src.live --replay REC.xdf --realtime --seconds 60
python -m src.live --replay REC.xdf --dry-run --score      # score against the recording's markers
python -m src.live --model <stem>                          # live → LSL markers
```

The loop is `acquire → buffer → montage & reference → filter → gate → predict`,
every ~110 ms (55 samples at 500 Hz) over a 2 s window, providing LSL string
markers that the Unity effector subscribes to.

Some noteworthy design feature decisions:

**Offline and online share one preprocessing path.** `src/live/loop.py` does not
reimplement referencing — it calls the same `apply_montage_and_reference` and
`select_electrodes` the offline pipeline calls. Divergence there would not raise;
it would just make the model quietly worse online than it tested offline.

**Filtering is causal.** `phase='forward'` throughout the online path, and in the
epoch cache behind every offline analysis that makes a real-time claim. A
zero-phase filter needs future samples, which do not exist online, and using one
offline makes validation optimistic in a way that does not survive deployment.

**The decoder enforces a channel contract.** A classifier handed the right number
of channels in the wrong order returns confident nonsense, and online there is no
ground truth to catch it. So a model is never loaded alone: it comes bundled with
the channel list it was fit on and the `params_dict` that produced them, and the
live montage is asserted against that list on the first chunk — membership *and*
order.

**Replay as a debugging tool.** The `.xdf` was recorded from the same LSL stream —
same 67 channels, same order, same units — so `--replay` feeds the identical loop.
Bugs in preprocessing, gating or the channel contract reproduce under it, which
is what makes it a debugging tool rather than a demo.

### Reconstructing the online reference

The amplifier records against FCz, so FCz is a real electrode that never appears
in the data. `params_dict['AddRefChannel']` rebuilds it by adding a zero-filled
channel *before* average referencing, leaving it holding `-Σ(others)` — the
estimated potential at the reference site.

The step order is load-bearing and fails silently: `add_reference_channels` must
run before `set_montage`, or MNE 1.6 leaves FCz at a NaN location with no
catchable warning, and you find out only when CSD dies several steps later. The
regression check is therefore on the channel's *coordinates*, not on a warning.
Full detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#reference-handling-and-the-fcz-channel).

### The AR Effector Environment

The frontend is built in Unity (C#) on a Meta Quest 3, providing a spatially
registered, first-person augmented reality environment where the third arm
extends from the user's mid-torso.

*   **LSL Subscription:** A dedicated listener consumes the LSL string markers
    published by the Python backend. These markers trigger state transitions for
    the virtual limb.
*   **Embodiment via Haptics:** To drive ownership and agency, the Unity
    environment interfaces with the bHaptics SDK. Physical interactions with
    virtual objects trigger spatially mapped tactile feedback via a haptic vest.
*   **Concurrent Task Design:** The physics interactions allow for simultaneous
    manipulation, requiring the user to seamlessly coordinate the BCI-driven
    supernumerary limb alongside their naturally tracked hands to successfully
    grasp and transport objects.

<p align="center">
  <img width="360" alt="The third arm fist-bumping the participant's natural hand" src="https://github.com/user-attachments/assets/3b8d6619-674d-4ee5-b414-26fd66d65b84" />
  &nbsp;
  <img width="440" alt="The participant's own view of their hands" src="docs/img/first_person_view.jpg" />
</p>

---

## Repository map

| Path | Contents |
|---|---|
| `src/preprocessing.py` | XDF import, montage, referencing, filtering, epoching, centering, ASR, ICA, CSD |
| `src/training.py` | Classifiers: `Covariances(oas)` → `FGDA` → `TangentSpace` → `LDA`, CSP, FBCSP, recentering |
| `src/evaluation.py` | Metrics, permutation tests, tangent-space interpretability |
| `src/analysis_common.py` | Shared contract for the decoding analyses |
| `src/{windowed,full_epoch,session}_batch.py` | The analyses themselves |
| `src/benchmark.py`, `loro_windowed.py`, `protocol_eval.py` | Pipeline benchmark, held-out block, CV protocols |
| `src/tfr_batch.py`, `tfr_group.py`, `tfr_stats.py`, `sensor_maps.py` | ERD/ERS, group aggregates, statistics |
| `src/live/` | The real-time decoder |
| `src/subject_ids.py` | Pseudonym ↔ recording registry |
| `tools/check_identifiers.py` | Privacy gate over the files and the history |
| `notebooks/` | Thin drivers over the `src/` modules |
| `tests/` | `python -m pytest tests/ -q` |
| `docs/` | [ARCHITECTURE.md](docs/ARCHITECTURE.md), [QUICK_REFERENCE.md](docs/QUICK_REFERENCE.md), [RESULTS.md](docs/RESULTS.md) |

## Setup

```bash
conda env create -f environment.yml
conda activate 3rd-arm-mi
```

or `pip install -r requirements.txt`. The deep-learning baselines and ASR need
`requirements-optional.txt` as well; nothing else does.

MNE is pinned to 1.6.1 — the FCz reconstruction depends on referencing behaviour
that differs between releases.

To run against your own recordings, copy `configs/subjects.example.json` to
`configs/subjects.local.json` and add an entry per participant.

## Data availability and ethics

Recordings are not distributed. Participants are identified only as `S01`, `S02`,
… throughout the code, the notebooks and every output; the map to real
identifiers lives in `configs/subjects.local.json`, which is gitignored and stays
on the acquisition machine, and `tools/check_identifiers.py` fails if any
identifier reaches a tracked file or the history. No trained models or result
summaries are committed.

## Acknowledgements

Censor Lab, Sagol School of Neuroscience, Tel Aviv University. Supported by the
European Research Council (ERC-2019-COG 866093) and the Minducate Scholarship.

## License

MIT — see [LICENSE](LICENSE).
