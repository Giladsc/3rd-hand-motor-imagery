# Quick reference

Day-to-day commands and the parameters that change results. System design is in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Running things

```bash
# Real-time decoder, no EEG hardware needed
python -m src.live --list
python -m src.live --replay Recordings/<file>.xdf --dry-run
python -m src.live --replay Recordings/<file>.xdf --realtime --seconds 60

# Replay and score against the recording's own markers
python -m src.live --replay Recordings/<file>.xdf --dry-run --score

# Live, publishing LSL markers for the effector
python -m src.live --model <stem>

# Tests
python -m pytest tests/ -q
```

Scoring a finished session against ground truth (duration-weighted confusion
matrix, precision/recall/F1/kappa in seconds) lives in `src/live/session_eval.py`,
and `--score` is the CLI front end for it. An asynchronous decoder emits a stream
of labels rather than one decision per trial, so everything is weighted by *time*
rather than by counts.

Three things the report separates, because they mean different things:

- **abstained** — the decoder was running but declined: `Noise` from the artifact
  gate, `Nothing`/`Indecisive` from `check_thresholds`. Reported, never counted
  as a misclassification.
- **not scorable** — ground-truth classes this bundle was never trained on. The
  bundles currently in `Models/` predict `ActiveRest`/`ClosePalm`/`Rating`/`Rest`,
  while every recording in `Recordings/` uses the 4-class MI paradigm
  (`ClosePalm`/`LeftHand`/`RightHand`/`FixatedRest`), so scoring one against the
  other leaves most trials unscored — the report says so rather than quietly
  reporting full coverage of the fraction it did score.
- **kappa** — `Rest` dominates these sessions, so a decoder that answers `Rest`
  forever posts a respectable accuracy. Kappa is what exposes it.

Predictions are shifted back by one window before scoring: the loop stamps a
decision with the sample its window *ended* on, so scoring the raw timestamps
charges the decoder for a ~2 s delay it does not have.

`notebooks/Live_Stream.ipynb` is the interactive version of the online loop, for
running it step by step against a live amplifier.

The analyses run from their notebooks — `Windowed_Analysis`, `Full_Epoch_Analysis`,
`Session_Analysis`, `TFR_Analysis` — each of which is a thin driver over the
matching `src/*_batch.py` module.

## Participants

Everything is keyed by pseudonym (`S01`, `S02`, …). The map to recording
filenames lives in `configs/subjects.local.json`, which is gitignored; copy
`configs/subjects.example.json` to create it.

```python
from src import subject_ids

subject_ids.subjects()                  # study cohort, e.g. ['S01', 'S02', ...]
subject_ids.subjects(cohort=None)       # including pilot recordings
subject_ids.bad_electrodes('S01')       # {'T7', 'T8', 'TP9'}
subject_ids.needs_channel_rename('S01')
```

Adding a participant means one new entry in that file — `source_id`,
`bad_electrodes`, `needs_channel_rename`, `cohort`. Nothing else changes.

## Parameters that change results

Each notebook spells its whole `params_dict` out in one cell. `src/params_spec.py`
reports which keys the pipeline actually reads — a misspelled key is otherwise a
silent no-op — and which are overwritten downstream regardless of what the cell
says.

| Key | Effect |
|---|---|
| `desired_events` | Classes to decode; also names the `Analysis/<label>/` output tree |
| `Electorde_Group` | Which electrode groups to pick (note: the spelling is load-bearing, it is the key models were pickled with) |
| `LowPass` / `HighPass` | The classifier's band |
| `PerformCsd` | Current source density before classification |
| `PerformAvgRef` | Average reference (required for `AddRefChannel`) |
| `AddRefChannel` | Reconstruct FCz — see below |
| `CenterByClass` | Per-class centering — see below |

Two settings deserve their own sections because both are easy to get wrong in
ways that do not raise.

## FCz / online reference

The amplifier's online reference (FCz) is not in the recorded data.
`params_dict['AddRefChannel'] = True` rebuilds it as a real channel before average
referencing, taking `FC+C+CP+P` from **29 to 30 channels**.

```python
params_dict['PerformAvgRef'] = True    # required
params_dict['AddRefChannel'] = True    # default False everywhere else
# and add 'FCz' to the 'FC' entry of Electorde_Groups
```

**Default is off**, so notebooks that don't set it — and every existing trained
model and TFR cache — are bit-for-bit unaffected. Turning it on requires
retraining. Full detail, including the step order that fails silently, in
[ARCHITECTURE.md](ARCHITECTURE.md#reference-handling-and-the-fcz-channel).

## Per-class centering (`CenterByClass`)

```python
params_dict['CenterByClass'] = True    # default; the historical behaviour
```

`EEG_Preprocessing` subtracts from each epoch the mean of all epochs of **that
epoch's own class**, computed per XDF file. It is **label-dependent** — you must
know a trial's class to centre it — so the live loop cannot apply it, and a model
trained with it on is served uncentered data online. It also removes the per-class
evoked response, which is what makes everything downstream *induced* power.

Set it to `False` to leave the evoked response in. The analysis stack
(`Windowed_`/`Session_`/`Full_Epoch_Analysis.ipynb`) ignores the value in its params
cell: it builds **both** a centered and an uncentered copy of every participant's
epochs and pairs them into `<train>2<test>` modes, which is where the cost of this
transform at inference time is measured. Each notebook runs its own set:

| notebook | modes |
|---|---|
| `Windowed_Analysis` | `c2c`, `c2u`, `u2c`, `u2u` — the full 2×2 train/test matrix |
| `Session_Analysis` | `c2c`, `c2u`, `u2u` — `c2u` is the leak-free one under the `cross` split |
| `Full_Epoch_Analysis` | `c2c` only by default; `DIAGNOSTIC_MODES` adds `g2g`/`g2u`/`l2l`/`l2u`/`c2u`/`u2u` |

The letter is the centering recipe each side used: `c` = class means per XDF file
(what `CenterByClass=True` produces), `g` = global pooled over the participant,
`l` = fold-local (training trials only), `u` = not centered.

## Live decoder settings

`src/live/config.py` holds every tunable as a `LiveConfig` field, so nothing is a
bare literal inside the loop.

| Field | Default | Meaning |
|---|---|---|
| `chunk_samples` | 55 | Samples per iteration (~110 ms at 500 Hz) |
| `window_samples` | 1000 | What the classifier sees (~2 s) |
| `max_abs_uv` | 75 | Per-channel amplitude cap |
| `min_std_uv` / `max_std_uv` | 1 / 50 | Flatline and EMG-burst limits |
| `max_bad_frac` | 0.20 | Reject the chunk once this fraction of channels is bad |
| `emit_on_change_only` | `True` | Publish transitions rather than one label per chunk |

## Output layout

```
Analysis/<label>/            <label> is the class set, e.g. MH_LH_RH_FR
    Cache/                   preprocessed epochs, shared by all three analyses
    Windowed/  FullEpoch/  Session/
        Figures/  Metrics/  *_summary.{csv,json}
TFRs/                        per-participant time-frequency
Models/                      decoder bundles: model + channel list + params
```

All of it is gitignored. The caches and figures are rebuildable, and the summary
files carry per-participant results that are withheld while collection is ongoing.

## Gotchas

- **`import src.preprocessing` opens a Qt backend** when run inside IPython. In a
  plain interpreter the magic is skipped, so headless use works.
- **Caches are fingerprinted.** `tfr_batch` refuses to reuse an ICA review
  recorded under different parameters rather than silently mixing settings.
- **`Analysis/<label>/` is keyed by class set**, so changing `desired_events`
  starts a new tree instead of overwriting the previous one.
- **Re-dump decoder bundles together.** A model paired with a stale channel list
  is the exact failure `assert_channel_contract` exists to catch.
