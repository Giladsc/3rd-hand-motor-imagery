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
`Session_Analysis`, `TFR_Analysis`, `Benchmark_Analysis` — each of which is a thin
driver over the matching module. The batch entry points, all resumable:

```python
from src import benchmark, loro_windowed, sensor_maps, windowed_batch

windowed_batch.run_windowed_batch()                 # accuracy over time, per participant
benchmark.run_benchmark_batch(); benchmark.summarize_benchmark()
loro_windowed.run_loro_batch(cache); loro_windowed.run_within_twins(cache)
loro_windowed.summarize_loro()                      # held-out block 3 vs its within twin
sensor_maps.run_sensor_maps(label='TFR_fcz')        # exact step-down sensor maps (~1 min)
```

The benchmark is the expensive one: about 2.7 core-hours per participant, most of
it in tuned CSP and FBCSP. Run it as several processes on disjoint participants with
`OMP_NUM_THREADS=1`; finished entries are fingerprinted and skipped on resume.

## Participants

Everything is keyed by pseudonym (`S01`, `S02`, … for the study, `P01`, … for
pilots). The map to recording filenames lives in `configs/subjects.local.json`,
which is gitignored; copy `configs/subjects.example.json` to create it.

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
| `CenterByClass` / `CenterMode` | Whether and how epochs are centred — see below |
| `ApplyICA` / `ica_threshold` | ICA cleaning, and the ICLabel probability above which a component is removed (0.80 by default) |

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

## Centering (`CenterByClass`, `CenterMode`)

```python
params_dict['CenterByClass'] = True     # default; mean removal on/off
params_dict['CenterMode'] = 'class'     # default; WHICH mean gets removed
```

`CenterByClass` is the switch, `CenterMode` picks the recipe (`preprocessing.center_epochs`):

| `CenterMode` | what is subtracted from each epoch | label needed? |
|---|---|---|
| `'class'` | the mean of all epochs of **that epoch's own class**, per XDF file | **yes** |
| `'grand'` | the mean of **all** epochs in that recording, class ignored | no |
| `'trial'` | the mean of **that trial's own channels** — a re-reference | no |

`'class'` is the historical behaviour and the default. Being label-dependent — you
must know a trial's class to centre it — the live loop cannot apply it, so a model
trained this way is served uncentered data online. It also removes the per-class
evoked response, which is what makes everything downstream *induced* power.

`'grand'` is the label-free alternative: what it subtracts is exactly the
`mean_across_epochs` the `Main_Experiment` notebooks pickle beside the model, so the
live loop **can** reproduce it. It removes only the condition-independent evoked
response, leaving whatever separates the classes — which is also why
`dpca+ts+lda` runs on it while `'class'` is a hard error for that pipeline. Because
`EEG_Preprocessing` runs once per XDF file, `'grand'` is a **per-recording** mean, so
it removes between-session drift — on one subject, 25.8% of the energy `'class'`
removes, using no labels at all.

`'trial'` re-references each trial to the mean of its own channels. It is leak-free
*trivially* — it has no estimation set — but it removes **no** evoked response, so it
is orthogonal to `'class'` rather than a leak-free version of it. It costs one
covariance rank, so `csp+svm` and `csp_ovo+svm` (the two unshrunk CSP pipelines) are
refused on it.

Set `CenterByClass = False` to leave the evoked response in entirely. The benchmark stack
(`Windowed_`/`Session_`/`Full_Epoch_Analysis.ipynb`) ignores the value in its params
cell — both params are derived from the epoch VARIANT being built. It builds a copy of
every subject's epochs per variant it needs (`centered`, `uncentered`, `trial`,
`grand`) and pairs them into `<train>2<test>` modes, which is where the cost of this
transform at inference time is measured. Each notebook runs its own set:

| notebook | modes |
|---|---|
| `Windowed_Analysis` | `c2c`, `c2u`, `u2c`, `u2u` (the 2×2 matrix) plus `t2t`, `r2r` |
| `Session_Analysis` | `c2c`, `c2u`, `u2u`, `t2t`, `r2r` — `c2u`/`t2t`/`r2r` are the deployable ones under `cross` |
| `Full_Epoch_Analysis` | `c2c` only by default; `DIAGNOSTIC_MODES` adds `c2u`/`g2g`/`g2u`/`l2l`/`l2u`/`u2u`/`t2t`/`r2r`/`d2d`/`d2u`/`p2p`/`p2u` |

The letter is the centering recipe each side used: `c` = class means per XDF file
(what `CenterMode='class'` produces), `g` = global pooled over the subject,
`l` = fold-local (training trials only), `u` = not centered, `t` = per-trial
re-reference, `r` = per-recording grand mean, `d` = per-recording grand mean from
the fold's training trials only, and `p` = class means **within** each recording from
the fold's training trials only. `c`, `g`, `l` and `p` need labels; `t`, `r` and `d`
do not, which is why only the latter get diagonal cells — a live system applies them
on both sides, so a cross cell would describe a preprocessing bug rather than a
constraint.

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
Analysis/<label>/            <label> is the class set (+ preprocessing variant)
    Cache/                   preprocessed epochs, shared by every analysis of the label
    Windowed/  FullEpoch/  Session/  Benchmark/  Blocks/  CSP/  Protocols/
        Figures/  Metrics/  *_summary.{csv,json}
Analysis/LORO_3rd_block/     held-out block 3, per problem and cache, with within twins
TFRs/<label>/                per-participant time-frequency
Figures/<label>/Group/       group TFR figures, Stats/, SensorMaps/
Models/                      decoder bundles: model + channel list + params
```

All of it is gitignored. The caches and figures are rebuildable, and the summary
files carry per-participant results. The group-level figures shown in the README
are copied by hand into `docs/img/`.

## Gotchas

- **`import src.preprocessing` opens a Qt backend** when run inside IPython. In a
  plain interpreter the magic is skipped, so headless use works.
- **Caches are fingerprinted.** `tfr_batch` refuses to reuse an ICA review
  recorded under different parameters rather than silently mixing settings.
- **`Analysis/<label>/` is keyed by class set**, so changing `desired_events`
  starts a new tree instead of overwriting the previous one.
- **Re-dump decoder bundles together.** A model paired with a stale channel list
  is the exact failure `assert_channel_contract` exists to catch.
