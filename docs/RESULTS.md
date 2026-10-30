# Where every number in the README comes from

Each README number, the code that produces it, the output it is read from, and how it
was checked against the result shown on the SfN 2026 poster. Outputs live under the
gitignored `Analysis/` and `Figures/` trees; participants are pseudonyms throughout.

N = 21 EEG participants.

## Decoding

| Number | Produced by | Read from | Check |
|---|---|---|---|
| Four-class balanced accuracy 66% ± 4% (95% CI 58–74%), recalls 67 / 68 / 66 / 64% | `src/benchmark.py`, `run_benchmark_batch`, task `4class`, method `ts+FGDA+drct`, label `MH_FR_LH_RH_fcz_interp_ica80` (ICLabel p ≥ 0.80), window [0, 5) s, 5-fold CV repeated twice | `Analysis/<label>/Benchmark/Metrics/Group/per_subject.csv`, `group_multiclass.csv`, `confusion_group.csv` | Recomputed from `per_subject.csv`: 0.6617 ± 0.0370, CI 0.584–0.739 |
| Above chance in 21 of 21 | `benchmark.chance_test`: labels permuted 10,000 times against the fixed held-out predictions, Benjamini-Hochberg across participants | `per_subject.csv` (`p_chance`, `q_chance`); `group_multiclass.csv` (`n_above_chance_fdr05`) | Every p is at the 1/10,000 floor, below the canary-calibrated threshold p* = 0.010 (`benchmark.calibrated_chance_table`) |
| Third hand vs idle, 77% ± 2%, 18 of 21 ≥ 70%, the accuracy-over-time curve | `src/loro_windowed.py`, the within-session twin of the held-out-block run: problem `MH_Idle_live` (three-class MH / FR / Rest, rest classes read as Idle), causal ICA 0.80 cache, `ts+FGDA+drct`, 2 s windows, eval windows ending 2–5 s | `Analysis/LORO_3rd_block/MH_Idle_live/causal_ica80/WithinCV/Metrics/Group/tasks/MH_FR_Rest/per_subject_scalars.csv` | Recomputed: 0.7683 ± 0.0186, 18 of 21 ≥ 0.70 |
| A held-out block costs 0.04–0.06 | `src/benchmark.py` (protocol `loro`) and `src/loro_windowed.py` (LORO vs within on identical block-3 trials) | `Analysis/<label>/Benchmark/benchmark_summary_loro.json`; `Analysis/LORO_3rd_block/*/Comparison/` | From the recorded summaries |
| Windows before the cue at chance (0.23–0.26) | `benchmark.py` pre-cue canary, every pipeline, 21 participants | `Analysis/MH_FR_LH_RH_fcz_interp/Benchmark/Metrics/Group/canary_per_subject.csv` | From the recorded summary |

## Neural signatures

| Number | Produced by | Read from | Check |
|---|---|---|---|
| Sensor maps and their black (significant) sensors | `src/sensor_maps.py`, `run_sensor_maps(label='TFR_fcz')`: mean-log power, baseline −2 to −0.5 s, 0.5–4.5 s, Mu 8–13 / Beta 13–30 Hz, exact sign-flip step-down max-\|t\| per contrast × band | `Figures/TFR_fcz/Group/SensorMaps/sensor_maps.{npz,json}` | Reproduces the poster's companion run exactly: t, per-cell p and step-down p identical (max difference 0.0) in all 13 families |

The maps themselves (values per sensor) are the group means of the same cells; the
poster's figure was drawn from them by its own plotting script, which is not part of
this repository (`plot_sensor_maps` draws an equivalent figure).

## Real-time task and embodiment

The real-time task results (success, pickup time, the decoding-task correlation) and
the embodiment ratings come from the analysis of the task logs and the questionnaire,
which is not part of this repository. The held-out decoding they are correlated with is
the `src/loro_windowed.py` run listed above.
