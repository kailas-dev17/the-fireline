# THE FIRELINE — Experimental Results & Evidence Summary

> **Data Origin:** 100% synthetic cellular-automaton simulations read verbatim from `.data/experiments-store.json` and `.data/stress-tests-store.json`.  
> **Statistical Caution:** All p-values reported below are **unadjusted exact two-sided Wilcoxon signed-rank tests** computed on synthetic Monte Carlo seeds sharing fixed terrain, weather, and fleet configurations. They are **exploratory**, **not** Holm-Bonferroni/FDR-adjusted across `3 presets × 14 metrics`, and **must not** be interpreted as statistically conclusive proof or real-world wildfire forecasts.

---

## 1. F1/F2 Multi-Seed Paired Benchmarks (`90` Total Paired Runs)

- **Configuration:** `30` paired seeds per preset, `durationSteps = 30` (`300` min), `baseSeed = 104729`, `bootstrapResamples = 1000`, `7` enabled agents (`6` suppression + `1` recon drone `UNIT-DR01`, `UNIT-E05` disabled, `640` initial water capacity), `allControlledConditionsVerified = true` across all three batches.
- **Sign Convention:** Positive paired differences (`dMed`, `dMean`) always favor **Optimized (Hungarian)**.

### 1.1 High-Level Verdicts & Containment Contingency

| Batch ID | Preset | Runtime | Opt Better | Base Better | Mixed Trade-offs | Base Contained | Opt Contained | Both / OptOnly / BaseOnly / Neither | Mutually Contained Time (`n`, B mean / O mean, `p`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `MSEXP-MXXA4J4Z-28T5-30-1` | `cedar_ridge` | `20.99 s` | `6` | `7` | `17` | `22/30 (73.3%)` | `23/30 (76.7%)` | `21 / 2 / 1 / 6` | `n=21`, `50.0 / 63.3 min` (`med 50/50`), `p=0.1807` |
| `MSEXP-MXXA52KQ-28T5-30-2` | `mesa_canyon` | `25.09 s` | `13` | `9` | `8` | `16/30 (53.3%)` | `21/30 (70.0%)` | `15 / 6 / 1 / 8` | `n=15`, `86.0 / 86.0 min` (`med 80/80`), `p=0.8325` |
| `MSEXP-MXXA5F4R-28T5-30-3` | `delta_basin` | `16.19 s` | `3` | `11` | `16` | `23/30 (76.7%)` | `20/30 (66.7%)` | `20 / 0 / 3 / 7` | `n=20`, `65.5 / 57.5 min` (`med 40/40`), `p=0.4688` |
| **Combined** | **All 3 Presets** | **`62.27 s`** | **`22/90 (24.4%)`** | **`27/90 (30.0%)`** | **`41/90 (45.6%)`** | **`61/90 (67.8%)`** | **`64/90 (71.1%)`** | **`56 / 8 / 5 / 21`** | *Conditioned per preset* |

**Key takeaway:** Neither strategy universally dominates. Hungarian optimisation improved containment strongly in **Mesa Canyon** (`+16.7 pp`), tied roughly in **Cedar Ridge** (`+3.3 pp`), and trailed in **Delta Basin** (`-10.0 pp`).

### 1.2 Cedar Ridge Watershed (`MSEXP-MXXA4J4Z-28T5-30-1`)

| Metric (Unit) | Baseline Med / Mean | Optimised Med / Mean | Paired dMed / dMean | 95% Mean Diff CI | W / L / T | Wilcoxon `p` |
|---|---:|---:|---:|---|---|---:|
| `totalBurnedAreaHa` (ha) | `8.50 / 65.63` | `8.50 / 49.10` | `0.00 / +16.53` | `[-9.43, 42.49]` | `10 / 9 / 11` | `0.4713` |
| `finalBurnedAreaHa` (ha) | `8.50 / 47.77` | `8.50 / 39.93` | `0.00 / +7.83` | `[-6.69, 22.35]` | `10 / 9 / 11` | `0.5609` |
| `totalWaterConsumed` (units) | `118.00 / 419.47` | `160.50 / 428.80` | `0.00 / -9.33` | `[-89.91, 71.24]` | `9 / 14 / 7` | `0.6380` |
| `totalTravelDistanceKm` (km) | `15.77 / 29.69` | `15.07 / 32.55` | `+0.11 / -2.86` | `[-7.41, 1.69]` | `15 / 15 / 0` | `0.3285` |
| `successfulSuppressions` (cells) | `7.50 / 20.53` | `7.50 / 20.17` | `0.00 / -0.37` | `[-4.41, 3.67]` | `11 / 12 / 7` | `0.9583` |
| `uncontainedActiveFires` (cells) | `0.00 / 17.87` | `0.00 / 9.17` | `0.00 / +8.70` | `[-3.43, 20.83]` | `6 / 3 / 21` | `0.1758` |
| `resourceUtilizationPct` (%) | `18.44 / 36.61` | `25.08 / 39.86` | `-1.88 / -3.25` | `[-10.29, 3.79]` | `7 / 18 / 5` | `0.2664` |
| `tankTurnoverRatio` (tanks) | `0.18 / 0.66` | `0.25 / 0.67` | `0.00 / -0.01` | `[-0.14, 0.11]` | `9 / 14 / 7` | `0.6380` |
| `averageResponseTimeMin` (min) | `10.65 / 10.86` | `11.73 / 11.72` | `-0.61 / -0.87` | `[-1.26, -0.47]` | `2 / 20 / 8` | `<0.0001` |
| `successfulSuppressionRatePct` (%) | `44.44 / 50.32` | `54.28 / 53.51` | `+0.55 / +3.19` | `[-4.88, 11.26]` | `16 / 11 / 3` | `0.4305` |
| `duplicateAssignments` (events) | `18.50 / 21.43` | `18.00 / 19.93` | `+2.00 / +1.50` | `[-1.49, 4.49]` | `19 / 9 / 2` | `0.1417` |
| `meanUnattendedThreats` (cells/step) | `0.00 / 4.87` | `0.00 / 2.60` | `0.00 / +2.28` | `[-0.52, 5.07]` | `6 / 7 / 17` | `0.3308` |
| `agentWorkloadBalancePct` (%) | `92.23 / 90.10` | `88.25 / 85.25` | `-2.63 / -4.84` | `[-8.02, -1.66]` | `4 / 26 / 0` | `<0.0001` |
| `resourceAllocationEfficiency` (cells/100u) | `5.23 / 5.27` | `4.83 / 5.08` | `-0.38 / -0.19` | `[-0.68, 0.30]` | `11 / 17 / 2` | `0.3272` |

### 1.3 Redrock Mesa Canyon (`MSEXP-MXXA52KQ-28T5-30-2`)

| Metric (Unit) | Baseline Med / Mean | Optimised Med / Mean | Paired dMed / dMean | 95% Mean Diff CI | W / L / T | Wilcoxon `p` |
|---|---:|---:|---:|---|---|---:|
| `totalBurnedAreaHa` (ha) | `56.50 / 125.67` | `19.00 / 96.47` | `+1.50 / +29.20` | `[-16.24, 74.64]` | `16 / 11 / 3` | `0.2265` |
| `finalBurnedAreaHa` (ha) | `42.50 / 88.03` | `19.00 / 66.23` | `+2.50 / +21.80` | `[-3.96, 47.56]` | `17 / 10 / 3` | `0.1151` |
| `totalWaterConsumed` (units) | `839.00 / 828.97` | `478.50 / 700.07` | `+6.00 / +128.90` | `[-45.76, 303.56]` | `15 / 14 / 1` | `0.2722` |
| `totalTravelDistanceKm` (km) | `38.88 / 38.44` | `21.97 / 35.43` | `-0.63 / +3.01` | `[-4.23, 10.25]` | `14 / 16 / 0` | `0.7766` |
| `successfulSuppressions` (cells) | `33.50 / 36.93` | `15.00 / 28.67` | `-0.50 / -8.27` | `[-16.31, -0.22]` | `11 / 15 / 4` | `0.1513` |
| `uncontainedActiveFires` (cells) | `0.00 / 37.63` | `0.00 / 30.23` | `0.00 / +7.40` | `[-14.43, 29.23]` | `9 / 6 / 15` | `0.3815` |
| `resourceUtilizationPct` (%) | `66.93 / 60.83` | `57.97 / 58.29` | `-0.70 / +2.54` | `[-5.35, 10.43]` | `14 / 15 / 1` | `0.4912` |
| `tankTurnoverRatio` (tanks) | `1.31 / 1.30` | `0.75 / 1.09` | `+0.01 / +0.20` | `[-0.07, 0.47]` | `15 / 14 / 1` | `0.2722` |
| `averageResponseTimeMin` (min) | `10.48 / 10.57` | `10.94 / 11.29` | `-0.63 / -0.72` | `[-1.18, -0.25]` | `8 / 21 / 1` | `0.0060` |
| `successfulSuppressionRatePct` (%) | `43.30 / 43.39` | `45.23 / 44.78` | `+2.22 / +1.39` | `[-4.18, 6.95]` | `17 / 11 / 2` | `0.4791` |
| `duplicateAssignments` (events) | `25.00 / 24.27` | `19.00 / 22.53` | `+2.50 / +1.73` | `[-3.17, 6.64]` | `18 / 9 / 3` | `0.3574` |
| `meanUnattendedThreats` (cells/step) | `2.64 / 10.15` | `0.11 / 6.84` | `0.00 / +3.31` | `[-1.07, 7.68]` | `13 / 7 / 10` | `0.0826` |
| `agentWorkloadBalancePct` (%) | `95.45 / 93.23` | `93.32 / 91.20` | `-2.21 / -2.02` | `[-3.89, -0.15]` | `6 / 24 / 0` | `0.0016` |
| `resourceAllocationEfficiency` (cells/100u) | `4.38 / 4.27` | `3.98 / 4.07` | `-0.32 / -0.20` | `[-0.60, 0.20]` | `11 / 19 / 0` | `0.2206` |

### 1.4 Timberline River Basin (`MSEXP-MXXA5F4R-28T5-30-3`)

| Metric (Unit) | Baseline Med / Mean | Optimised Med / Mean | Paired dMed / dMean | 95% Mean Diff CI | W / L / T | Wilcoxon `p` |
|---|---:|---:|---:|---|---|---:|
| `totalBurnedAreaHa` (ha) | `9.50 / 58.47` | `9.00 / 74.90` | `0.00 / -16.43` | `[-38.56, 5.69]` | `6 / 13 / 11` | `0.0934` |
| `finalBurnedAreaHa` (ha) | `9.50 / 46.83` | `9.00 / 57.00` | `0.00 / -10.17` | `[-24.75, 4.42]` | `7 / 12 / 11` | `0.1849` |
| `totalWaterConsumed` (units) | `212.50 / 409.33` | `182.00 / 440.83` | `-5.50 / -31.50` | `[-90.48, 27.48]` | `8 / 16 / 6` | `0.0402` |
| `totalTravelDistanceKm` (km) | `12.03 / 20.96` | `11.98 / 27.44` | `-1.12 / -6.48` | `[-10.57, -2.39]` | `4 / 26 / 0` | `0.0001` |
| `successfulSuppressions` (cells) | `8.50 / 21.17` | `7.50 / 20.97` | `0.00 / -0.20` | `[-3.55, 3.15]` | `9 / 12 / 9` | `0.3310` |
| `uncontainedActiveFires` (cells) | `0.00 / 11.63` | `0.00 / 17.90` | `0.00 / -6.27` | `[-16.53, 4.00]` | `4 / 6 / 20` | `0.3223` |
| `resourceUtilizationPct` (%) | `33.20 / 40.17` | `28.44 / 41.03` | `-0.87 / -0.86` | `[-5.39, 3.67]` | `7 / 17 / 6` | `0.0614` |
| `tankTurnoverRatio` (tanks) | `0.33 / 0.64` | `0.28 / 0.69` | `-0.01 / -0.05` | `[-0.14, 0.04]` | `8 / 16 / 6` | `0.0402` |
| `averageResponseTimeMin` (min) | `10.46 / 10.73` | `10.87 / 11.07` | `0.00 / -0.34` | `[-0.60, -0.09]` | `4 / 14 / 12` | `0.0104` |
| `successfulSuppressionRatePct` (%) | `69.67 / 71.62` | `68.22 / 70.24` | `0.00 / -1.38` | `[-7.37, 4.62]` | `12 / 9 / 9` | `0.9656` |
| `duplicateAssignments` (events) | `6.00 / 8.87` | `7.00 / 7.63` | `+1.00 / +1.23` | `[0.19, 2.27]` | `16 / 7 / 7` | `0.0248` |
| `meanUnattendedThreats` (cells/step) | `0.00 / 4.47` | `0.00 / 5.93` | `0.00 / -1.46` | `[-4.08, 1.16]` | `4 / 10 / 16` | `0.1353` |
| `agentWorkloadBalancePct` (%) | `63.83 / 60.96` | `62.46 / 60.46` | `-0.67 / -0.50` | `[-1.64, 0.65]` | `9 / 21 / 0` | `0.2129` |
| `resourceAllocationEfficiency` (cells/100u) | `5.07 / 5.43` | `4.66 / 5.09` | `0.00 / -0.33` | `[-1.04, 0.37]` | `11 / 14 / 5` | `0.3525` |

### 1.5 Cross-Preset Trade-Off Interpretation

1. **Response-time & workload-balance cost:** In **all three presets**, Hungarian optimisation produced slightly slower mean dispatch-to-arrival times (`+0.34` to `+0.87 min`) and slightly lower workload balance (`-0.50` to `-4.84 pp`), because threat-priority matching routes higher-capability or more distant units toward strategic targets rather than purely nearest active cells.
2. **Duplicate-assignment caveat:** In **Delta Basin**, the median duplicate-assignment count was *higher* for optimised (`7.00` vs. `6.00`), yet the mean (`7.63` vs. `8.87`) and paired median difference (`+1.00`, `16W / 7L / 7T`) favored optimised — a reminder to inspect paired differences rather than comparing marginal medians alone.
3. **River-barrier routing effect:** Delta Basin's central river blocks ground crossing, favoring baseline's lower travel distance (`p = 0.0001`) and higher containment (`23/30` vs. `20/30`), highlighting where ground reachability dominates single-step assignment.

---

## 2. F5 Synthetic Stress-Test Batches (`4` Batches, `23` Scenarios)

### 2.1 Environmental Stress Suite — `STBATCH-MXXBARAM-7` (`n=5` pairs, `24` steps, `25` warnings, `0` critical)

| Scenario | Preset | Contained (B / O) | Burned Med ha (B / O) | Resp Med min (B / O) | Unatt. Threats (B / O) | Reassigns (B / O) | Pred Acc / Prec / Rec / F1 | Key Warnings |
|---|---|---:|---:|---:|---:|---:|---|---|
| `env_high_wind_low_rh` | `cedar_ridge` | `0 / 0` | `455 / 493` | `11.6 / 11.8` | `26.5 / 35.9` | `22 / 101` | `0.935 / 0.320 / 0.828 / 0.462` | unreachable, reassign, unatt, resource |
| `env_extreme_dryness` | `cedar_ridge` | `0 / 0` | `195 / 365` | `10.8 / 11.7` | `9.3 / 24.1` | `53 / 77` | `0.980 / 0.570 / 0.913 / 0.702` | unreachable, reassign, unatt, resource |
| `env_dense_fuel` | `cedar_ridge` | `1 / 1` | `181 / 359` | `12.1 / 12.9` | `8.8 / 27.8` | `48 / 81` | `0.980 / 0.587 / 0.891 / 0.708` | unreachable, reassign, unatt, resource |
| `env_steep_terrain` | `mesa_canyon` | `1 / 3` | `259 / 40` | `10.7 / 11.2` | `20.4 / 0.2` | `38 / 80` | `0.986 / 0.591 / 0.833 / 0.691` | reassign, unatt, resource |
| `env_shifting_wind` | `cedar_ridge` | `1 / 1` | `230 / 169` | `10.9 / 13.8` | `16.6 / 9.5` | `57 / 91` | `0.987 / 0.688 / 0.736 / 0.711` | unreachable, reassign, unatt, resource |
| `env_combined_extreme` | `cedar_ridge` | `0 / 0` | `811 / 823` | `10.6 / 14.4` | `52.2 / 50.2` | `22 / 130` | `0.184 / 0.072 / 1.000 / 0.134` | **risk saturation**, unreachable, reassign (`130`), unatt, resource (`92.9%`, `1.84×`) |
| `env_mild_conditions` | `cedar_ridge` | `5 / 5` | `2 / 2` | `10.0 / 10.0` | `0.0 / 0.0` | `5 / 1` | `1.000 / null / 0.000 / null` | `degenerate_statistical_comparison` |

**Spotlight — Risk Saturation in `env_combined_extreme`:** Out of `3,968` unburned cells evaluated over a `120`-min horizon (`12` steps), the uncalibrated `heuristic_baseline` risk scorer flagged **`3,489` cells (`87.9%`)** as `HIGH`/`CRITICAL` (`tp=252`, `fp=3237`, `tn=479`, `fn=0`, `specificity=0.129`, `precision=0.072`, `recall=1.000`, `f1=0.134`). In contrast, `env_mild_conditions` produced `0` high-risk predictions (`tp=0`, `fp=0`, `tn=3967`, `fn=1`), making `precision` and `f1` mathematically undefined (`null`).

### 2.2 Fleet Composition & Scarcity Suite — `STBATCH-MXXBF0LL-6` (`cedar_ridge`, `n=5`, `24` steps, `19` warnings, `0` critical)

| Scenario | Contained (B / O) | Burned Med ha (B / O) | Mean Burned ha (B / O) | Resp Med min (B / O) | Unatt. Threats (B / O) | Reassigns (B / O) | Eco Max (B / O) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fleet_full` (`8` units, `740` cap) | `1 / 2` | `188 / 121` | `170.2 / 129.4` | `11.0 / 13.3` | `11.8 / 4.9` | `52 / 75` | `48 / 14` |
| `fleet_half` | `0 / 0` | `267 / 244` | `242.0 / 214.4` | `11.1 / 11.1` | `26.5 / 24.2` | `9 / 14` | `46 / 40` |
| `fleet_severe_scarcity` (`1` engine, `100` cap) | `0 / 0` | `342 / 347` | `331.0 / 330.4` | `13.8 / 14.3` | `42.0 / 45.6` | `0 / 3` | `42 / 47` |
| `fleet_ground_only` | `0 / 0` | `285 / 291` | `285.2 / 281.0` | `14.2 / 18.6` | `21.7 / 26.0` | `23 / 45` | `47 / 36` |
| `fleet_aerial_heavy` | `0 / 2` | `171 / 88` | `160.2 / 115.2` | `10.3 / 10.6` | `12.0 / 3.1` | `21 / 33` | `45 / 28` |
| `fleet_mixed_balanced` | `0 / 0` | `214 / 108` | `208.2 / 180.0` | `10.9 / 10.8` | `17.1 / 5.2` | `12 / 27` | `37 / 33` |

**Takeaway:** Optimised matching yielded its largest median burned-area reductions when aerial capacity was present (`fleet_aerial_heavy`: `171` → `88 ha`; `fleet_mixed_balanced`: `214` → `108 ha`; `fleet_full`: `188` → `121 ha`). Under `fleet_ground_only` and `fleet_severe_scarcity`, coordination gains vanished because the fleet lacked mobility/capacity to keep pace with spread.

### 2.3 Ignition & Fire-Pattern Suite — `STBATCH-MXXBD509-7` (`cedar_ridge`, `n=5`, `24` steps, `21` warnings, `0` critical)

| Scenario | Contained (B / O) | Burned Med ha (B / O) | Resp Med min (B / O) | Reassigns (B / O) | Eco Max (B / O) | Settle Max (B / O) | Pred Acc / Prec / Rec / F1 |
|---|---:|---:|---:|---:|---:|---:|---|
| `ign_single_baseline` | `4 / 4` | `5 / 5` | `10.3 / 12.1` | `36 / 25` | `7 / 0` | `0 / 0` | `0.995 / 0.854 / 0.788 / 0.820` |
| `ign_multi_two_front` | `0 / 0` | `503 / 486` | `11.5 / 13.5` | `37 / 81` | `28 / 3` | `0 / 0` | `0.980 / 0.875 / 0.682 / 0.767` |
| `ign_near_assets` | `5 / 4` | `6 / 9` | `10.0 / 10.0` | `60 / 50` | `0 / 0` | `0 / 0` | `0.991 / 0.918 / 0.659 / 0.767` |
| `ign_far_from_agents` | `3 / 3` | `17 / 20` | `11.5 / 10.5` | `78 / 70` | `0 / 0` | `0 / 0` | `0.990 / 0.677 / 0.875 / 0.763` |
| `ign_toward_ecology` | `2 / 3` | `168 / 36` | `10.5 / 12.2` | `51 / 44` | `48 / 47` | `0 / 0` | `0.982 / 0.600 / 0.874 / 0.712` |
| `ign_toward_settlement` | `3 / 2` | `23 / 109` | `10.0 / 11.4` | `51 / 69` | `0 / 0` | `46 / 48` | `0.983 / 0.633 / 0.854 / 0.727` |
| `ign_near_boundary` | `0 / 0` | `386 / 250` | `11.5 / 17.2` | `41 / 99` | `0 / 0` | `0 / 0` | `0.981 / 0.845 / 0.620 / 0.715` |

### 2.4 Predictive Synthetic Evaluation Suite — `STBATCH-MXXBGBCW-3` (`n=3` pairs, `18` steps, `10` warnings, `0` critical)

| Scenario | Preset | Contained (B / O) | Burned Med ha (B / O) | Pred Acc | Pred Prec | Pred Rec | Pred F1 | Warnings |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `pred_eval_cedar_ridge` | `cedar_ridge` | `0 / 1` | `104 / 37` | `0.988` | `0.736` | `0.736` | `0.736` | `insufficient_sample_size`, unreachable, reassign, unatt |
| `pred_eval_mesa_canyon` | `mesa_canyon` | `1 / 0` | `76 / 72` | `0.984` | `0.547` | `0.653` | `0.595` | `insufficient_sample_size`, reassign, unatt |
| `pred_eval_delta_basin` | `delta_basin` | `1 / 0` | `80 / 165` | `0.988` | `0.741` | `0.838` | `0.787` | `insufficient_sample_size`, unreachable, unatt |

*Note:* High raw accuracy (`0.984–0.988`) in sparse-fire scenarios is heavily driven by true-negative class imbalance across `~3,968` unburned cells; `precision`, `recall`, and `F1` (`0.595–0.787`) are the informative metrics — and all three runs explicitly flag `insufficient_sample_size` (`n=3`).

---

## 3. Summary of Key Empirical Themes

- **Reassignment churn:** Under rapid fire growth (`env_combined_extreme`: `130` vs. `22`; `ign_near_boundary`: `99` vs. `41`; `ign_multi_two_front`: `81` vs. `37`), single-step Hungarian re-solving triggers markedly higher target churn than nearest-unit baseline.
- **Ground reachability vs. aerial flexibility:** River barriers (`delta_basin`) and `fleet_ground_only` erase optimisation advantages; aerial capacity unlocks the largest gains (`env_steep_terrain`, `fleet_aerial_heavy`).
- **Extreme environmental overload:** Beyond fleet suppression capacity, both strategies converge to failure (`0/5` contained, `~811–823 ha` burned), proving coordination algorithms cannot compensate for physical capacity deficits.
- **Risk-score saturation:** Uncalibrated `0–100` heuristic scores lose discriminative specificity under combined extreme weather (`specificity = 0.129`, `precision = 0.072`), properly surfaced by F5 and F6 warnings.
