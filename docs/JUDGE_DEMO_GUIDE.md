# THE FIRELINE — Judge Demonstration Guide

This 10-step walkthrough (~8–10 minutes) uses **only existing live controls and persisted benchmark records** — no fabricated outputs, no hidden scripts, and no external API keys required.

> **Opening Framing (15 sec):** *"THE FIRELINE is a synthetic wildfire simulation and containment decision-support prototype — not an operational forecast system. Its goal is to evaluate multi-agent resource allocation honestly, compare strategies fairly across paired seeds, stress-test failure modes, and explain every recommendation with traceable provenance."*

---

### Step 1 — Start With a Wildfire Scenario (`Command Center` → `Wildfire Simulation`)
- Open **Command Center** (`command`) to show the active incident summary and readiness overview.
- Click **Wildfire Simulation** (or the view link) using the default **Cedar Ridge Watershed** (`cedar_ridge`, seed `104729`) preset.
- **What to highlight:** Deterministic `64 × 64` grid (`100 m` cells, `40.96 km²`, `10 min/step`). Re-running the same preset and seed reproduces identical terrain and fire behavior.

### Step 2 — Display Terrain & Environmental Conditions (`Wildfire Simulation`)
- Toggle grid layers to show elevation, vegetation/fuel density, water barriers, and ecological/settlement zones.
- Point to the environmental sliders and their physical validation bounds (`windSpeedKmh`: `0–80`, `humidityPct`: `5–95%`, `temperatureC`: `10–50 °C`, `vegetationMoisturePct`: `5–80%`, `terrainSlopeFactor`: `0–2.5×`).
- **What to highlight:** All procedural terrain/weather values are explicitly tagged as **synthetic**, never mislabeled as real GIS or live weather telemetry.

### Step 3 — Show Wildfire Propagation & Threatened Assets (`Wildfire Simulation` → `Predictive Intelligence`)
- Advance the simulation several steps (or click Play) to watch wind-driven uphill spread and geometric perimeter containment.
- Navigate to **Predictive Intelligence** (`predictive`) to display the `0–100` ignition-risk field, vulnerable sectors, and propagation lookahead envelopes.
- **What to highlight:** Water and firebreaks block diagonal corner-cutting; `bare_rock` is non-combustible; `0–100` scores are clearly disclosed as **uncalibrated** risk indices.

### Step 4 — Introduce Multi-Agent Suppression & Resource Allocation (`Agent Coordination`)
- Open **Agent Coordination** (`agents`) to inspect live units (engines, hotshot crews, helicopter, air tanker, and isolated scout drone `UNIT-DR01`).
- Show A* ground routing vs. aerial paths, tank capacities, refill thresholds, and operational status badges.
- **What to highlight:** The reconnaissance drone never blocks suppression targets. Both strategies share identical blocked-path rerouting and dispatch-timestamp tracking (`initialDispatchTick`).

### Step 5 — Compare Baseline & Optimised Strategies (`Performance Evaluation`)
- Navigate to **Performance Evaluation** (`evaluation`).
- Contrast `baseline_nearest` against `optimized_hungarian` on paired metrics: burned area, containment, `resourceUtilizationPct` (bounded `[0, 100]` including refills), `tankTurnoverRatio` (tank-loads), response time, duplicate assignments, and workload balance.
- **What to highlight:** Identical seed, terrain, fleet, weather, and movement logic guarantee a controlled comparison.

### Step 6 — Demonstrate an Environmental Stress Scenario (`Scenario Explorer` → `Stress Tests`)
- Open **Scenario Explorer** (`explorer`) and switch to the **Stress Tests** tab (`StressTestExplorerPanel`).
- Select persisted batch **`STBATCH-MXXBARAM-7`** (*F5 Environmental Stress Suite — 7 Scenarios*).
- Compare **`env_steep_terrain`** (Mesa Canyon: optimised contained `3/5` vs. baseline `1/5`; median burned area `40` vs. `259 ha`) against **`env_mild_conditions`** (`5/5` vs. `5/5`, `2 ha` each, `degenerate_statistical_comparison`).
- **What to highlight:** Strategy benefit depends heavily on terrain and fire regime. Optional bonus: mention **Environmental Data** (`envdata`) supports offline CSV/JSON dataset uploads with quality validation and provenance tagging.

### Step 7 — Show Multi-Seed Benchmark Evidence (`Scenario Explorer` / `Performance Evaluation`)
- Open the three persisted **30-seed paired F1/F2 benchmarks** (`90` pairs total, `baseSeed = 104729`):
  - **Redrock Mesa Canyon** (`MSEXP-MXXA52KQ-28T5-30-2`): Opt contained `21/30 (70.0%)` vs. Base `16/30 (53.3%)`; median final burned `19.0` vs. `42.5 ha` (`p = 0.1151`, unadjusted).
  - **Cedar Ridge Watershed** (`MSEXP-MXXA4J4Z-28T5-30-1`): Contained `23/30` vs. `22/30`; median final burned tied `8.5 ha`; baseline faster response (`10.65` vs. `11.73 min`, `p < 0.0001`).
  - **Timberline River Basin** (`MSEXP-MXXA5F4R-28T5-30-3`): Baseline contained `23/30 (76.7%)` vs. Opt `20/30 (66.7%)`; baseline shorter travel (`p = 0.0001`); optimised reduced mean duplicate assignments (`7.63` vs. `8.87`, `p = 0.0248`).
- **What to highlight:** Overall verdict across 90 runs is **22 optimised wins, 27 baseline wins, 41 mixed trade-offs** — no claim of universal superiority, and p-values carry explicit multiple-comparisons caveats.

### Step 8 — Explain Recommendations in Decision Intelligence (`Decision Intelligence`)
- Open **Decision Intelligence** (`decision`) — data loads live from `GET /api/decision-intel/evidence`.
- Walk through:
  1. Evidence-backed **operational recommendations** citing real batch IDs.
  2. **Confidence and provenance classifications** (`synthetic_stress_scenario`, `controlled_simulation`, etc.).
  3. **Allocation explanations** distinguishing **recorded** inputs, **reconstructed** context, and **legacy** omissions.
  4. **JSON / CSV Export** buttons (provenance preserved, formula injection neutralized).
  5. Cross-view link back to **Scenario Explorer** (`explorer`) or **Agent Coordination** (`agents`).

### Step 9 — Demonstrate a Real Limitation / Failure Condition (`STBATCH-MXXBARAM-7` → `env_combined_extreme`)
- Inspect **`env_combined_extreme`** (*Combined Extreme Conditions*) in Stress Tests or Decision Intelligence warnings:
  - Containment collapsed to **`0/5` baseline vs. `0/5` optimised** (`811` vs. `823 ha` median burned area).
  - Reassignment churn surged to **`130` (optimised) vs. `22` (baseline)** across 5 pairs.
  - Water demand peaked at **`92.9%` utilization (`1.84×` tank turnover)**.
  - Heuristic risk scorer **saturated**: **`3,489 / 3,968` unburned cells (`87.9%`)** flagged `HIGH`/`CRITICAL` (`precision = 0.072`, `specificity = 0.129`, `recall = 1.000`, `F1 = 0.134`).
- Also point to **`fleet_severe_scarcity`** (`1` engine, `100` cap): `0/5` vs. `0/5` contained, `342` vs. `347 ha`.

### Step 10 — Explain How the System Identifies That Limitation
- Show the automated warning badges generated by F5 and surfaced by F6:
  - `predictive_high_false_positives` — catches low precision (`7.2%`) and risk-saturation behavior automatically instead of bragging about `100%` recall.
  - `repeated_reassignment` — surfaces single-step Hungarian churn (`130` vs. `22`).
  - `excessive_resource_consumption` — reports both bounded utilization and tank turnover ratio.
  - `degenerate_statistical_comparison` — flags zero-variance mild runs where Wilcoxon `p` is undefined (`null`).
  - `insufficient_sample_size` — warns when predictive batches use small `n=3`.
- **Closing Takeaway (15 sec):** *"The scientific value of THE FIRELINE is not pretending one algorithm always wins — it is building controlled, reproducible evidence that tells operators **when** coordination helps, **when** it incurs trade-offs, and **when** physical or model limits break down."*
