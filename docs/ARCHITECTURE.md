# THE FIRELINE — System Architecture

> **Status:** Research and decision-support prototype (not operationally certified).  
> **Primary Runtime:** React 19 + TypeScript + Vite SPA served by Express (`server.ts`) on port `3000`, with file-backed JSON stores under `.data/`.

---

## 1. Problem Statement

Wildfire response coordination requires allocating scarce, heterogeneous firefighting resources (ground engines, hand crews, helicopters, air tankers, and reconnaissance drones) across rapidly changing terrain and weather while navigating physical barriers (water bodies, firebreaks, non-combustible rock), finite tank capacities, and incomplete situational awareness.

THE FIRELINE investigates how deterministic spatial wildfire simulation, bounded environmental data ingestion, autonomous multi-agent routing, single-step Hungarian resource matching, paired statistical benchmarking, stress testing, and explainable decision intelligence can be unified in a transparent prototype that **exposes trade-offs and failure modes** rather than hiding them behind single aggregate scores.

---

## 2. High-Level Architecture

```text
┌───────────────────────────────────────────────────────────────────────────┐
│                         React 19 + Vite Frontend                          │
│  Command · Simulation · Predictive · Resources · Agents · Evaluation      │
│  Environmental Data · Scenario Explorer · Decision Intel · AI Console     │
└───────────────────────────────────┬───────────────────────────────────────┘
                                    │ JSON REST (/api/*) via src/lib/api.ts
┌───────────────────────────────────▼───────────────────────────────────────┐
│                       Express Backend (server.ts)                         │
│  State & Overview · Incidents & Resources · Predictive Store              │
│  Multi-Seed Experiments · Env Data (F3) · Stress Tests (F5)               │
│  Decision Intel Evidence (F6) · Modular AI / Adaption Proxy (server-only) │
└───────────────────────────────────┬───────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼───────────────────────────────────────┐
│                      Local JSON Persistence (.data/)                      │
│  fireline-state.json · experiments-store.json · stress-tests-store.json   │
│  adaption-log.json · (optional server-side env-data / predictive stores)  │
└───────────────────────────────────────────────────────────────────────────┘
```

All simulation, pathfinding, Hungarian allocation, statistical aggregation, stress-test evaluation, and Decision Intelligence computation reuse shared pure TypeScript modules under `src/`, allowing deterministic execution in both browser and Node.js (`tsx`) test/server environments.

---

## 3. Simulation Methodology (`src/engine/`)

- **Spatial Domain:** `64 × 64` grid (`4,096` cells), `100 m × 100 m` per cell (`1 ha`), `40.96 km²` total domain, `10 min` per simulation tick.
- **Cell States:** `Unburned`, `Burning`, `Burned`, `Firebreak`, `Water` (plus non-combustible `bare_rock` vegetation type).
- **Terrain Presets:** `cedar_ridge` (Cedar Ridge Watershed), `mesa_canyon` (Redrock Mesa Canyon), and `delta_basin` (Timberline River Basin). All terrain elevations, ecological zones, and settlement zones are **procedurally synthesized**, not real DEM or GIS data.
- **Environmental Parameter Bounds (`ENV_PARAM_BOUNDS`):**

| Parameter | Default | Bounds | Step | Unit |
|---|---:|---|---|---|
| `windDirectionDeg` | `315` (NW→SE) | `0 – 355` | `5` | `°` |
| `windSpeedKmh` | `28` | `0 – 80` | `2` | `km/h` |
| `humidityPct` | `24` | `5 – 95` | `1` | `%` |
| `temperatureC` | `33` | `10 – 50` | `1` | `°C` |
| `vegetationDensity` | `1.0` | `0.1 – 1.5` | `0.05` | `×` |
| `vegetationMoisturePct` | `18` | `5 – 80` | `1` | `%` |
| `terrainElevationOffsetM` | `0` | `-200 – 800` | `25` | `m` |
| `terrainSlopeFactor` | `1.15` | `0.0 – 2.5` | `0.05` | `×` |

- **Propagation Safeguards (E4.2 Verified):**
  - Deterministic seeded PRNG (no `Math.random()` in controlled runs).
  - Diagonal spread is blocked across diagonal `Water` or `Firebreak` walls to prevent corner-tunneling.
  - `bare_rock` remains non-combustible even adjacent to active `Burning` cells under maximum environmental settings.
- **Containment Metric:** Geometric active-perimeter containment — measures the fraction of burning-cell perimeter edges bordered by `Water` or `Firebreak` (map boundaries excluded; returns `100%` when `0` active burning cells remain; burned interior cells do **not** falsely inflate containment).

---

## 4. Environmental Data Pipeline (`src/envData/`, `server/envData*.ts`)

- **Ingestion Formats:** CSV (handles UTF-8 BOM, CRLF, RFC-4180 quotes, partial columns) and JSON (arrays, wrapped observation lists, nested objects). Malformed JSON is rejected safely.
- **Normalization & Validation:** Automatic unit conversions, land-cover alias normalization, duplicate/missing-value detection, suspicious/impossible range flagging, invalid date/coordinate checks, mixed-unit warnings, and spatial/temporal coverage diagnostics.
- **Provenance Tagging:** Explicitly separates `synthetic`, `observed`, `derived`, `imputed`, and `missing_default` values at field/scenario level.
- **Offline Execution:** `offlineRunner.ts` executes deterministic CA simulations driven by validated datasets, strictly clamping extreme inputs to `ENV_PARAM_BOUNDS` and supporting temporal wind/weather schedules.
- **Persistence:** `EnvDataStore` persists datasets and scenario assets without duplicating raw file contents inside scenario bundles. When no server-side dataset store is present on disk, F3 falls back cleanly to browser `localStorage`.
- **Safe Exports:** CSV and JSON serializers preserve provenance metadata and neutralize CSV formula injection (`=`, `+`, `-`, `@` prefixes).

---

## 5. Multi-Agent Coordination (`src/agents/`)

- **Canonical Fleet Model (`fleetModel.ts`):** Unifies legacy `AG-*` and `UNIT-*` identifiers into 8 canonical unit definitions (7 enabled in the standard F1/F2 benchmarks, `UNIT-E05` disabled; total initial enabled capacity = **`640` water/retardant units**):
  - Ground engines (`UNIT-E12`, `UNIT-E19`, `UNIT-E05` disabled): speed `5`, capacity `100`, cost `20`, range `2.4`, power `0.68`, cooldown `1`, crew `4`.
  - Hotshot crews (`UNIT-HS04`, `UNIT-HS09`): speed `3`, capacity `60`, cost `12`, range `1.9`, power `0.74`, cooldown `1`, crew `20`.
  - Helicopter (`UNIT-HT07`): speed `10`, capacity `120`, cost `25`, range `3.1`, power `0.84`.
  - Air Tanker (`UNIT-AT02`): speed `14`, capacity `200`, cost `40`, range `4.0`, power `0.90`, cooldown `2`.
  - Recon Drone (`UNIT-DR01`): speed `12`, capacity `0`, suppression power `0` — strictly isolated from suppression assignments so it never blocks suppression units.
- **Pathfinding & Reachability (`pathfinding.ts`):** Ground units route via A*/Dijkstra with diagonal corner-cutting blocked across water/firebreak barriers. Aerial units bypass terrain/water obstacles.
- **Shared Movement Fairness (F2.1):** Both `baseline_nearest` and `optimized_hungarian` strategies share identical blocked-path detection and dynamic A* rerouting inside the experiment loop, ensuring allocation differences — not movement bugs — drive comparisons.
- **Response-Time Integrity (F2.1):** `initialDispatchTick` is preserved independently from latest reassignment timestamps so response time reflects actual dispatch-to-arrival duration.
- **Threat Scoring (`threatScoring.ts`):** Prioritizes active burning cells using fire intensity, spread potential, and proximity to ecological/wildlife and settlement asset zones.

---

## 6. Resource Optimisation Methodology (`src/optimization/`)

- **Baseline Strategy (`baseline_nearest`):** Assigns each available suppression unit to its nearest reachable active burning cell (excluding `recon_drone` from claiming suppression targets).
- **Optimised Strategy (`optimized_hungarian`):** Constructs a cost matrix combining travel/accessibility cost, threat priority, water readiness, and spacing constraints; unreachability across ground barriers is scored as `Infinity`. Solves single-step bipartite assignment via the Hungarian algorithm (`hungarian.ts`).
- **Utilisation & Turnover Metrics (F2.1):**
  - `resourceUtilizationPct`: `%` of **total available capacity** (`initial enabled capacity + cumulative refills`) expended, bounded `[0, 100]`.
  - `tankTurnoverRatio`: `cumulative water consumed / initial single-tank capacity` (expressed in tank-loads, e.g., `1.30` tanks when refills occur).
- **Experiment Runner & Statistical Integrity (`multiSeedRunner.ts`, `multiSeedStats.ts`):**
  - Pair `0` uses `normalizeSeed(baseSeed)`; pairs `1..N-1` derive deterministic unique `uint32` seeds via a 32-bit Murmur3 avalanche mixer with collision guard.
  - Positive paired differences always favor **Optimized (Hungarian)**.
  - Reports median, mean, IQR, exact two-sided Wilcoxon signed-rank test (excluding zeros within `1e-6`, averaging tied ranks), paired Student-*t* 95% CI (mean diff), deterministic percentile bootstrap 95% CI (`1,000` resamples, median diff), and 2×2 containment contingency.
  - `timeToContainmentMin` retains `null` for uncontained runs; `commonContainedTimeMetric` strictly conditions on **both** `baseline.contained === true` and `optimized.contained === true` with finite non-null times.

---

## 7. Predictive Risk Methodology (`src/predictive/`)

- **Feature Engineering (`featureEngineering.ts`):** Extracts per-cell terrain, fuel, moisture, wind alignment, neighborhood burning state, and optional historical risk features.
- **Heuristic Baseline & Random Forest (`riskPredictor.ts`, `randomForest.ts`):** Produces `0–100` uncalibrated risk scores and discrete risk classes (`LOW`, `MODERATE`, `HIGH`, `CRITICAL`). Supports optional in-app Random Forest training stored in `predictiveStore`.
- **Synthetic Evaluation (`evaluation.ts`):** Evaluates `t=0` risk classes against `12`-step (`120`-minute) synthetic CA spread, emitting explicit confusion matrices (`tp`, `fp`, `tn`, `fn`), `precision`, `recall`, `specificity`, `f1`, `accuracy`, and an `uncalibratedScoreWarning`.

---

## 8. Stress-Testing Framework (`src/stressTesting/`, `server/stressTest*.ts`)

Supports four reproducible batch families persisted in `.data/stress-tests-store.json`:
1. `environmental` (`7` scenarios) — extreme wind/RH, vegetation dryness, dense fuel, steep terrain, shifting wind, combined extreme, and mild conditions.
2. `ignition_pattern` (`7` scenarios) — single baseline, multi-front, near assets, far from agents, toward ecology, toward settlement, near boundary.
3. `resource_fleet` (`6` fleets) — full (`8` units), half, severe scarcity (`1` engine), ground-only, aerial-heavy, mixed balanced.
4. `predictive_eval` (`3` presets) — synthetic `12`-step forecast evaluation across `cedar_ridge`, `mesa_canyon`, and `delta_basin`.

Automated failure detectors emit structured warnings (`warning` / `info` / `critical`): `unreachable_target`, `repeated_reassignment`, `unattended_threats`, `excessive_resource_consumption`, `predictive_high_false_positives`, `early_boundary_contact`, `insufficient_sample_size`, and `degenerate_statistical_comparison`.

---

## 9. Decision Intelligence Architecture (`src/decisionIntel/`, `server/decisionIntelRoutes.ts`)

- **Read-Only Evidence Endpoint:** `GET /api/decision-intel/evidence` reads `experimentStore` and `stressTestStore` and returns `{ multiSeedExperiments, stressBatches, lastUpdatedAt }`.
- **Deterministic Synthesis (`engine.ts`):**
  - `buildExplainableAllocations()` strictly differentiates **recorded** assignment reasons, **reconstructed** contextual evidence, and **legacy** missing fields.
  - `analyzeStrategyEvidence()` aggregates win/loss/trade-off patterns without claiming universal superiority.
  - `buildExplainableRiskSummary()` detects live and persisted risk-saturation regimes (`>= 50%` high/critical cells).
  - `generateOperationalRecommendations()` outputs typed, severity-ranked recommendations citing concrete batch/scenario IDs and confidence/provenance labels.
- **Exports (`exportUtils.ts`):** Deterministic JSON and CSV report serialization with CSV formula-injection neutralization.

---

## 10. Modular AI & Adaption AI Integration (`server/aiAdapters.ts`, `server/adaptionClient.ts`)

- **Security Boundary:** All API keys (`GEMINI_API_KEY`, `ADAPTION_API_KEY`) live strictly in server-side `process.env`. No secret keys are sent to or entered in the browser.
- **Adaption AI Client:** Targets the official Responses API (`https://api.prod.adaptionlabs.ai/api/v1/responses`, default model `qwen3.5-397b`, adapter version `1.1.0`, default timeout `60,000 ms`) with strict JSON/text grounding validators (`server/groundingUtils.ts`) that cross-check numeric claims and provenance disclosures against the live simulation snapshot.
- **Graceful Degradation:** When keys are unconfigured, the app reports unconfigured status cleanly while all simulation, evaluation, stress testing, and Decision Intelligence features continue operating fully offline.

---

## 11. REST API Surface

| Group | Endpoints |
|---|---|
| Health & State | `GET /api/health`, `GET /api/overview`, `POST /api/simulation/sync`, `POST /api/simulation/reset-store` |
| Incidents & Resources | `GET/POST /api/incidents`, `PATCH /api/incidents/:id`, `GET /api/resources`, `POST /api/resources/:id/deploy`, `POST /api/resources/:id/recall` |
| Predictive | `GET /api/predictions`, `GET /api/predictive/state`, `POST /api/predictive/dataset`, `POST /api/predictive/train`, `DELETE /api/predictive/model`, `DELETE /api/predictive/dataset` |
| Agents & Single-Seed Experiments | `GET /api/agents/spec`, `GET /api/experiments/spec`, `GET/POST/DELETE /api/experiments`, `DELETE /api/experiments/:id` |
| Multi-Seed Benchmarks (F1/F2/E4.4b) | `GET/POST/DELETE /api/experiments/multi-seed`, `DELETE /api/experiments/multi-seed/:id` |
| Environmental Data (F3) | `GET /api/env-data`, `POST/DELETE /api/env-data/datasets`, `POST/DELETE /api/env-data/scenarios`, `POST /api/env-data/scenarios/:id/run` |
| Stress Testing (F5) | `GET /api/stress-tests`, `POST /api/stress-tests/run`, `POST /api/stress-tests`, `DELETE /api/stress-tests/:id` |
| Decision Intelligence (F6) | `GET /api/decision-intel/evidence` |
| AI / Adaption Grounded Pathways | `GET /api/adaption/status`, `GET/DELETE /api/adaption/logs`, `POST /api/adaption/analyze`, `GET /api/ai/providers`, `GET /api/ai/history`, `POST /api/ai/analyze` |

All `17` read-only `GET` endpoints returned `HTTP 200` during Stage F7 verification.
