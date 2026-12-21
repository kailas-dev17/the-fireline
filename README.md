# THE FIRELINE

**Autonomous Wildfire Simulation, Multi-Agent Containment & Explainable Decision-Intelligence Prototype**

THE FIRELINE is an interactive research and decision-support prototype built around a deterministic 64 × 64 cellular-automaton wildfire simulator (`100 m` cells, `40.96 km²` domain, `10 min/step`), coupled with bounded environmental data ingestion, multi-agent A* routing and suppression, Hungarian resource allocation, paired multi-seed statistical benchmarking, stress testing, and explainable decision intelligence.

> **Scientific & Operational Disclaimer:** THE FIRELINE is a **research and decision-support prototype**, **not** an operationally validated wildfire forecasting or dispatch system. Unless a user explicitly imports external environmental observations via the **Environmental Data** module, terrain elevation, fuel maps, ignition scenarios, risk scores, and benchmark outcomes are **synthetic simulation outputs** — not real-world wildfire measurements or certified forecasts.

---

## Core Capabilities

| Stage | Module | Capabilities |
|---|---|---|
| **Core Engine** | `src/engine/` | Seeded deterministic 64 × 64 cellular automaton (`cedar_ridge`, `mesa_canyon`, `delta_basin`), bounded environmental modifiers (`ENV_PARAM_BOUNDS`), diagonal water/firebreak corner-cutting prevention, non-combustible `bare_rock`, geometric perimeter containment metric. |
| **F1 / F2 / F2.1** | `src/agents/`, `src/optimization/` | Canonical 8-unit fleet model (7 enabled by default: 6 suppression + 1 recon drone, `640` initial water/retardant units), ground A*/Dijkstra reachability vs. aerial transit, shared blocked-path rerouting, dispatch-timestamp preservation, Hungarian single-step matching vs. nearest-unit baseline, bounded `resourceUtilizationPct` (including refills) + `tankTurnoverRatio`, exact two-sided Wilcoxon signed-rank tests, paired Student-*t* & deterministic percentile bootstrap 95% CIs, 2×2 containment contingency, multiple-comparisons caveats. |
| **F3** | `src/envData/`, `server/envData*.ts` | Offline CSV (BOM, CRLF, RFC-4180) and JSON environmental dataset ingestion, unit conversion, quality/coverage/provenance validation (`synthetic`, `observed`, `derived`, `imputed`, `missing_default`), clamping strictly to `ENV_PARAM_BOUNDS`, temporal/spatial offline scenario execution, formula-safe CSV/JSON exports. |
| **F4** | `src/visualization/`, `src/components/ScenarioExplorerView.tsx` | Active fire perimeter analysis, threatened ecological/settlement asset scoring, 8 operational agent badges, co-located unit cluster offsets, live workload distribution, multi-seed outcome classification, unified **Scenario Explorer** linking offline scenarios, saved experiments, and stress tests. |
| **F5** | `src/stressTesting/`, `server/stressTest*.ts` | Reproducible synthetic stress suites across Environmental Stress (`7` scenarios), Ignition & Fire Patterns (`7`), Fleet Composition & Scarcity (`6`), and Synthetic Predictive Evaluation (`3` presets), automated failure/warning detectors (unreachable targets, reassignment churn, unattended threats, heavy consumption, false-positive saturation, degenerate comparisons). |
| **F6** | `src/decisionIntel/`, `server/decisionIntelRoutes.ts` | Deterministic explainable decision engine reading live state plus persisted F1/F2 and F5 evidence via `GET /api/decision-intel/evidence`. Produces evidence-backed operational recommendations, confidence/provenance labels, risk-saturation warnings, recorded vs. reconstructed vs. legacy allocation explanations, and formula-safe JSON/CSV report exports. |
| **AI Pathways** | `server/aiAdapters.ts`, `server/adaptionClient.ts` | Server-side-only modular AI briefing console supporting an optional Gemini pathway and an official **Adaption AI** Responses API integration (`https://api.prod.adaptionlabs.ai/api/v1/responses`, default model `qwen3.5-397b`) with strict numeric/provenance grounding validators. |

---

## Application Views

THE FIRELINE exposes 10 views via the persistent navigation sidebar:

1. **Command Center** (`command`) — Incident summary, live metrics, and quick links to simulation, predictive intelligence, and resources.
2. **Wildfire Simulation** (`simulation`) — Interactive 64 × 64 canvas with ignition, firebreak/editing tools, playback timeline, environmental sliders, and telemetry charts.
3. **Predictive Intelligence** (`predictive`) — Live ignition-risk field, vulnerable sectors, propagation lookahead envelopes, dataset quality report, and Random Forest training pipeline.
4. **Resource Management** (`resources`) — Unit readiness, deployment/recall controls, water capacity, and sector coverage.
5. **Agent Coordination** (`agents`) — Autonomous A* pathing, suppression assignments, manual overrides, refill actions, and live coordination metrics.
6. **Performance Evaluation** (`evaluation`) — Single-seed and multi-seed controlled Baseline vs. Hungarian Optimised experiments, statistics, charts, and CSV/JSON export.
7. **Environmental Data** (`envdata`) — CSV/JSON dataset upload, quality validation, provenance tagging, and offline scenario simulation (with one-click apply to live simulation).
8. **Scenario Explorer** (`explorer`) — Persisted offline scenarios, saved multi-seed experiment comparisons, and embedded F5 **Stress Test Explorer**.
9. **Decision Intelligence** (`decision`) — Explainable allocation reasons, evidence-backed recommendations, risk-saturation diagnostics, strategy comparison filter, and JSON/CSV exports.
10. **AI Intelligence** (`ai`) — Server-side grounded briefing console for optional Gemini / Adaption AI integrations with validation logs.

---

## Key Empirical Findings (Summary)

Across the persisted **3 × 30-seed paired F1/F2 benchmarks** (`90` paired runs, `30` steps, `baseSeed = 104729`) and **4 F5 stress-test batches** (`23` synthetic scenarios):

- **No universal winner:** Across the `90` paired F1/F2 runs, Hungarian optimisation (`optimized_better`) won **22/90** pairs (`24.4%`), baseline won **27/90** (`30.0%`), and **41/90** (`45.6%`) were `mixed_tradeoffs`.
- **Terrain matters strongly:**
  - **Mesa Canyon** (`mesa_canyon`): Optimisation raised containment from **16/30 (53.3%)** to **21/30 (70.0%)** and lowered median final burned area from **42.5 ha** to **19.0 ha** (unadjusted Wilcoxon `p = 0.1151`), while paying higher response time (`10.48` → `10.94 min` median, `p = 0.0060`) and lower workload balance (`95.45%` → `93.32%`, `p = 0.0016`).
  - **Cedar Ridge** (`cedar_ridge`): Containment was similar (`22/30` vs. `23/30`), median final burned area tied at **8.5 ha**, while baseline had faster response (`10.65` vs. `11.73 min`, `p < 0.0001`) and higher workload balance (`92.23%` vs. `88.25%`, `p < 0.0001`).
  - **Delta Basin** (`delta_basin`): Baseline achieved higher containment (**23/30, 76.7%** vs. **20/30, 66.7%**), lower mean burned area (`46.83` vs. `57.00 ha` final, `p = 0.1849`), and shorter travel distance (`p = 0.0001`), whereas optimisation reduced mean duplicate assignments (`8.87` → `7.63`, `p = 0.0248`).
- **Known stress failure modes surfaced by F5:**
  - Under **Combined Extreme Conditions** (`env_combined_extreme`), neither strategy contained the fire (`0/5` vs. `0/5`, median burned area `811` vs. `823 ha`), reassignment churn jumped to `130` (optimised) vs. `22` (baseline), and the heuristic risk score saturated (`3,489 / 3,968` unburned cells labeled `HIGH`/`CRITICAL`, yielding `recall = 1.000`, `precision = 0.072`, `specificity = 0.129`, `F1 = 0.134`).
  - Under **Mild Fire Conditions** (`env_mild_conditions`), both strategies contained `5/5` pairs at `2 ha` median burned area, triggering `degenerate_statistical_comparison`.
  - Under **Severe Scarcity** (`1` engine, `100` water capacity), neither strategy contained any run (`0/5` vs. `0/5`, median `342` vs. `347 ha`).

All p-values are unadjusted exact two-sided Wilcoxon tests across synthetic Monte Carlo seeds and **must not** be interpreted as statistically conclusive family-wise proof or real-world performance guarantees. See [`docs/EXPERIMENTAL_RESULTS.md`](docs/EXPERIMENTAL_RESULTS.md) for full numerical tables.

---

## Documentation Index

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System architecture, simulation equations/bounds, data pipeline, coordination, optimisation, AI grounding, and API routes.
- [`docs/EXPERIMENTAL_RESULTS.md`](docs/EXPERIMENTAL_RESULTS.md) — Complete verified results from all 3 F1/F2 benchmarks and 4 F5 stress-test batches.
- [`docs/JUDGE_DEMO_GUIDE.md`](docs/JUDGE_DEMO_GUIDE.md) — 10-step live demonstration script grounded in persisted evidence (including real limitations).
- [`docs/LIMITATIONS_AND_CAVEATS.md`](docs/LIMITATIONS_AND_CAVEATS.md) — Scientific caveats, statistical assumptions, modeling omissions, and prototype boundaries.
- [`docs/STAGE_F7_FINAL_REPORT.md`](docs/STAGE_F7_FINAL_REPORT.md) — Stage F7 QA audit, test results, data checksums, and verification status.

---

## Local Setup & Execution

### Prerequisites
- Node.js `20+` (or `22+`) and npm

### Install & Configure
```bash
npm install
cp .env.example .env
```

All API keys are strictly server-side and optional for offline simulation, benchmarking, stress testing, and Decision Intelligence:
- `GEMINI_API_KEY` — Optional; enables server-side Gemini AI briefing pathway.
- `ADAPTION_API_KEY` — Optional; enables server-side Adaption AI Responses API briefing (`ADAPTION_AI_ENDPOINT`, `ADAPTION_AI_MODEL`, `ADAPTION_AI_TIMEOUT_MS` optional overrides).
- `APP_URL` — Hosting origin URL used by platform runtime.

Never expose private API keys via `VITE_*` client environment variables.

### Run Development Server
```bash
npm run dev
```
Runs Express + Vite middleware via `tsx server.ts` on `http://localhost:3000`.

### Type-Check & Production Build
```bash
npm run lint    # tsc --noEmit
npm run build   # vite build -> dist/
npm start       # node server.ts
```

### Run Automated Test Suites
```bash
npx tsx src/decisionIntel/f6DecisionIntel.test.ts
npx tsx src/stressTesting/f5StressTesting.test.ts
npx tsx src/visualization/f4OperationalIntel.test.ts
npx tsx src/envData/f3EnvData.test.ts
npx tsx src/optimization/f1f2Coordination.test.ts
npx tsx src/engine/e42Verification.test.ts
npx tsx src/optimization/e44aMultiSeed.test.ts
npx tsx src/optimization/e44bIncremental.test.ts
npx tsx server/aiPathwayGrounding.test.ts
npx tsx server/adaptionGrounding.test.ts
```

> **Note:** Running `server/adaptionGrounding.test.ts` appends test entries to `.data/adaption-log.json`. The benchmark stores `.data/experiments-store.json` and `.data/stress-tests-store.json` are not modified by the test suites.

---

## Repository Structure

```text
├── server.ts                  # Express server entry point & Vite dev middleware
├── server/                    # Modular backend routes, JSON stores, AI adapters & grounding tests
│   ├── decisionIntelRoutes.ts # F6 read-only evidence endpoint
│   ├── envData*.ts            # F3 dataset & offline scenario routes/store
│   ├── multiSeedRoutes.ts     # E4.4a/b & F1/F2 validated persistence
│   ├── stressTest*.ts         # F5 stress-test runner routes/store
│   ├── adaptionClient.ts      # Server-side Adaption AI client + grounding checks
│   └── aiAdapters.ts          # Modular AI briefing adapters
├── src/
│   ├── App.tsx                # 10-view navigation shell & live simulation state
│   ├── components/            # Interactive dashboards, canvas & export panels
│   ├── engine/                # 64×64 CA simulation, presets, bounds, metrics & E4.2 tests
│   ├── agents/                # Fleet model, A*/Dijkstra pathfinding, threat scoring & suppression
│   ├── optimization/          # Hungarian solver, baseline vs. optimised runner, stats & exports
│   ├── predictive/            # Feature extraction, heuristic risk, Random Forest & evaluation
│   ├── envData/               # F3 CSV/JSON ingestion, validation, units & offline runner
│   ├── visualization/         # F4 operational intelligence overlays & tests
│   ├── stressTesting/         # F5 stress scenarios, runner, failure warnings & exports
│   ├── decisionIntel/         # F6 explainable decision engine, types, exports & tests
│   └── lib/                   # Shared API client, formatters & Adaption context builder
└── .data/                     # Local JSON persistence (experiments, stress tests, state, logs)
```
