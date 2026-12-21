# THE FIRELINE — Known Limitations & Scientific Caveats

> **Core Disclosure:** THE FIRELINE is a **research and decision-support prototype**. It is **not** an operational wildfire forecasting tool, fire-agency dispatch system, or life-safety recommendation engine. All built-in presets, terrain elevations, fuel types, weather scenarios, and benchmark runs are **synthetic**.

---

## 1. Wildfire Physics & Environmental Simplifications

- **Probabilistic cellular automaton (`64 × 64`, `100 m` cells, `10 min/step`):** Approximates surface spread heuristics rather than solving full coupled fire–atmosphere physics (e.g., Rothermel/FARSITE/WRF-Fire).
- **Omitted physical phenomena:**
  - Ember spotting and long-range firebrand ignition.
  - Crown-fire transitions and vertical fuel-strata dynamics.
  - Diurnal weather recovery, radiative heat feedback, and smoke-plume optics.
  - Real DEM terrain rasters, verified fuel-moisture models, and real road/access networks (unless user-supplied via F3, which still maps to the synthetic CA parameters clamped to `ENV_PARAM_BOUNDS`).
- **Ecological & settlement assets:** Represented as simplified synthetic grid zones, not real cadastral structures or biodiversity surveys.

---

## 2. Multi-Agent & Optimisation Limitations

- **Single-step centralized Hungarian matching:** Solves instantaneous bipartite matching per tick without multi-horizon stochastic planning, receding-horizon lookahead, or reinforcement learning.
- **Reassignment churn under volatile fronts:** Without multi-step commitment planning, rapidly growing fires cause repeated target switching (e.g., `130` optimised vs. `22` baseline reassignments across `5` pairs in `env_combined_extreme`; `99` vs. `41` in `ign_near_boundary`).
- **Sequential in-tick reservation:** Agents act sequentially inside each simulation tick; overlapping targets can still incur zero-effect interventions on fast-burning cells.
- **Logistics omissions:** Tanker refill queues, aerial deconfliction altitudes, flight-fuel endurance, crew fatigue/shift limits, water-source depletion, and interagency radio latency are **not** modeled.
- **Capacity ceilings:** Under `fleet_severe_scarcity` (`1` engine) or `env_combined_extreme`, coordination logic cannot overcome physical suppression deficits (`0/5` contained for both strategies).

---

## 3. Statistical & Experimental Caveats

- **Synthetic Monte Carlo seeds:** Paired seeds in the `3 × 30` F1/F2 benchmarks share identical fixed terrain, weather, ignition, and fleet setups. Resulting p-values measure **RNG variation across synthetic runs**, not independent real-world wildfire incidents.
- **Multiple comparisons (unadjusted p-values):** Exact two-sided Wilcoxon signed-rank p-values are reported per metric and per preset (`3 presets × 14 metrics = 42` tests). No Holm-Bonferroni or FDR correction is applied automatically; exploratory p-values **must not** be presented as statistically conclusive family-wise proof.
- **Conditional containment-time bias:** `commonContainedTimeMetric` restricts timing comparisons strictly to mutually contained pairs (`21/30` Cedar Ridge, `15/30` Mesa Canyon, `20/30` Delta Basin). This avoids coercing `null` uncontained runs to `0` or `300 min`, but conditions on easier fires when censoring occurs.
- **Small sample sizes in F5:** Stress-test suites use `n=5` pairs per scenario (and `n=3` in `STBATCH-MXXBGBCW-3` predictive eval, explicitly flagged `insufficient_sample_size`). They serve as diagnostic stress probes, not high-powered confirmatory studies.
- **Degenerate mild comparisons:** In `env_mild_conditions`, all paired burned-area differences were `0`, leaving Wilcoxon `p` undefined (`null`), flagged via `degenerate_statistical_comparison`.
- **Marginal medians vs. paired differences:** As seen in Delta Basin `duplicateAssignments` (marginal median `7.0` opt vs. `6.0` base, yet paired median difference `+1.0` favoring opt, `16W/7L/7T`), skewed distributions require inspecting paired outcomes alongside marginal summaries.

---

## 4. Predictive Risk & AI Limitations

- **Uncalibrated `0–100` risk scores:** Risk outputs are **not** calibrated burn probabilities.
- **Extreme-weather risk saturation:** In `env_combined_extreme`, `3,489 / 3,968` unburned cells (`87.9%`) were labeled `HIGH`/`CRITICAL`, producing `recall = 1.000` at the cost of `precision = 0.072` and `specificity = 0.129` (`F1 = 0.134`).
- **Class-imbalance accuracy inflation:** Raw accuracy (`0.984–0.988`) in sparse-fire scenarios is dominated by true negatives; `precision`, `recall`, and `F1` must be inspected instead.
- **Synthetic outcome labels:** Predictive evaluation compares `t=0` risk labels against `12`-step synthetic CA spread, not historical fire-perimeter perimeters.
- **Optional external LLM pathways:** Gemini and Adaption AI integrations require server-side API keys and are strictly advisory briefing tools subject to upstream availability, latency, and grounding checks.

---

## 5. Platform & Verification Limitations

- **File-backed local persistence (`.data/*.json`):** Designed for single-node research prototyping — not multi-tenant concurrent production databases.
- **Large uncompressed evidence payload:** `GET /api/decision-intel/evidence` returns the full JSON store (~`924 KB` uncompressed/unpaginated), acceptable locally but worth paginating/compressing before wide deployment.
- **F3 persistence fallback:** No `.data/env-data-store.json` is pre-seeded; browser `localStorage` serves as fallback when no server-side dataset has been saved.
- **No automated browser/E2E suite in container:** Headless browser tooling (Playwright/Puppeteer/Chromium) is not installed in the execution environment; visual UI rendering, download dialogs, and DevTools console logs require manual browser verification.
- **No in-container Git metadata:** `.git` is absent inside the workspace container; remote GitHub synchronization must be checked and executed manually through the AI Studio GitHub panel.
