# FastCollision Leaderboard — Suite v3 (12 Scenarios)

All official tables are **1 table per backend**, **3 methods × 3 tiers = 9 rows each**, **maintainer-verified apples-to-apples on reference hardware** (**Apple M5** for Metal; the **exact same NVIDIA Tesla T4** for CUDA and Warp) against the frozen CPU spatial-hash oracle (`Sources/fcd-bench/Oracle.swift` / `cuda/bench/oracle.hpp`) across **12 dynamic temporal trajectories (Suite v3)** (`Invalid == 0` required on all 12 scenes).

---

## Recall-Target Tiers (Pareto Frontier)

Tiers are defined by **recall target, not by algorithm name**. Any method with tunable speed/recall configs (e.g., stride, probe budget, candidate cap) is rated across **all 3 tiers** without regressing its faster tier:

- **Tier 1 — Exact (`100.0%` VT & EE crit):** Zero misses.
- **Tier 2 — High-Recall (`≥ 99.5%` VT & EE crit):** Near-exact temporal collision detection.
- **Tier 3 — Fast (`≥ 95.0%` VT & EE crit):** Maximum GPU speed where ~1–5% lower recall is tolerable in closed-loop simulation.

> **Speed vs. Recall Policy:** Always-on recall improvements to an existing tier should stay within `≤ 1–5%` runtime cost. Larger speed sacrifices for marginal recall must preserve the faster config or expose a tunable budget so the method is rated in each tier independently.

---

## 1. Metal (`Apple M5`, `bash scripts/score.sh` — Suite v3, 12 scenes)

| Method | Tier | Config | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `bvh8` | Tier 1 (Exact `100%`) | `exact, s=1` | **5.716 ms** | 100.0% | 100.0% | 100.0% | 100.0% | PASS |
| `bvh8` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `bvh8` | Tier 3 (`≥95%`) | `amort, s=2` | **4.652 ms** | 100.0% | 98.2% | 98.8% | 97.7% | PASS |
| `st-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `st-knn` | Tier 2 (`≥99.5%`) | `hash s=2` | **3.975 ms** | 99.9% | 99.7% | 99.7% | 99.1% | PASS |
| `st-knn` | Tier 3 (`≥95%`) | — | — | — | — | — | — | *(open)* |
| `meshlet-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `meshlet-knn` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `meshlet-knn` | Tier 3 (`≥95%`) | `s=6` | **2.496 ms** | 99.9% | 99.0% | 99.4% | 97.4% | PASS |

*(Also tracked in `score.sh`: `st-knn (hash s=1)` Tier 2 = `4.458 ms`, `100.0% VT / 99.7% EE` Crit, `99.9% / 99.2%` Top-4.)*

---

## 2. CUDA (`NVIDIA Tesla T4`, `bash scripts/score_cuda.sh --device-only` — Suite v3, 12 scenes)

| Method | Tier | Config | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `bvh8` | Tier 1 (Exact `100%`) | `exact, s=1` | **6.228 ms** | 100.0% | 100.0% | 100.0% | 100.0% | PASS |
| `bvh8` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `bvh8` | Tier 3 (`≥95%`) | `amort, s=2` | **4.815 ms** | 100.0% | 98.2% | 98.8% | 97.7% | PASS |
| `st-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `st-knn` | Tier 2 (`≥99.5%`) | `hash s=2` | **3.866 ms** | 99.9% | 99.7% | 99.7% | 99.0% | PASS |
| `st-knn` | Tier 3 (`≥95%`) | — | — | — | — | — | — | *(open)* |
| `meshlet-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `meshlet-knn` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `meshlet-knn` | Tier 3 (`≥95%`) | `s=6` | **2.319 ms** | 99.9% | 99.0% | 99.4% | 97.5% | PASS |

*(Also tracked in `score_cuda.sh`: `st-knn (hash s=1)` Tier 2 = `4.602 ms`, `100.0% VT / 99.7% EE` Crit, `99.9% / 99.2%` Top-4.)*

---

## 3. Warp (`NVIDIA Tesla T4`, `bash scripts/score_warp.sh` — Suite v3, 12 scenes, same T4 as CUDA)

| Method | Tier | Config | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `bvh8` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | *(open)* |
| `bvh8` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `bvh8` | Tier 3 (`≥95%`) | — | — | — | — | — | — | *(open)* |
| `st-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `st-knn` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `st-knn` | Tier 3 (`≥95%`) | `4-lane tile` | **7.534 ms** | 99.9% | 99.3% | 99.7% | 98.4% | PASS |
| `meshlet-knn` | Tier 1 (Exact `100%`) | — | — | — | — | — | — | — |
| `meshlet-knn` | Tier 2 (`≥99.5%`) | — | — | — | — | — | — | *(open)* |
| `meshlet-knn` | Tier 3 (`≥95%`) | — | — | — | — | — | — | *(open)* |

*(For contributor-reported NVIDIA L40 Warp numbers at PR #56 — `0.651 ms` — see [docs/warp.md](docs/warp.md).)*

---

## Reference Baselines (Not Hillclimb Targets)

| Baseline | Hardware / Suite | Sum GPU ms | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `grid-hash (exact)` (Metal) | Apple M5 / Suite v3 (12) | **30.008 ms** | 99.7% | 99.2% | 99.8% | 99.3% | 0.31x | PASS |
| `grid-hash (exact)` (CUDA) | Tesla T4 / Suite v3 (12) | **25.874 ms** | 99.7% | 99.1% | 99.8% | 99.3% | 0.31x | PASS |
| `Metal Hardware RT` (`baselines/metal_rt/`) | Apple M5 / Suite v2 (9) | **42.280 ms** | — | — | — | — | — | REF |
| `BVTT Front Tracking` (`baselines/bvtt_front/`) | Apple M5 / Suite v2 (9) | **64.675 ms** | — | — | — | — | — | REF |
| `GIPC Morton LBVH` (`baselines/gipc_lbvh/`) | Tesla T4 / Suite v2 (9) | **299.354 ms** | exhaustive | exhaustive | — | — | — | REF |
| `Newton / Warp` (default `16/32` slots, PR #68*) | Separate GPU / Suite v3 (12) | **33.781 ms*** | 68.8% | 87.9% | 72.0% | 90.5% | 3923x | FAIL |
| `Newton / Warp` (overflow-free `201/351` slots*) | Separate GPU / Suite v3 (12) | **34.832 ms*** | 100.0% | 100.0% | 100.0% | 99.8% | 3923x | REF |

*\*`Newton / Warp` (PR #68) ran `~18×` slower than `st-knn s=2` on that GPU; default `16/32` slots silently drop 95M VT / 435M EE entries.*

*`Metal Hardware RT`, `BVTT Front Tracking`, and `GIPC Morton LBVH` now compile the canonical Suite v3 scenes (`bench/scenes.hpp` / `Sources/fcd-bench/SuiteScenes.swift`) instead of private Suite v2 copies. The REF numbers above were measured on Suite v2 (9 scenes) and need re-measurement on reference hardware before they are comparable to the Suite v3 tables.*

---

## See Also
- **[README.md](README.md)** — quickstart, APIs, and open challenges
- **[AUTHORS.md](AUTHORS.md)** — all 24 paper co-authors & PR credits
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — 3-tier rules & submission checklist
