# Phase F/G — SimBin-style Offline Mechanism Result

Date: 2026-07-12 · Validation-only · CPU-only · Branch: feature/geometry-simbin-study

> **⚠ Regime note (budget = RETAINED fraction).** Budgets here are **retained** (`B = round(frac·n)`, `E = n − B` evicted). So **25% = evict 75%** and **12.5% = evict 87.5%** — a **severe-compression** offline regime, **not** the canonical KeyDiff/SimBin evict-25% point. The KeyDiff-within-bin and global-KeyDiff arms in this factorial are therefore severe-regime comparisons; do not read them as a mild-regime KeyDiff reproduction. See `docs/BUDGET_REGIME_AUDIT.md`.

- Capture: `results/g1_longbench_capture/20260712T054705Z` · 32 docs · eval scored: **False** · generation: **False**
- Utility = retained decode-oracle mass; **fraction = retained / global-oracle ceiling** (top-B by oracle). Higher = better. Hyperplane seeds median-collapsed; examples bootstrapped.
- Primary arm: `lsh_post_centered_webster_oldest` (centred post-RoPE LSH + Webster evictions + oldest-within-bin).

## 1. The eight primary comparisons (oracle_sum fraction, A − B, primary bin scale)

Paired per-example difference; example-clustered bootstrap 95% CI. ＋ = A>B (CI>0), － = A<B (CI<0).

### Budget 25.0%

| comparison (A − B) | Δ fraction | sign |
|---|---|---|
| 1. centred post-RoPE LSH+Webster+oldest vs global exact KeyDiff | -0.1529 [-0.1837, -0.1214] | － |
| 2. centred vs uncentred post-RoPE LSH | -0.0057 [-0.0099, -0.0021] | － |
| 3. centred post-RoPE vs centred pre-RoPE LSH | -0.0241 [-0.0337, -0.0153] | － |
| 4. centred post-RoPE LSH vs matched-count position bins | +0.1375 [+0.1082, +0.1702] | ＋ |
| 5. centred post-RoPE LSH vs exact-occupancy-matched random groups | -0.0294 [-0.0486, -0.0120] | － |
| 6. oldest-within-bin vs random-within-bin | +0.1488 [+0.1166, +0.1841] | ＋ |
| 7. oldest-within-bin vs KeyDiff-within-bin | -0.1359 [-0.1644, -0.1067] | － |
| 8a. Webster vs Hamilton eviction allocation (oldest) | +0.0000 [-0.0002, +0.0003] | 0 |
| 8b. Webster vs equal eviction allocation (oldest) | +0.0374 [+0.0270, +0.0488] | ＋ |

### Budget 12.5%

| comparison (A − B) | Δ fraction | sign |
|---|---|---|
| 1. centred post-RoPE LSH+Webster+oldest vs global exact KeyDiff | -0.1517 [-0.1779, -0.1245] | － |
| 2. centred vs uncentred post-RoPE LSH | -0.0055 [-0.0112, -0.0005] | － |
| 3. centred post-RoPE vs centred pre-RoPE LSH | -0.0190 [-0.0282, -0.0111] | － |
| 4. centred post-RoPE LSH vs matched-count position bins | +0.1337 [+0.1083, +0.1625] | ＋ |
| 5. centred post-RoPE LSH vs exact-occupancy-matched random groups | -0.0207 [-0.0415, -0.0030] | － |
| 6. oldest-within-bin vs random-within-bin | +0.1470 [+0.1195, +0.1771] | ＋ |
| 7. oldest-within-bin vs KeyDiff-within-bin | -0.1258 [-0.1496, -0.1011] | － |
| 8a. Webster vs Hamilton eviction allocation (oldest) | +0.0001 [-0.0000, +0.0002] | 0 |
| 8b. Webster vs equal eviction allocation (oldest) | +0.0616 [+0.0488, +0.0753] | ＋ |

## 2. Retained-utility fraction by arm (primary bin scale, mean over units, 95% CI)

### Budget 25.0%

| arm | oracle_sum fraction | oracle_max fraction | vs global KeyDiff | sign |
|---|---|---|---|---|
| global_oracle | +1.000 [+1.000, +1.000] | +0.995 [+0.995, +0.996] | +0.4089 [+0.3845, +0.4337] | ＋ |
| full_kv | +1.168 [+1.151, +1.185] | +1.149 [+1.135, +1.164] | +0.5771 [+0.5405, +0.6131] | ＋ |
| global_keydiff | +0.591 [+0.566, +0.616] | +0.587 [+0.562, +0.612] | +0.0000 [+0.0000, +0.0000] | 0 |
| global_oldest | +0.469 [+0.424, +0.519] | +0.459 [+0.412, +0.510] | -0.1218 [-0.1628, -0.0785] | － |
| global_random | +0.294 [+0.288, +0.299] | +0.289 [+0.284, +0.295] | -0.2974 [-0.3243, -0.2705] | － |
| lsh_post_centered_webster_oldest | +0.438 [+0.408, +0.471] | +0.430 [+0.399, +0.463] | -0.1529 [-0.1837, -0.1214] | － |
| lsh_post_uncentered_webster_oldest | +0.444 [+0.412, +0.479] | +0.436 [+0.402, +0.471] | -0.1472 [-0.1800, -0.1137] | － |
| lsh_pre_centered_webster_oldest | +0.462 [+0.426, +0.502] | +0.453 [+0.415, +0.494] | -0.1288 [-0.1643, -0.0916] | － |
| lsh_post_centered_webster_random | +0.289 [+0.285, +0.294] | +0.284 [+0.280, +0.288] | -0.3018 [-0.3292, -0.2741] | － |
| lsh_post_centered_webster_keydiff | +0.574 [+0.554, +0.594] | +0.571 [+0.550, +0.592] | -0.0170 [-0.0234, -0.0099] | － |
| lsh_post_centered_hamilton_oldest | +0.438 [+0.408, +0.471] | +0.430 [+0.399, +0.463] | -0.1530 [-0.1838, -0.1214] | － |
| lsh_post_centered_equal_oldest | +0.401 [+0.380, +0.423] | +0.394 [+0.372, +0.418] | -0.1903 [-0.2165, -0.1638] | － |
| position_matched_webster_oldest | +0.301 [+0.289, +0.313] | +0.297 [+0.284, +0.310] | -0.2904 [-0.3185, -0.2629] | － |
| random_matched_webster_oldest | +0.468 [+0.423, +0.516] | +0.457 [+0.412, +0.506] | -0.1236 [-0.1639, -0.0814] | － |

### Budget 12.5%

| arm | oracle_sum fraction | oracle_max fraction | vs global KeyDiff | sign |
|---|---|---|---|---|
| global_oracle | +1.000 [+1.000, +1.000] | +0.992 [+0.991, +0.993] | +0.5319 [+0.5085, +0.5552] | ＋ |
| full_kv | +1.374 [+1.339, +1.408] | +1.329 [+1.300, +1.359] | +0.9054 [+0.8551, +0.9546] | ＋ |
| global_keydiff | +0.468 [+0.445, +0.491] | +0.459 [+0.435, +0.483] | +0.0000 [+0.0000, +0.0000] | 0 |
| global_oldest | +0.339 [+0.299, +0.385] | +0.330 [+0.291, +0.376] | -0.1289 [-0.1663, -0.0865] | － |
| global_random | +0.171 [+0.165, +0.176] | +0.165 [+0.160, +0.170] | -0.2974 [-0.3243, -0.2707] | － |
| lsh_post_centered_webster_oldest | +0.316 [+0.292, +0.344] | +0.309 [+0.284, +0.336] | -0.1517 [-0.1779, -0.1245] | － |
| lsh_post_uncentered_webster_oldest | +0.322 [+0.294, +0.353] | +0.314 [+0.287, +0.345] | -0.1462 [-0.1746, -0.1163] | － |
| lsh_pre_centered_webster_oldest | +0.335 [+0.306, +0.369] | +0.327 [+0.297, +0.360] | -0.1326 [-0.1629, -0.1002] | － |
| lsh_post_centered_webster_random | +0.169 [+0.165, +0.174] | +0.164 [+0.159, +0.168] | -0.2986 [-0.3249, -0.2728] | － |
| lsh_post_centered_webster_keydiff | +0.442 [+0.423, +0.462] | +0.434 [+0.414, +0.454] | -0.0258 [-0.0322, -0.0190] | － |
| lsh_post_centered_hamilton_oldest | +0.316 [+0.292, +0.344] | +0.309 [+0.284, +0.336] | -0.1517 [-0.1780, -0.1245] | － |
| lsh_post_centered_equal_oldest | +0.255 [+0.241, +0.270] | +0.247 [+0.233, +0.263] | -0.2132 [-0.2356, -0.1901] | － |
| position_matched_webster_oldest | +0.183 [+0.174, +0.192] | +0.178 [+0.168, +0.188] | -0.2854 [-0.3122, -0.2599] | － |
| random_matched_webster_oldest | +0.337 [+0.300, +0.380] | +0.328 [+0.291, +0.371] | -0.1309 [-0.1661, -0.0917] | － |

## 3. Primary − global KeyDiff by bin scale

| budget | small | primary | large |
|---|---|---|---|
| 25.0% | -0.1473 [-0.1804, -0.1134] | -0.1529 [-0.1837, -0.1214] | -0.1539 [-0.1844, -0.1227] |
| 12.5% | -0.1470 [-0.1745, -0.1183] | -0.1517 [-0.1779, -0.1245] | -0.1539 [-0.1797, -0.1269] |

## 4. Bin occupancy statistics (centred post-RoPE LSH, primary scale, mean over units)

| budget | possible bins | non-empty | empty frac | occupancy CV | norm. entropy | singletons |
|---|---:|---:|---:|---:|---:|---:|
| 25.0% | 96 | 96.0 | 0.00 | 0.35 | 0.99 | 0.0 |
| 12.5% | 96 | 96.0 | 0.00 | 0.35 | 0.99 | 0.0 |

## 5. Sink & recent-token retention (primary arm, mean over units)

| budget | sink retention (first 4) | recent retention (last 128) |
|---|---|---|
| 25.0% | +0.000 [+0.000, +0.000] | +0.994 [+0.990, +0.997] |
| 12.5% | +0.000 [+0.000, +0.000] | +0.938 [+0.919, +0.956] |

> **Follow-up — does protecting sinks help?** No (`docs/SIMBIN_SINK_PROTECTION_RESULT.md`). Adding sink4 protection to this offline arm raises retained oracle utility by only +0.0017 (25%) / +0.0021 (12.5%), and sink4+recent128 by +0.004–0.006. With **matched** protection on both, SimBin still trails KeyDiff by −0.151 / −0.150 — unchanged from the −0.153 / −0.152 gap here. Sink eviction was not the driver; the oldest-within-bin selector is. (The operational downstream SimBin already protects sink4+recent128.)

## 6. Primary − KeyDiff by layer and head (primary scale)

### Budget 25.0%

| layer | Δ vs KeyDiff | | head | Δ vs KeyDiff |
|---|---|---|---|---|
| 2 | +0.0831 [+0.0600, +0.1068] | | 0 | -0.2181 [-0.2634, -0.1699] |
| 8 | -0.1831 [-0.2402, -0.1258] | | 2 | -0.1397 [-0.1889, -0.0906] |
| 15 | -0.1468 [-0.2015, -0.0882] | | 4 | -0.1898 [-0.2077, -0.1713] |
| 22 | -0.2938 [-0.3313, -0.2570] | | 6 | -0.0641 [-0.0947, -0.0327] |
| 29 | -0.2240 [-0.2499, -0.1967] | |  |  |

### Budget 12.5%

| layer | Δ vs KeyDiff | | head | Δ vs KeyDiff |
|---|---|---|---|---|
| 2 | +0.1135 [+0.0921, +0.1354] | | 0 | -0.1992 [-0.2331, -0.1632] |
| 8 | -0.1905 [-0.2406, -0.1400] | | 2 | -0.1274 [-0.1685, -0.0853] |
| 15 | -0.1568 [-0.2057, -0.1053] | | 4 | -0.2152 [-0.2347, -0.1950] |
| 22 | -0.2823 [-0.3153, -0.2493] | | 6 | -0.0649 [-0.0935, -0.0354] |
| 29 | -0.2421 [-0.2672, -0.2164] | |  |  |

## 7. Conclusions (offline oracle-utility; no downstream/eval)

- **No advantage over global KeyDiff — a large deficit.** Centred post-RoPE LSH + Webster + oldest scores BELOW global exact KeyDiff on retained decode-oracle utility at both budgets (25%: -0.1529 [-0.1837, -0.1214]; 12.5%: -0.1517 [-0.1779, -0.1245]), CIs firmly negative. The private SimBin downstream superiority does NOT reproduce on this offline oracle-utility proxy.
- **The weak link is the oldest-within-bin selector, not (mainly) the grouping.** oldest-within-bin loses to KeyDiff-within-bin on the SAME centred bins (-0.1258 [-0.1496, -0.1011]); oldest also evicts the sink tokens (see §5) since sinks are the oldest positions.
- **Mean-centring does not help oracle utility** for this selector (centred − uncentred = -0.0055 [-0.0112, -0.0005]); see the full comparison table (§1) for the RoPE and matched-control contrasts.
- **Consistent with Phase D.1:** global KeyDiff's cosine score already agrees weakly-positively with decode-oracle importance (ρ≈+0.28), so a KeyDiff-shaped selector is hard to beat on oracle utility; the oracle does not reward the coverage/recency structure a SimBin-style method distributes.

### Decision (per handoff post-F/G rule)

- F/G shows **no meaningful offline advantage** for centred post-RoPE LSH over global KeyDiff or matched controls. Therefore **Phase D.2 is DEFERRED** (do NOT capture the separate oracle components / exact BlockPress trajectory yet).
- **Documented limitation:** the decode-oracle used here is the COMBINED A×‖vW_O‖ oracle (sum + max); it measures per-token retention value, not downstream task accuracy. A SimBin-style advantage, if real, would live in downstream generation — NOT run here (eval remains locked). This offline null does not by itself refute a downstream effect.

### Eval status
- No generation, no eval, no eval_v2 (`eval_scored=False`, `generation=False`). Eval remains locked.
