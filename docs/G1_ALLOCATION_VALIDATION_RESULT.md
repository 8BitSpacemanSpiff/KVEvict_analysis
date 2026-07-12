# G1A — Grouping × Allocation Validation Result

Date: 2026-07-12 · Amendment: docs/AMENDMENT_G1A_grouping_allocation.md · Branch: feature/g1-grouping-allocation

- Capture (recovered, bit-exact): `results/g1_longbench_capture/20260712T054705Z`
- Importance (in-group selector): `oracle_sum` (true LU-KV decode oracle)
- Documents: 32 LongBench **validation** examples · eval scored: **False**
- Allocators: A0_occupancy, A1_equal, A2_oracle_mass, A3_oracle_optimal, A4_keydiff
- Grid: layers [2,8,15,22,29], KV heads [0,2,4,6], C {8,16,32}, budgets {12.5%,25%}, seeds {101,202,303}

## 1. Retained utility  f = U_grouped / U_none  (mean over units)

### Budget 12.5%

| family | C | A0 occ | A1 equal | A2 oracle-mass | A3 oracle-opt | A4 keydiff |
|---|---:|---:|---:|---:|---:|---:|
| learned | 8 | 0.9295 | 0.9269 | 0.9919 | 1.0000 | 0.9329 |
| learned | 16 | 0.8938 | 0.8946 | 0.9868 | 1.0000 | 0.8988 |
| learned | 32 | 0.8524 | 0.8517 | 0.9830 | 1.0000 | 0.8590 |
| position | 8 | 0.9267 | 0.9267 | 0.9906 | 1.0000 | 0.9301 |
| position | 16 | 0.9033 | 0.9033 | 0.9858 | 1.0000 | 0.9076 |
| position | 32 | 0.8715 | 0.8715 | 0.9833 | 1.0000 | 0.8774 |
| random | 8 | 0.9991 | 0.9917 | 0.9971 | 1.0000 | 0.9991 |
| random | 16 | 0.9980 | 0.9895 | 0.9943 | 1.0000 | 0.9980 |
| random | 32 | 0.9957 | 0.9861 | 0.9898 | 1.0000 | 0.9958 |

### Budget 25.0%

| family | C | A0 occ | A1 equal | A2 oracle-mass | A3 oracle-opt | A4 keydiff |
|---|---:|---:|---:|---:|---:|---:|
| learned | 8 | 0.9583 | 0.9552 | 0.9897 | 1.0000 | 0.9610 |
| learned | 16 | 0.9374 | 0.9362 | 0.9888 | 1.0000 | 0.9415 |
| learned | 32 | 0.9114 | 0.9085 | 0.9881 | 1.0000 | 0.9170 |
| position | 8 | 0.9541 | 0.9541 | 0.9890 | 1.0000 | 0.9569 |
| position | 16 | 0.9401 | 0.9401 | 0.9890 | 1.0000 | 0.9435 |
| position | 32 | 0.9198 | 0.9198 | 0.9878 | 1.0000 | 0.9244 |
| random | 8 | 0.9996 | 0.9926 | 0.9972 | 1.0000 | 0.9996 |
| random | 16 | 0.9991 | 0.9909 | 0.9947 | 1.0000 | 0.9992 |
| random | 32 | 0.9982 | 0.9887 | 0.9908 | 1.0000 | 0.9983 |

## 2. Paired gaps vs occupancy (A − A0), example-clustered bootstrap 95% CI

Point = mean over docs of (f_A − f_A0); CI resamples the 32 documents.

### A4_keydiff − A0

| family | budget | C | Δf point | 95% CI | sign |
|---|---:|---:|---:|---|---|
| learned | 12.5% | 8 | +0.0034 | [+0.0025, +0.0044] | ＋ |
| learned | 12.5% | 16 | +0.0050 | [+0.0038, +0.0062] | ＋ |
| learned | 12.5% | 32 | +0.0066 | [+0.0052, +0.0080] | ＋ |
| learned | 25.0% | 8 | +0.0027 | [+0.0020, +0.0034] | ＋ |
| learned | 25.0% | 16 | +0.0041 | [+0.0032, +0.0051] | ＋ |
| learned | 25.0% | 32 | +0.0056 | [+0.0044, +0.0067] | ＋ |
| position | 12.5% | 8 | +0.0034 | [+0.0023, +0.0045] | ＋ |
| position | 12.5% | 16 | +0.0043 | [+0.0031, +0.0056] | ＋ |
| position | 12.5% | 32 | +0.0059 | [+0.0044, +0.0074] | ＋ |
| position | 25.0% | 8 | +0.0028 | [+0.0019, +0.0037] | ＋ |
| position | 25.0% | 16 | +0.0034 | [+0.0024, +0.0044] | ＋ |
| position | 25.0% | 32 | +0.0046 | [+0.0034, +0.0058] | ＋ |
| random | 12.5% | 8 | +0.0000 | [+0.0000, +0.0000] | ＋ |
| random | 12.5% | 16 | +0.0000 | [+0.0000, +0.0001] | ＋ |
| random | 12.5% | 32 | +0.0001 | [+0.0001, +0.0001] | ＋ |
| random | 25.0% | 8 | +0.0000 | [+0.0000, +0.0000] | ＋ |
| random | 25.0% | 16 | +0.0000 | [+0.0000, +0.0000] | ＋ |
| random | 25.0% | 32 | +0.0001 | [+0.0000, +0.0001] | ＋ |

- A4_keydiff vs A0 [learned] two-of-three-C positive: 0.125: True (n+=3), 0.25: True (n+=3)
- A4_keydiff vs A0 [position] two-of-three-C positive: 0.125: True (n+=3), 0.25: True (n+=3)
- A4_keydiff vs A0 [random] two-of-three-C positive: 0.125: True (n+=3), 0.25: True (n+=3)

### A2_oracle_mass − A0

| family | budget | C | Δf point | 95% CI | sign |
|---|---:|---:|---:|---|---|
| learned | 12.5% | 8 | +0.0624 | [+0.0566, +0.0691] | ＋ |
| learned | 12.5% | 16 | +0.0930 | [+0.0852, +0.1013] | ＋ |
| learned | 12.5% | 32 | +0.1306 | [+0.1204, +0.1411] | ＋ |
| learned | 25.0% | 8 | +0.0313 | [+0.0278, +0.0354] | ＋ |
| learned | 25.0% | 16 | +0.0514 | [+0.0467, +0.0563] | ＋ |
| learned | 25.0% | 32 | +0.0767 | [+0.0705, +0.0830] | ＋ |
| position | 12.5% | 8 | +0.0638 | [+0.0570, +0.0717] | ＋ |
| position | 12.5% | 16 | +0.0825 | [+0.0750, +0.0907] | ＋ |
| position | 12.5% | 32 | +0.1118 | [+0.1014, +0.1227] | ＋ |
| position | 25.0% | 8 | +0.0349 | [+0.0306, +0.0399] | ＋ |
| position | 25.0% | 16 | +0.0489 | [+0.0446, +0.0538] | ＋ |
| position | 25.0% | 32 | +0.0680 | [+0.0621, +0.0741] | ＋ |
| random | 12.5% | 8 | -0.0020 | [-0.0024, -0.0016] | － |
| random | 12.5% | 16 | -0.0037 | [-0.0044, -0.0030] | － |
| random | 12.5% | 32 | -0.0058 | [-0.0069, -0.0049] | － |
| random | 25.0% | 8 | -0.0024 | [-0.0028, -0.0020] | － |
| random | 25.0% | 16 | -0.0044 | [-0.0050, -0.0039] | － |
| random | 25.0% | 32 | -0.0074 | [-0.0081, -0.0067] | － |

- A2_oracle_mass vs A0 [learned] two-of-three-C positive: 0.125: True (n+=3), 0.25: True (n+=3)
- A2_oracle_mass vs A0 [position] two-of-three-C positive: 0.125: True (n+=3), 0.25: True (n+=3)
- A2_oracle_mass vs A0 [random] two-of-three-C positive: 0.125: False (n+=0), 0.25: False (n+=0)

### A1_equal − A0

| family | budget | C | Δf point | 95% CI | sign |
|---|---:|---:|---:|---|---|
| learned | 12.5% | 8 | -0.0026 | [-0.0047, -0.0006] | － |
| learned | 12.5% | 16 | +0.0008 | [-0.0010, +0.0029] | 0 |
| learned | 12.5% | 32 | -0.0007 | [-0.0024, +0.0012] | 0 |
| learned | 25.0% | 8 | -0.0031 | [-0.0047, -0.0015] | － |
| learned | 25.0% | 16 | -0.0012 | [-0.0028, +0.0004] | 0 |
| learned | 25.0% | 32 | -0.0029 | [-0.0045, -0.0012] | － |
| position | 12.5% | 8 | +0.0000 | [+0.0000, +0.0000] | 0 |
| position | 12.5% | 16 | +0.0000 | [+0.0000, +0.0000] | 0 |
| position | 12.5% | 32 | +0.0000 | [+0.0000, +0.0000] | 0 |
| position | 25.0% | 8 | +0.0000 | [+0.0000, +0.0000] | 0 |
| position | 25.0% | 16 | +0.0000 | [+0.0000, +0.0000] | 0 |
| position | 25.0% | 32 | +0.0000 | [+0.0000, +0.0000] | 0 |
| random | 12.5% | 8 | -0.0074 | [-0.0081, -0.0066] | － |
| random | 12.5% | 16 | -0.0085 | [-0.0090, -0.0079] | － |
| random | 12.5% | 32 | -0.0096 | [-0.0101, -0.0091] | － |
| random | 25.0% | 8 | -0.0070 | [-0.0078, -0.0063] | － |
| random | 25.0% | 16 | -0.0083 | [-0.0089, -0.0076] | － |
| random | 25.0% | 32 | -0.0095 | [-0.0101, -0.0088] | － |

- A1_equal vs A0 [learned] two-of-three-C positive: 0.125: False (n+=0), 0.25: False (n+=0)
- A1_equal vs A0 [position] two-of-three-C positive: 0.125: False (n+=0), 0.25: False (n+=0)
- A1_equal vs A0 [random] two-of-three-C positive: 0.125: False (n+=0), 0.25: False (n+=0)

### A3_oracle_optimal − A0

| family | budget | C | Δf point | 95% CI | sign |
|---|---:|---:|---:|---|---|
| learned | 12.5% | 8 | +0.0705 | [+0.0647, +0.0772] | ＋ |
| learned | 12.5% | 16 | +0.1062 | [+0.0983, +0.1146] | ＋ |
| learned | 12.5% | 32 | +0.1476 | [+0.1373, +0.1583] | ＋ |
| learned | 25.0% | 8 | +0.0417 | [+0.0383, +0.0456] | ＋ |
| learned | 25.0% | 16 | +0.0626 | [+0.0583, +0.0672] | ＋ |
| learned | 25.0% | 32 | +0.0886 | [+0.0824, +0.0949] | ＋ |
| position | 12.5% | 8 | +0.0733 | [+0.0664, +0.0812] | ＋ |
| position | 12.5% | 16 | +0.0967 | [+0.0893, +0.1046] | ＋ |
| position | 12.5% | 32 | +0.1285 | [+0.1182, +0.1394] | ＋ |
| position | 25.0% | 8 | +0.0459 | [+0.0417, +0.0508] | ＋ |
| position | 25.0% | 16 | +0.0599 | [+0.0560, +0.0643] | ＋ |
| position | 25.0% | 32 | +0.0802 | [+0.0745, +0.0860] | ＋ |
| random | 12.5% | 8 | +0.0009 | [+0.0007, +0.0011] | ＋ |
| random | 12.5% | 16 | +0.0020 | [+0.0016, +0.0025] | ＋ |
| random | 12.5% | 32 | +0.0043 | [+0.0034, +0.0053] | ＋ |
| random | 25.0% | 8 | +0.0004 | [+0.0003, +0.0005] | ＋ |
| random | 25.0% | 16 | +0.0009 | [+0.0007, +0.0011] | ＋ |
| random | 25.0% | 32 | +0.0018 | [+0.0014, +0.0022] | ＋ |

- A3_oracle_optimal vs A0 [learned] two-of-three-C positive: 0.125: True (n+=3), 0.25: True (n+=3)
- A3_oracle_optimal vs A0 [position] two-of-three-C positive: 0.125: True (n+=3), 0.25: True (n+=3)
- A3_oracle_optimal vs A0 [random] two-of-three-C positive: 0.125: True (n+=3), 0.25: True (n+=3)

## 3. Regret recovery  Recovery(A) = (U_A − U_A0)/(U_A3 − U_A0)

Mean over units with defined denominator (NA when U_A3 − U_A0 ≤ 0).

> **Caveat — random family recovery is ill-conditioned.** Occupancy-matched random partitions have near-uniform density (§4) and already sit at f_A0 ≈ 0.998–1.000, so the denominator U_A3 − U_A0 ≈ 0 and Recovery(A) is a small/small ratio: the large negative random-family values below are numerically unstable and **not interpretable**. Recovery is meaningful only for the structured (learned / position) families, where A0 leaves real regret to recover.

### Recovery of A2_oracle_mass

| family | budget | C | recovery point | 95% CI | n_NA |
|---|---:|---:|---:|---|---:|
| learned | 12.5% | 8 | +0.7598 | [+0.7129, +0.8018] | 0 |
| learned | 12.5% | 16 | +0.7825 | [+0.7441, +0.8168] | 0 |
| learned | 12.5% | 32 | +0.8315 | [+0.8118, +0.8492] | 0 |
| learned | 25.0% | 8 | +0.4965 | [+0.4103, +0.5761] | 0 |
| learned | 25.0% | 16 | +0.6865 | [+0.6430, +0.7267] | 0 |
| learned | 25.0% | 32 | +0.7987 | [+0.7772, +0.8189] | 0 |
| position | 12.5% | 8 | +0.5873 | [+0.4618, +0.6961] | 0 |
| position | 12.5% | 16 | +0.6537 | [+0.5634, +0.7335] | 0 |
| position | 12.5% | 32 | +0.7741 | [+0.7380, +0.8065] | 0 |
| position | 25.0% | 8 | +0.1644 | [-0.0715, +0.3662] | 0 |
| position | 25.0% | 16 | +0.5382 | [+0.4356, +0.6314] | 0 |
| position | 25.0% | 32 | +0.7191 | [+0.6798, +0.7579] | 0 |
| random | 12.5% | 8 | -6.3150 | [-8.5596, -4.4274] | 0 |
| random | 12.5% | 16 | -5.3186 | [-7.1456, -3.7669] | 0 |
| random | 12.5% | 32 | -4.0653 | [-5.2809, -2.9472] | 0 |
| random | 25.0% | 8 | -16.6078 | [-21.9722, -12.0626] | 0 |
| random | 25.0% | 16 | -13.2438 | [-16.8581, -9.9663] | 0 |
| random | 25.0% | 32 | -10.2208 | [-12.7518, -7.8779] | 0 |

### Recovery of A4_keydiff

| family | budget | C | recovery point | 95% CI | n_NA |
|---|---:|---:|---:|---|---:|
| learned | 12.5% | 8 | +0.0447 | [+0.0345, +0.0552] | 0 |
| learned | 12.5% | 16 | +0.0435 | [+0.0340, +0.0530] | 0 |
| learned | 12.5% | 32 | +0.0415 | [+0.0333, +0.0497] | 0 |
| learned | 25.0% | 8 | +0.0573 | [+0.0428, +0.0718] | 0 |
| learned | 25.0% | 16 | +0.0585 | [+0.0449, +0.0718] | 0 |
| learned | 25.0% | 32 | +0.0564 | [+0.0445, +0.0678] | 0 |
| position | 12.5% | 8 | +0.0452 | [+0.0296, +0.0613] | 0 |
| position | 12.5% | 16 | +0.0459 | [+0.0327, +0.0593] | 0 |
| position | 12.5% | 32 | +0.0480 | [+0.0366, +0.0593] | 0 |
| position | 25.0% | 8 | +0.0577 | [+0.0360, +0.0795] | 0 |
| position | 25.0% | 16 | +0.0554 | [+0.0382, +0.0730] | 0 |
| position | 25.0% | 32 | +0.0603 | [+0.0453, +0.0755] | 0 |
| random | 12.5% | 8 | +0.0210 | [+0.0173, +0.0245] | 0 |
| random | 12.5% | 16 | +0.0218 | [+0.0200, +0.0236] | 0 |
| random | 12.5% | 32 | +0.0212 | [+0.0191, +0.0233] | 0 |
| random | 25.0% | 8 | +0.0342 | [+0.0307, +0.0377] | 0 |
| random | 25.0% | 16 | +0.0339 | [+0.0304, +0.0375] | 0 |
| random | 25.0% | 32 | +0.0337 | [+0.0307, +0.0367] | 0 |

### Recovery of A1_equal

| family | budget | C | recovery point | 95% CI | n_NA |
|---|---:|---:|---:|---|---:|
| learned | 12.5% | 8 | -0.1431 | [-0.1963, -0.0941] | 0 |
| learned | 12.5% | 16 | -0.0421 | [-0.0635, -0.0198] | 0 |
| learned | 12.5% | 32 | -0.0291 | [-0.0450, -0.0135] | 0 |
| learned | 25.0% | 8 | -0.2459 | [-0.3265, -0.1729] | 0 |
| learned | 25.0% | 16 | -0.1030 | [-0.1342, -0.0711] | 0 |
| learned | 25.0% | 32 | -0.0743 | [-0.0995, -0.0503] | 0 |
| position | 12.5% | 8 | +0.0000 | [+0.0000, +0.0000] | 0 |
| position | 12.5% | 16 | +0.0000 | [+0.0000, +0.0000] | 0 |
| position | 12.5% | 32 | +0.0000 | [+0.0000, +0.0000] | 0 |
| position | 25.0% | 8 | +0.0000 | [+0.0000, +0.0000] | 0 |
| position | 25.0% | 16 | +0.0000 | [+0.0000, +0.0000] | 0 |
| position | 25.0% | 32 | +0.0000 | [+0.0000, +0.0000] | 0 |
| random | 12.5% | 8 | -11.8638 | [-13.9646, -9.8887] | 0 |
| random | 12.5% | 16 | -6.4564 | [-7.6576, -5.2899] | 0 |
| random | 12.5% | 32 | -3.5072 | [-4.1966, -2.8377] | 0 |
| random | 25.0% | 8 | -27.6255 | [-32.6648, -22.8998] | 0 |
| random | 25.0% | 16 | -15.0924 | [-17.8193, -12.4435] | 0 |
| random | 25.0% | 32 | -8.2614 | [-9.8226, -6.7386] | 0 |

## 4. Group importance-density dispersion (mean over units)

| family | budget | C | CV | Gini | max/median |
|---|---:|---:|---:|---:|---:|
| learned | 12.5% | 8 | +0.851 | +0.407 | +5.72 |
| learned | 12.5% | 16 | +1.132 | +0.486 | +11.18 |
| learned | 12.5% | 32 | +1.450 | +0.546 | +21.70 |
| learned | 25.0% | 8 | +0.851 | +0.407 | +5.72 |
| learned | 25.0% | 16 | +1.132 | +0.486 | +11.18 |
| learned | 25.0% | 32 | +1.450 | +0.546 | +21.70 |
| position | 12.5% | 8 | +0.843 | +0.397 | +5.89 |
| position | 12.5% | 16 | +1.046 | +0.455 | +9.66 |
| position | 12.5% | 32 | +1.312 | +0.510 | +17.59 |
| position | 25.0% | 8 | +0.843 | +0.397 | +5.89 |
| position | 25.0% | 16 | +1.046 | +0.455 | +9.66 |
| position | 25.0% | 32 | +1.312 | +0.510 | +17.59 |
| random | 12.5% | 8 | +0.171 | +0.091 | +1.37 |
| random | 12.5% | 16 | +0.253 | +0.131 | +1.78 |
| random | 12.5% | 32 | +0.369 | +0.181 | +2.63 |
| random | 25.0% | 8 | +0.170 | +0.090 | +1.37 |
| random | 25.0% | 16 | +0.253 | +0.131 | +1.78 |
| random | 25.0% | 32 | +0.368 | +0.181 | +2.63 |

## 5. Quota mismatch L1 vs oracle-optimal quotas (mean over units)

| family | budget | C | A0 | A1 | A2 | A4 |
|---|---:|---:|---:|---:|---:|---:|
| learned | 12.5% | 8 | 0.593 | 0.612 | 0.224 | 0.580 |
| learned | 12.5% | 16 | 0.690 | 0.705 | 0.278 | 0.676 |
| learned | 12.5% | 32 | 0.788 | 0.802 | 0.309 | 0.772 |
| learned | 25.0% | 8 | 0.461 | 0.488 | 0.260 | 0.448 |
| learned | 25.0% | 16 | 0.535 | 0.561 | 0.260 | 0.521 |
| learned | 25.0% | 32 | 0.612 | 0.636 | 0.265 | 0.597 |
| position | 12.5% | 8 | 0.582 | 0.582 | 0.242 | 0.569 |
| position | 12.5% | 16 | 0.661 | 0.661 | 0.289 | 0.646 |
| position | 12.5% | 32 | 0.747 | 0.747 | 0.307 | 0.730 |
| position | 25.0% | 8 | 0.459 | 0.459 | 0.269 | 0.446 |
| position | 25.0% | 16 | 0.524 | 0.524 | 0.261 | 0.510 |
| position | 25.0% | 32 | 0.593 | 0.593 | 0.269 | 0.577 |
| random | 12.5% | 8 | 0.064 | 0.199 | 0.127 | 0.063 |
| random | 12.5% | 16 | 0.095 | 0.227 | 0.178 | 0.094 |
| random | 12.5% | 32 | 0.137 | 0.263 | 0.239 | 0.135 |
| random | 25.0% | 8 | 0.042 | 0.192 | 0.128 | 0.041 |
| random | 25.0% | 16 | 0.062 | 0.216 | 0.178 | 0.061 |
| random | 25.0% | 32 | 0.090 | 0.243 | 0.237 | 0.088 |

## 6. Mechanism correlations (Spearman, example-clustered bootstrap 95% CI)

| family | association | Spearman | 95% CI | n_units |
|---|---|---:|---|---:|
| learned | gini_vs_regret | +0.462 | [+0.357, +0.575] | 3840 |
| learned | cv_vs_regret | +0.455 | [+0.358, +0.563] | 3840 |
| learned | quota_mismatch_vs_regret | +0.433 | [+0.343, +0.525] | 3840 |
| learned | gini_vs_quota_mismatch | +0.637 | [+0.570, +0.697] | 3840 |
| position | gini_vs_regret | +0.283 | [+0.164, +0.407] | 3840 |
| position | cv_vs_regret | +0.283 | [+0.164, +0.412] | 3840 |
| position | quota_mismatch_vs_regret | +0.246 | [+0.148, +0.337] | 3840 |
| position | gini_vs_quota_mismatch | +0.609 | [+0.542, +0.671] | 3840 |

## 7. Supported / unsupported conclusions

### Central result — it is the ALLOCATION, not the grouping

Under **oracle-optimal marginal allocation (A3)** the learned-cluster and position-bin groupings recover the **entire** no-grouping ceiling (f_A3 = 1.0000 exactly; A3 − A0 gap = the full occupancy-allocation regret, §2). The structured groupings therefore retain all of the oracle-selectable utility; the canonical G1 deficit is produced by **allocating slots by group occupancy rather than by where oracle utility concentrates**, not by structured grouping per se. This directly answers the amendment's question.

### Pre-registered hypotheses

- **H1 — A3 recovers the no-grouping ceiling for every grouping: SUPPORTED.** Enforced as a hard invariant (|U_A3 − U_none| ≤ 1e-6·U_none) for every unit during scoring; the run completed without violation, and f_A3 = 1.0000 across all families/C/budgets.
- **H2 — the A0 loss is explained by density dispersion + quota mismatch: SUPPORTED (directional, moderate).** All three associations are positive with CIs excluding zero, and structured groupings have far higher density dispersion than random (§4). learned: Gini↔A0-regret ρ=+0.46[+0.36,+0.57], quota-mismatch↔A0-regret ρ=+0.43[+0.34,+0.52], Gini↔quota-mismatch ρ=+0.64[+0.57,+0.70] ; position: Gini↔A0-regret ρ=+0.28[+0.16,+0.41], quota-mismatch↔A0-regret ρ=+0.25[+0.15,+0.34], Gini↔quota-mismatch ρ=+0.61[+0.54,+0.67]. (Correlations are moderate, so dispersion/quota-mismatch are a partial, not complete, account.)
- **H3 — A2 oracle-mass allocation recovers a substantial fraction of A0 regret: SUPPORTED.** Mean recovery learned≈+0.73, position≈+0.57 of the A0→A3 gap for structured groupings (paired A2 − A0 CIs strictly positive, §2). A2 is an oracle-informed diagnostic, not deployable.
- **H4 — A4 KeyDiff-profiled allocation recovers a POSITIVE fraction of A0 regret for structured groupings: SUPPORTED (small).** A4 − A0 is positive with 95% CIs excluding zero for all learned & position configs (two-of-three-C positive at both budgets, §2); mean recovery learned≈+0.05, position≈+0.05. KeyDiff (the first deployable, oracle-free candidate) captures a modest but real slice of the allocation signal — far below the oracle-mass ceiling (A2), as the hypothesis anticipated.

### Unsupported / negative

- **A1 equal allocation does not help.** A1 − A0 ≤ 0 for learned/random and ≈0 for position (position bins already have near-equal occupancy); equalizing slots is not the fix.
- **Random groupings show no allocation headroom.** With near-uniform density, A0 is already ≈ceiling; recovery is ill-conditioned there (§3 caveat).

### Eval status
- No eval or eval_v2 data was loaded, captured, or scored (`eval_scored=False`; capture split guard = validation-only). **Eval remains locked.**
