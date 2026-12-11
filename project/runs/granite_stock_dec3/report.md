# Routing analysis

32 MoE layers, 40 experts, top-8, 1.64 MiB per expert; 1049 verify rounds.

## Go/no-go: **NO-GO**

Even perfect per-round routing beats pre-pass by only +0.0% (threshold 5%). Expert usage does not vary enough between rounds; take the fallback (cost model + pre-pass rule + kernels as a sync study).

## Acceptance

Mean accepted drafts per round: 2.92 of 7.

| draft position | P(accepted at least this many) |
|---|---|
| 1 | 0.78 |
| 2 | 0.61 |
| 3 | 0.46 |
| 4 | 0.37 |
| 5 | 0.29 |
| 6 | 0.24 |
| 7 | 0.19 |

Draft-probability calibration (predicted vs observed P(first i drafts accepted)):

| bin | n | predicted | observed |
|---|---|---|---|
| 0.0-0.2 | 2779 | 0.08 | 0.11 |
| 0.2-0.4 | 1347 | 0.29 | 0.30 |
| 0.4-0.6 | 1100 | 0.50 | 0.55 |
| 0.6-0.8 | 690 | 0.71 | 0.70 |
| 0.8-1.0 | 1344 | 0.94 | 0.95 |

## Expert-union statistics

| rows | rounds | experts/layer | no-overlap | overlap ratio | total experts (mean ± sd) | CV across rounds | new experts this row | MiB read (unique) | MiB if repeats re-read | waste if re-read |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1049 | 8.0 | 8 | 1.00 | 256 ± 0 | 0.000 | 256.0 | 420 | 420 | 0% |
| 2 | 1049 | 12.3 | 16 | 0.77 | 394 ± 42 | 0.106 | 138.2 | 647 | 840 | 23% |
| 3 | 1044 | 15.5 | 24 | 0.65 | 496 ± 51 | 0.103 | 102.0 | 814 | 1260 | 35% |
| 4 | 1039 | 18.0 | 32 | 0.56 | 576 ± 51 | 0.088 | 79.7 | 945 | 1680 | 44% |
| 5 | 1037 | 20.1 | 40 | 0.50 | 642 ± 52 | 0.081 | 65.7 | 1053 | 2100 | 50% |
| 6 | 1034 | 21.7 | 48 | 0.45 | 694 ± 52 | 0.074 | 51.9 | 1138 | 2520 | 55% |
| 7 | 1031 | 23.0 | 56 | 0.41 | 737 ± 51 | 0.069 | 43.4 | 1209 | 2940 | 59% |
| 8 | 1026 | 24.2 | 64 | 0.38 | 774 ± 50 | 0.065 | 37.0 | 1269 | 3360 | 62% |

## Measured cost table

| rows | verify ms | vs 1 row | MoE ms | experts read | MiB unique | MoE GB/s |
|---|---|---|---|---|---|---|
| 1 | 4.14 | 1.00x | 1.41 | 256 | 420 | 313 |
| 2 | 5.13 | 1.24x | 2.16 | 405 | 665 | 323 |
| 3 | 5.97 | 1.44x | 2.81 | 519 | 852 | 317 |
| 4 | 6.75 | 1.63x | 3.39 | 605 | 993 | 307 |
| 5 | 7.45 | 1.80x | 3.96 | 661 | 1084 | 287 |
| 6 | 8.16 | 1.97x | 4.54 | 711 | 1167 | 270 |
| 7 | 8.92 | 2.15x | 5.08 | 766 | 1258 | 259 |
| 8 | 9.21 | 2.23x | 5.41 | 806 | 1323 | 256 |

Fit: verify_ms = 3.006 + 0.0026 x experts_read + 0.539 x rows (R^2 = 0.997).

Repeated expert ids (one layer; same number of row-expert pairs):

| rows | same experts ms | distinct experts ms | distinct unique | sorted path |
|---|---|---|---|---|
| 1 | 0.232 | 0.233 | 8 |  |
| 2 | 0.239 | 0.238 | 16 |  |
| 3 | 0.238 | 0.266 | 24 |  |
| 4 | 0.255 | 0.315 | 32 |  |
| 5 | 0.276 | 0.349 | 40 |  |
| 6 | 0.287 | 0.374 | 40 |  |
| 7 | 0.305 | 0.392 | 40 |  |
| 8 | 0.315 | 0.397 | 40 | yes |

If 'same' grows like 'distinct', repeated ids are re-read from memory; if 'same' stays flat, they are not.

## Cut policies on the logged rounds

Acceptance estimate: draft probabilities calibrated to observed acceptance (2-fold by prompt); held-out Brier score 0.109 vs 0.106 for raw draft probabilities.

| policy | tokens/ms | vs pre-pass | mean rows verified |
|---|---|---|---|
| fixed-all | 0.1594 | -1.8% | 7.92 |
| fixed-best | 0.1594 | -1.8% | 7.92 |
| pre-pass | 0.1622 | +0.0% | 6.94 |
| in-pass-oracle | 0.1622 | +0.0% | 6.92 |
| in-pass@1 | 0.1620 | -0.1% | 7.00 |
| in-pass@2 | 0.1617 | -0.3% | 7.05 |
| in-pass@4 | 0.1615 | -0.5% | 7.10 |
| in-pass@8 | 0.1608 | -0.8% | 7.21 |
| in-pass@16 | 0.1601 | -1.3% | 7.48 |

Does early routing predict later traffic? Correlation, across rounds, between the last row's new experts in the first l layers and in the remaining layers:

| l | correlation |
|---|---|
| 1 | 0.39 |
| 2 | 0.47 |
| 4 | 0.51 |
| 8 | 0.66 |
| 16 | 0.70 |

![](fig_experts_vs_rows.png)

![](fig_latency_vs_rows.png)

![](fig_policies.png)
