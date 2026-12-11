# Routing analysis

48 MoE layers, 128 experts, top-8, 2.53 MiB per expert; 1406 verify rounds.

## Go/no-go: **NO-GO**

Even perfect per-round routing beats pre-pass by only -0.0% (threshold 5%). Expert usage does not vary enough between rounds; take the fallback (cost model + pre-pass rule + kernels as a sync study).

## Acceptance

Mean accepted drafts per round: 1.92 of 7.

| draft position | P(accepted at least this many) |
|---|---|
| 1 | 0.63 |
| 2 | 0.42 |
| 3 | 0.29 |
| 4 | 0.21 |
| 5 | 0.16 |
| 6 | 0.12 |
| 7 | 0.09 |

Draft-probability calibration (predicted vs observed P(first i drafts accepted)):

| bin | n | predicted | observed |
|---|---|---|---|
| 0.0-0.2 | 4698 | 0.07 | 0.04 |
| 0.2-0.4 | 1798 | 0.29 | 0.22 |
| 0.4-0.6 | 1156 | 0.49 | 0.43 |
| 0.6-0.8 | 717 | 0.69 | 0.55 |
| 0.8-1.0 | 1348 | 0.94 | 0.90 |

## Expert-union statistics

| rows | rounds | experts/layer | no-overlap | overlap ratio | total experts (mean ± sd) | CV across rounds | new experts this row | MiB read (unique) | MiB if repeats re-read | waste if re-read |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1406 | 8.0 | 8 | 1.00 | 384 ± 0 | 0.000 | 384.0 | 972 | 972 | 0% |
| 2 | 1406 | 12.3 | 16 | 0.77 | 590 ± 52 | 0.088 | 205.6 | 1492 | 1944 | 23% |
| 3 | 1398 | 15.9 | 24 | 0.66 | 763 ± 79 | 0.103 | 173.5 | 1932 | 2916 | 34% |
| 4 | 1393 | 19.0 | 32 | 0.59 | 912 ± 98 | 0.108 | 149.2 | 2309 | 3888 | 41% |
| 5 | 1389 | 21.8 | 40 | 0.54 | 1045 ± 117 | 0.112 | 132.7 | 2645 | 4860 | 46% |
| 6 | 1383 | 24.3 | 48 | 0.51 | 1166 ± 132 | 0.114 | 120.6 | 2951 | 5832 | 49% |
| 7 | 1377 | 26.5 | 56 | 0.47 | 1273 ± 146 | 0.115 | 107.2 | 3221 | 6804 | 53% |
| 8 | 1371 | 28.5 | 64 | 0.45 | 1369 ± 158 | 0.116 | 96.0 | 3464 | 7776 | 55% |

## Measured cost table

| rows | verify ms | vs 1 row | MoE ms | experts read | MiB unique | MoE GB/s |
|---|---|---|---|---|---|---|
| 1 | 8.41 | 1.00x | 3.24 | 384 | 972 | 314 |
| 2 | 10.78 | 1.28x | 5.38 | 603 | 1526 | 297 |
| 3 | 13.02 | 1.55x | 7.29 | 793 | 2008 | 289 |
| 4 | 15.15 | 1.80x | 9.21 | 962 | 2436 | 277 |
| 5 | 18.04 | 2.14x | 11.23 | 1094 | 2769 | 259 |
| 6 | 20.33 | 2.42x | 13.36 | 1232 | 3117 | 245 |
| 7 | 22.56 | 2.68x | 15.43 | 1374 | 3478 | 236 |
| 8 | 23.83 | 2.83x | 16.02 | 1476 | 3737 | 245 |

Fit: verify_ms = 5.589 + 0.0022 x experts_read + 1.930 x rows (R^2 = 0.995).

Repeated expert ids (one layer; same number of row-expert pairs):

| rows | same experts ms | distinct experts ms | distinct unique | sorted path |
|---|---|---|---|---|
| 1 | 0.235 | 0.240 | 8 |  |
| 2 | 0.276 | 0.292 | 16 |  |
| 3 | 0.311 | 0.395 | 24 |  |
| 4 | 0.328 | 0.422 | 32 |  |
| 5 | 0.388 | 0.491 | 40 |  |
| 6 | 0.408 | 0.534 | 48 |  |
| 7 | 0.492 | 0.579 | 56 |  |
| 8 | 0.502 | 0.665 | 64 | yes |

If 'same' grows like 'distinct', repeated ids are re-read from memory; if 'same' stays flat, they are not.

## Cut policies on the logged rounds

Acceptance estimate: draft probabilities calibrated to observed acceptance (2-fold by prompt); held-out Brier score 0.140 vs 0.142 for raw draft probabilities.

| policy | tokens/ms | vs pre-pass | mean rows verified |
|---|---|---|---|
| fixed-all | 0.0773 | -14.4% | 7.91 |
| fixed-best | 0.0812 | -10.1% | 4.97 |
| pre-pass | 0.0903 | +0.0% | 4.35 |
| in-pass-oracle | 0.0903 | -0.0% | 4.36 |
| in-pass@1 | 0.0901 | -0.2% | 4.26 |
| in-pass@2 | 0.0894 | -1.0% | 4.32 |
| in-pass@4 | 0.0882 | -2.3% | 4.43 |
| in-pass@8 | 0.0864 | -4.3% | 4.67 |
| in-pass@12 | 0.0851 | -5.8% | 4.87 |
| in-pass@24 | 0.0810 | -10.3% | 5.50 |

Does early routing predict later traffic? Correlation, across rounds, between the last row's new experts in the first l layers and in the remaining layers:

| l | correlation |
|---|---|
| 1 | 0.42 |
| 2 | 0.50 |
| 4 | 0.63 |
| 8 | 0.73 |
| 12 | 0.77 |
| 24 | 0.80 |

![](fig_experts_vs_rows.png)

![](fig_latency_vs_rows.png)

![](fig_policies.png)
