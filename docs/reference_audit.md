# Reference adapter audit

`rca_pipeline/bench_reference.py` calls the RCAEval implementations at commit `3c3e25f` with their defaults. This page compares the adapter with the upstream evaluation script and with the numbers the RCAEval authors published, and explains each large gap in `benchmarks/results.md`.

## Differences from the upstream script

Upstream `main.py` keeps 600 samples on each side of the injection (`--length 20`), drops `_latency-50` columns, renames `_latency-90` to `_latency`, and on Train Ticket RE2 and RE3 keeps only columns starting with `ts-`. The adapter keeps 300 samples per side for every ranker, STA included, and passes the columns unchanged.

Each fast reference was rerun three ways on every suite: adapter input, upstream preprocessing with 300 samples, upstream preprocessing with 600 samples.

- Adapter input and upstream preprocessing with 300 samples give identical AC@1, AC@3 and Avg@5 for BARO, Nsigma and epsilon-Diagnosis on all nine suites. The rename and the column filter change nothing.
- The window length changes results by a few cases. Examples for BARO: RE1 Online Boutique 0.728 to 0.736 AC@1, RE2 Sock Shop 0.133 to 0.067, RE2 Train Ticket 0.722 to 0.667.

## Published numbers

The RCAEval paper (WWW 2025) publishes per-method results for one suite, RE2 Train Ticket (Table 6). The upstream README warns that later code changes moved some results.

| Method, RE2 Train Ticket | Published AC@1 / AC@3 / Avg@5 | Upstream window, 600 samples | Adapter, 300 samples |
|---|---|---|---|
| BARO | 0.67 / 0.82 / 0.80 | 0.667 / 0.822 / 0.800 | 0.722 / 0.844 / 0.820 |
| CIRCA | 0.32 / 0.47 / 0.46 | not run | 0 of 12 sampled cases finish in 1800 s |
| RCD | 0.09 / 0.13 / 0.13 | not run | 0.083 / 0.083 / 0.083 on 12 sampled cases |
| Nsigma, epsilon-Diagnosis | not published | 0.756 / 0.833 / 0.831 (Nsigma) | 0.789 / 0.856 / 0.842 (Nsigma) |

BARO matches the published row exactly under the upstream window, and the 300-sample window used here is the more favourable one for it. RCD is within one case of the published AC@1. CIRCA is the one gap, covered below.

## BARO on RE2 Online Boutique and Sock Shop

AC@1 is 0.133 on both while AC@3 is 0.878 and 0.956. BARO ranks one database first in most cases: `redis` in 78 of 90 Online Boutique cases (column `redis_diskio`) and `session-db` in 76 of 90 Sock Shop cases (column `session-db_diskio`). The injected service is usually second or third. On RE3 the same columns give BARO an AC@1 of 0.000 on both systems.

The upstream preprocessing gives the same rankings at 300 samples and 77 and 81 such cases at 600 samples, so this is the method, not the adapter. BARO scores a column by its largest deviation in units of the pre-injection interquartile range; a disk I/O counter that is almost constant before the injection gets a very large score from a small change. RE1 has no `diskio` family, which is why RE1 does not show it. Nsigma reads the same columns and does not rank them first.

## epsilon-Diagnosis on Train Ticket

The upstream implementation returns at most three columns (`root_cause_top_k=3`) that pass a correlation test at `alpha=0.05`. On Train Ticket the three returned columns contain the injected service in 1 of 125 RE1 cases, 0 of 90 RE2 cases and 5 of 30 RE3 cases. The first column is `ts-ticket-office-service_mem` in 64 of 125 RE1 cases and 30 of 90 RE2 cases. The adapter does not truncate or reorder the output. The zeros are wrong answers from the method as vendored upstream; the report counts them in the Wrong column.

## CIRCA and RCD on Train Ticket

Round 2 gave both a 90 s budget per case, so their Train Ticket rows measured the budget. `make bench` now gives them `--tt-timeout` seconds (default 1800) on the fixed Train Ticket sample, 12 cases per suite, and the report counts wrong answers, timeouts and failures in separate columns. Measured on an Intel Xeon, one thread per case:

| Method | Suite | Finished | Seconds per finished case, min / median / max | Outcome |
|---|---|---:|---|---|
| RCD | RE1 | 12 of 12 | 14 / 19 / 49 | 1 of 12 correct at top one |
| RCD | RE2 | 12 of 12 | 40 / 142 / 248 | 1 of 12 correct |
| RCD | RE3 | 12 of 12 | 51 / 85 / 149 | 0 of 12 correct |
| CIRCA | RE1 | 10 of 12 | 335 / 540 / 687 | 4 of 12 correct; 2 fail with a singular correlation matrix in the Fisher test |
| CIRCA | RE2 | 0 of 12 | none | 12 timeouts at 1800 s |
| CIRCA | RE3 | 0 of 12 | none | 12 timeouts at 1800 s |

With enough time RCD's Train Ticket scores are wrong answers, not timeouts, and they agree with the published 0.09. CIRCA finishes RE1 Train Ticket in 6 to 12 minutes per case and ranks the injected service first in 4 of 12. It does not finish any RE2 or RE3 case in 30 minutes: these suites add the `diskio` and `socket` families, and the PC search inside CIRCA grows faster than linearly in the column count (221 columns in an RE1 case, 370 in an RE2 case). Its RE2 and RE3 Train Ticket rows therefore still report timeouts, now labelled as such. The published 0.32 was not reproduced within this budget.

The two CIRCA failures on RE1 Train Ticket, and the two each on RE2 Online Boutique and RE2 Sock Shop, are the same upstream error: `Data correlation matrix is singular`. A constant column in the window triggers it. The adapter reports them as failures and scores them as misses.

## Where a reference beats STA

After this audit, with the frozen STA variant (`prior`):

- RE3 Train Ticket: BARO and Nsigma reach 0.867 AC@1, STA 0.278. The paired difference is significant.
- RE2 Train Ticket, full cohort: STA and Nsigma tie at 0.789 AC@1. On the fixed 12-case sample Nsigma leads, 0.667 to 0.611.
- RE2 Sock Shop, RE3 Online Boutique and RE3 Sock Shop: STA is ahead by less than the paired interval. These are ties.
- RE1 (all systems) and RE2 Online Boutique: STA leads and the paired interval excludes zero.
