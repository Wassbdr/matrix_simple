# Public RCAEval benchmark

`make bench BENCH_ARGS='--variant prior --split all --seeds 7,42,123 --epochs 36 --folds 5 --rows 300 --tt-limit 12 --timeout 90 --tt-timeout 1800'`

STA variant in the comparison tables: `prior`.

CPU: Intel(R) Xeon(R) Processor; one thread per ranker. Seeds: [7, 42, 123]; 300 samples on each side of injection at most, metrics only. Latency is median wall time from a loaded window to a ranking, including STA feature preparation.

RE1 is scored by 5-fold cross-validation per seed: every (service, fault) pair is held out once with all its repetitions, so each RE1 case is ranked once per seed by a model that never saw its pair. RE2 and RE3 are transfer sets ranked by a model fitted on all RE1 cases of the same system; nothing is fitted or selected on them. AC@k is a top-k hit rate; Avg@5 averages AC@1 through AC@5. The ± value is the standard deviation over seeds. Wrong counts rankings whose first service is not the injected one; timeouts and failures are counted separately and score as misses.

Numeric path pinned (see docs/reproducibility.md): yes. Feature fingerprint `ac5c4b808b42638b`; model fingerprint `b27a20e3b790900c`.

MicroRCA: unavailable on the common metrics input. The upstream implementation requires call-edge latency and host topology; its example also lacks the expected source latency CSV.

CIRCA and RCD use 12 Train Ticket cases per suite sampled with seed 42 and a 1800 s budget per case there (90 s elsewhere). Compare them only with the other methods in the fixed TT sample rows.

## RE1 / Online Boutique

| Method | Cohort | AC@1 | AC@3 | Avg@5 | Median ms | Wrong | Timeout | Failed | Attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STA | all | 0.867 ± 0.036 | 0.933 ± 0.016 | 0.925 ± 0.018 | 15.34 | 50 | 0 | 0 | 375 |
| BARO | all | 0.728 ± 0.000 | 0.920 ± 0.000 | 0.894 ± 0.000 | 48.30 | 102 | 0 | 0 | 375 |
| Nsigma | all | 0.720 ± 0.000 | 0.920 ± 0.000 | 0.883 ± 0.000 | 38.82 | 105 | 0 | 0 | 375 |
| epsilon-Diagnosis | all | 0.040 ± 0.000 | 0.152 ± 0.000 | 0.118 ± 0.000 | 1404.89 | 360 | 0 | 0 | 375 |
| CIRCA | all | 0.664 ± 0.000 | 0.912 ± 0.000 | 0.856 ± 0.000 | 4094.97 | 126 | 0 | 0 | 375 |
| RCD | all | 0.496 ± 0.000 | 0.584 ± 0.000 | 0.586 ± 0.000 | 9582.54 | 189 | 0 | 0 | 375 |

## RE1 / Sock Shop

| Method | Cohort | AC@1 | AC@3 | Avg@5 | Median ms | Wrong | Timeout | Failed | Attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STA | all | 0.939 ± 0.015 | 0.995 ± 0.004 | 0.983 ± 0.005 | 15.82 | 23 | 0 | 0 | 375 |
| BARO | all | 0.832 ± 0.000 | 0.992 ± 0.000 | 0.950 ± 0.000 | 48.49 | 63 | 0 | 0 | 375 |
| Nsigma | all | 0.856 ± 0.000 | 0.992 ± 0.000 | 0.958 ± 0.000 | 38.79 | 54 | 0 | 0 | 375 |
| epsilon-Diagnosis | all | 0.128 ± 0.000 | 0.560 ± 0.000 | 0.434 ± 0.000 | 1388.65 | 327 | 0 | 0 | 375 |
| CIRCA | all | 0.736 ± 0.000 | 0.968 ± 0.000 | 0.920 ± 0.000 | 3249.85 | 99 | 0 | 0 | 375 |
| RCD | all | 0.360 ± 0.000 | 0.496 ± 0.000 | 0.486 ± 0.000 | 4993.30 | 240 | 0 | 0 | 375 |

## RE1 / Train Ticket

| Method | Cohort | AC@1 | AC@3 | Avg@5 | Median ms | Wrong | Timeout | Failed | Attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STA | all | 0.819 ± 0.025 | 0.949 ± 0.019 | 0.925 ± 0.017 | 53.14 | 68 | 0 | 0 | 375 |
| BARO | all | 0.592 ± 0.000 | 0.872 ± 0.000 | 0.814 ± 0.000 | 178.51 | 153 | 0 | 0 | 375 |
| Nsigma | all | 0.536 ± 0.000 | 0.832 ± 0.000 | 0.784 ± 0.000 | 141.79 | 174 | 0 | 0 | 375 |
| epsilon-Diagnosis | all | 0.000 ± 0.000 | 0.008 ± 0.000 | 0.005 ± 0.000 | 5721.55 | 375 | 0 | 0 | 375 |
| STA | fixed TT sample | 0.722 ± 0.039 | 0.917 ± 0.068 | 0.872 ± 0.052 | 54.09 | 10 | 0 | 0 | 36 |
| BARO | fixed TT sample | 0.417 ± 0.000 | 0.833 ± 0.000 | 0.817 ± 0.000 | 183.99 | 21 | 0 | 0 | 36 |
| Nsigma | fixed TT sample | 0.417 ± 0.000 | 0.833 ± 0.000 | 0.767 ± 0.000 | 142.40 | 21 | 0 | 0 | 36 |
| epsilon-Diagnosis | fixed TT sample | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 5627.34 | 36 | 0 | 0 | 36 |
| CIRCA | fixed TT sample | 0.333 ± 0.000 | 0.750 ± 0.000 | 0.633 ± 0.000 | 512495.72 | 18 | 0 | 6 | 36 |
| RCD | fixed TT sample | 0.083 ± 0.000 | 0.250 ± 0.000 | 0.200 ± 0.000 | 18765.82 | 33 | 0 | 0 | 36 |

## RE2 / Online Boutique

| Method | Cohort | AC@1 | AC@3 | Avg@5 | Median ms | Wrong | Timeout | Failed | Attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STA | all | 0.896 ± 0.014 | 0.985 ± 0.005 | 0.964 ± 0.003 | 19.63 | 28 | 0 | 0 | 270 |
| BARO | all | 0.133 ± 0.000 | 0.878 ± 0.000 | 0.731 ± 0.000 | 48.32 | 234 | 0 | 0 | 270 |
| Nsigma | all | 0.800 ± 0.000 | 0.933 ± 0.000 | 0.911 ± 0.000 | 68.22 | 54 | 0 | 0 | 270 |
| epsilon-Diagnosis | all | 0.011 ± 0.000 | 0.144 ± 0.000 | 0.107 ± 0.000 | 1422.40 | 267 | 0 | 0 | 270 |
| CIRCA | all | 0.667 ± 0.000 | 0.878 ± 0.000 | 0.849 ± 0.000 | 6630.45 | 84 | 0 | 6 | 270 |
| RCD | all | 0.589 ± 0.000 | 0.622 ± 0.000 | 0.636 ± 0.000 | 21048.33 | 99 | 12 | 0 | 270 |

## RE2 / Sock Shop

| Method | Cohort | AC@1 | AC@3 | Avg@5 | Median ms | Wrong | Timeout | Failed | Attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STA | all | 0.874 ± 0.029 | 0.985 ± 0.005 | 0.962 ± 0.008 | 20.91 | 34 | 0 | 0 | 270 |
| BARO | all | 0.133 ± 0.000 | 0.956 ± 0.000 | 0.780 ± 0.000 | 54.99 | 234 | 0 | 0 | 270 |
| Nsigma | all | 0.844 ± 0.000 | 0.978 ± 0.000 | 0.951 ± 0.000 | 43.94 | 42 | 0 | 0 | 270 |
| epsilon-Diagnosis | all | 0.178 ± 0.000 | 0.456 ± 0.000 | 0.364 ± 0.000 | 1724.21 | 222 | 0 | 0 | 270 |
| CIRCA | all | 0.778 ± 0.000 | 0.933 ± 0.000 | 0.909 ± 0.000 | 9332.05 | 54 | 0 | 6 | 270 |
| RCD | all | 0.389 ± 0.000 | 0.556 ± 0.000 | 0.542 ± 0.000 | 11310.94 | 165 | 0 | 0 | 270 |

## RE2 / Train Ticket

| Method | Cohort | AC@1 | AC@3 | Avg@5 | Median ms | Wrong | Timeout | Failed | Attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STA | all | 0.789 ± 0.033 | 0.889 ± 0.016 | 0.873 ± 0.020 | 93.91 | 57 | 0 | 0 | 270 |
| BARO | all | 0.722 ± 0.000 | 0.844 ± 0.000 | 0.820 ± 0.000 | 275.30 | 75 | 0 | 0 | 270 |
| Nsigma | all | 0.789 ± 0.000 | 0.856 ± 0.000 | 0.842 ± 0.000 | 225.07 | 57 | 0 | 0 | 270 |
| epsilon-Diagnosis | all | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 10698.62 | 270 | 0 | 0 | 270 |
| STA | fixed TT sample | 0.611 ± 0.079 | 0.722 ± 0.039 | 0.700 ± 0.047 | 94.82 | 14 | 0 | 0 | 36 |
| BARO | fixed TT sample | 0.583 ± 0.000 | 0.750 ± 0.000 | 0.700 ± 0.000 | 275.61 | 15 | 0 | 0 | 36 |
| Nsigma | fixed TT sample | 0.667 ± 0.000 | 0.667 ± 0.000 | 0.683 ± 0.000 | 223.61 | 12 | 0 | 0 | 36 |
| epsilon-Diagnosis | fixed TT sample | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 11352.28 | 36 | 0 | 0 | 36 |
| CIRCA | fixed TT sample | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1800297.32 | 0 | 36 | 0 | 36 |
| RCD | fixed TT sample | 0.083 ± 0.000 | 0.083 ± 0.000 | 0.083 ± 0.000 | 142089.56 | 33 | 0 | 0 | 36 |

## RE3 / Online Boutique

| Method | Cohort | AC@1 | AC@3 | Avg@5 | Median ms | Wrong | Timeout | Failed | Attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STA | all | 0.944 ± 0.042 | 0.978 ± 0.031 | 0.976 ± 0.019 | 18.00 | 5 | 0 | 0 | 90 |
| BARO | all | 0.000 ± 0.000 | 0.967 ± 0.000 | 0.773 ± 0.000 | 90.63 | 90 | 0 | 0 | 90 |
| Nsigma | all | 0.900 ± 0.000 | 0.967 ± 0.000 | 0.940 ± 0.000 | 43.76 | 9 | 0 | 0 | 90 |
| epsilon-Diagnosis | all | 0.033 ± 0.000 | 0.167 ± 0.000 | 0.127 ± 0.000 | 1990.64 | 87 | 0 | 0 | 90 |
| CIRCA | all | 0.833 ± 0.000 | 1.000 ± 0.000 | 0.953 ± 0.000 | 8644.21 | 15 | 0 | 0 | 90 |
| RCD | all | 0.600 ± 0.000 | 0.633 ± 0.000 | 0.620 ± 0.000 | 23892.88 | 30 | 6 | 0 | 90 |

## RE3 / Sock Shop

| Method | Cohort | AC@1 | AC@3 | Avg@5 | Median ms | Wrong | Timeout | Failed | Attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STA | all | 0.789 ± 0.079 | 0.978 ± 0.016 | 0.944 ± 0.019 | 22.32 | 19 | 0 | 0 | 90 |
| BARO | all | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.733 ± 0.000 | 121.54 | 90 | 0 | 0 | 90 |
| Nsigma | all | 0.767 ± 0.000 | 1.000 ± 0.000 | 0.953 ± 0.000 | 50.99 | 21 | 0 | 0 | 90 |
| epsilon-Diagnosis | all | 0.033 ± 0.000 | 0.133 ± 0.000 | 0.113 ± 0.000 | 2501.35 | 87 | 0 | 0 | 90 |
| CIRCA | all | 0.700 ± 0.000 | 0.933 ± 0.000 | 0.900 ± 0.000 | 12021.27 | 27 | 0 | 0 | 90 |
| RCD | all | 0.133 ± 0.000 | 0.500 ± 0.000 | 0.447 ± 0.000 | 12377.12 | 78 | 0 | 0 | 90 |

## RE3 / Train Ticket

| Method | Cohort | AC@1 | AC@3 | Avg@5 | Median ms | Wrong | Timeout | Failed | Attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STA | all | 0.278 ± 0.275 | 0.589 ± 0.185 | 0.604 ± 0.163 | 81.26 | 65 | 0 | 0 | 90 |
| BARO | all | 0.867 ± 0.000 | 0.967 ± 0.000 | 0.953 ± 0.000 | 328.53 | 12 | 0 | 0 | 90 |
| Nsigma | all | 0.867 ± 0.000 | 1.000 ± 0.000 | 0.973 ± 0.000 | 298.00 | 12 | 0 | 0 | 90 |
| epsilon-Diagnosis | all | 0.033 ± 0.000 | 0.167 ± 0.000 | 0.113 ± 0.000 | 10155.92 | 87 | 0 | 0 | 90 |
| STA | fixed TT sample | 0.306 ± 0.196 | 0.611 ± 0.142 | 0.633 ± 0.122 | 81.20 | 25 | 0 | 0 | 36 |
| BARO | fixed TT sample | 0.833 ± 0.000 | 0.917 ± 0.000 | 0.917 ± 0.000 | 306.74 | 6 | 0 | 0 | 36 |
| Nsigma | fixed TT sample | 0.917 ± 0.000 | 1.000 ± 0.000 | 0.983 ± 0.000 | 273.75 | 3 | 0 | 0 | 36 |
| epsilon-Diagnosis | fixed TT sample | 0.083 ± 0.000 | 0.250 ± 0.000 | 0.183 ± 0.000 | 10118.06 | 33 | 0 | 0 | 36 |
| CIRCA | fixed TT sample | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1800308.45 | 0 | 36 | 0 | 36 |
| RCD | fixed TT sample | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 85065.18 | 36 | 0 | 0 | 36 |

## Paired comparison with the best reference

Best reference: highest AC@1 on the full suite. Paired bootstrap over cases, 10000 draws, RNG seed 0; each case carries its STA top-1 hit rate averaged over seeds. The interval is the 95% percentile interval of the AC@1 difference; p is two-sided.

| Suite / system | Cases | STA AC@1 | Best reference | Its AC@1 | Difference | 95% interval | p |
|---|---:|---:|---|---:|---:|---|---:|
| RE1 / Online Boutique | 125 | 0.867 | BARO | 0.728 | +0.139 | [+0.080, +0.205] | 0.0001 |
| RE1 / Sock Shop | 125 | 0.939 | Nsigma | 0.856 | +0.083 | [+0.024, +0.144] | 0.0058 |
| RE1 / Train Ticket | 125 | 0.819 | BARO | 0.592 | +0.227 | [+0.157, +0.299] | 0.0001 |
| RE2 / Online Boutique | 90 | 0.896 | Nsigma | 0.800 | +0.096 | [+0.026, +0.170] | 0.0066 |
| RE2 / Sock Shop | 90 | 0.874 | Nsigma | 0.844 | +0.030 | [-0.033, +0.093] | 0.3882 |
| RE2 / Train Ticket | 90 | 0.789 | Nsigma | 0.789 | -0.000 | [-0.081, +0.085] | 0.9596 |
| RE3 / Online Boutique | 30 | 0.944 | Nsigma | 0.900 | +0.044 | [-0.033, +0.133] | 0.3664 |
| RE3 / Sock Shop | 30 | 0.789 | Nsigma | 0.767 | +0.022 | [-0.122, +0.167] | 0.8380 |
| RE3 / Train Ticket | 30 | 0.278 | BARO | 0.867 | -0.589 | [-0.722, -0.433] | 0.0001 |

## Online Boutique RE1 baseline errors

| Fault | BARO hit at 1, STA missed | Root in STA top-k |
|---|---:|---:|
| delay | 29 | 29 |
| disk | 8 | 8 |
| loss | 30 | 13 |

## Train Ticket transfer errors

### RE2, `prior`

Counts include each case once per training seed.

| Fault | Attempts | Top-1 hits | Miss, root outside top-k | Miss, root inside top-k |
|---|---:|---:|---:|---:|
| cpu | 45 | 45 | 0 | 0 |
| delay | 45 | 27 | 2 | 16 |
| disk | 45 | 45 | 0 | 0 |
| loss | 45 | 22 | 8 | 15 |
| mem | 45 | 30 | 7 | 8 |
| socket | 45 | 44 | 0 | 1 |

Fault types absent from the RE1 cohort (socket) account for 1 of 57 misses.

### RE3, `prior`

Counts include each case once per training seed.

| Fault | Attempts | Top-1 hits | Miss, root outside top-k | Miss, root inside top-k |
|---|---:|---:|---:|---:|
| f1 | 21 | 7 | 0 | 14 |
| f2 | 21 | 3 | 1 | 17 |
| f3 | 30 | 9 | 2 | 19 |
| f4 | 18 | 6 | 0 | 12 |

Fault types absent from the RE1 cohort (f1, f2, f3, f4) account for 65 of 65 misses.

Train Ticket metric families present only in RE2: diskio, socket. The fault breakdown does not attribute a miss to a metric family. The prior scores all available families together, so its gains do not isolate either family.

## Iteration 0: Post-injection telemetry with train-only scaling

No earlier design measured.

| Suite / system | AC@1 | Delta | Avg@5 | Delta |
|---|---:|---:|---:|---:|
| RE1 / Online Boutique | 0.667 | n/a | 0.792 | n/a |
| RE1 / Sock Shop | 0.859 | n/a | 0.945 | n/a |
| RE1 / Train Ticket | 0.859 | n/a | 0.934 | n/a |

## Iteration 1: Pre-injection median and IQR scaling per metric and case

Delta against `baseline`.

| Suite / system | AC@1 | Delta | Avg@5 | Delta |
|---|---:|---:|---:|---:|
| RE1 / Online Boutique | 0.872 | +0.205 | 0.926 | +0.134 |
| RE1 / Sock Shop | 0.939 | +0.080 | 0.985 | +0.040 |
| RE1 / Train Ticket | 0.787 | -0.072 | 0.917 | -0.018 |

## Iteration 2: Median and IQR scaling plus onset and persistence channels

Delta against `relative`.

| Suite / system | AC@1 | Delta | Avg@5 | Delta |
|---|---:|---:|---:|---:|
| RE1 / Online Boutique | 0.848 | -0.024 | 0.915 | -0.011 |
| RE1 / Sock Shop | 0.936 | -0.003 | 0.975 | -0.009 |
| RE1 / Train Ticket | 0.813 | +0.027 | 0.921 | +0.004 |

## Iteration 3: Median and IQR scaling plus signed within-bin tail deviations

Delta against `relative`.

| Suite / system | AC@1 | Delta | Avg@5 | Delta |
|---|---:|---:|---:|---:|
| RE1 / Online Boutique | 0.859 | -0.013 | 0.925 | -0.001 |
| RE1 / Sock Shop | 0.933 | -0.005 | 0.970 | -0.015 |
| RE1 / Train Ticket | 0.803 | +0.016 | 0.921 | +0.004 |

## Iteration 4: Add an all-metric change prior to the existing STA ranking

Delta against `relative`.

| Suite / system | AC@1 | Delta | Avg@5 | Delta |
|---|---:|---:|---:|---:|
| RE1 / Online Boutique | 0.867 | -0.005 | 0.925 | -0.002 |
| RE1 / Sock Shop | 0.939 | +0.000 | 0.983 | -0.001 |
| RE1 / Train Ticket | 0.819 | +0.032 | 0.925 | +0.008 |
| RE2 / Online Boutique | 0.896 | n/a | 0.964 | n/a |
| RE2 / Sock Shop | 0.874 | n/a | 0.962 | n/a |
| RE2 / Train Ticket | 0.789 | n/a | 0.873 | n/a |
| RE3 / Online Boutique | 0.944 | n/a | 0.976 | n/a |
| RE3 / Sock Shop | 0.789 | n/a | 0.944 | n/a |
| RE3 / Train Ticket | 0.278 | n/a | 0.604 | n/a |

## Iteration 5: Prior plus log ratio of incident level to pre-injection level per metric

Delta against `prior`.

| Suite / system | AC@1 | Delta | Avg@5 | Delta |
|---|---:|---:|---:|---:|
| RE1 / Online Boutique | 0.872 | +0.005 | 0.938 | +0.013 |
| RE1 / Sock Shop | 0.949 | +0.011 | 0.977 | -0.007 |
| RE1 / Train Ticket | 0.877 | +0.059 | 0.958 | +0.034 |
| RE2 / Online Boutique | 0.722 | -0.174 | 0.908 | -0.056 |
| RE2 / Sock Shop | 0.919 | +0.044 | 0.966 | +0.004 |
| RE2 / Train Ticket | 0.626 | -0.163 | 0.786 | -0.087 |
| RE3 / Online Boutique | 0.444 | -0.500 | 0.876 | -0.100 |
| RE3 / Sock Shop | 0.744 | -0.044 | 0.936 | -0.009 |
| RE3 / Train Ticket | 0.467 | +0.189 | 0.560 | -0.044 |
