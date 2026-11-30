# STA root-cause ranking

STA ranks likely root-cause services from a metrics export for on-call engineers investigating a microservice incident.

![STA and BARO rank a public RCAEval incident](showcase/demo.gif)

## Install and run

From a cloned checkout:

```sh
python3 -m venv .venv
make install PYTHON=.venv/bin/python
.venv/bin/rca rank examples/incident.csv --inject-time 1700000002
```

## Key results

Public RCAEval, metrics only, seeds 7, 42, 123, one thread per ranker. RE2 (other fault types and metric families) and RE3 (code faults) are held out: a model fitted on RE1 ranks them, and nothing was fitted or selected on them. Rebuild with `make bench` after [setting up RCAEval and the references](docs/rcaeval_data.md); the full command is the first line of [the full table](benchmarks/results.md).

Held out:

| Suite / system | STA AC@1 | STA Avg@5 | Best reference AC@1 | Best reference Avg@5 | AC@1 difference, 95% interval, p |
|---|---:|---:|---:|---:|---|
| RE2 Online Boutique | 0.896 ± 0.014 | 0.964 ± 0.003 | 0.800 Nsigma | 0.911 Nsigma | +0.096 [+0.026, +0.170] p=0.007 |
| RE2 Sock Shop | 0.874 ± 0.029 | 0.962 ± 0.008 | 0.844 Nsigma | 0.951 Nsigma | +0.030 [-0.033, +0.093] p=0.39 |
| RE2 Train Ticket | 0.789 ± 0.033 | 0.873 ± 0.020 | 0.789 Nsigma | 0.842 Nsigma | 0.000 [-0.081, +0.085] p=0.96 |
| RE3 Online Boutique | 0.944 ± 0.042 | 0.976 ± 0.019 | 0.900 Nsigma | 0.953 CIRCA | +0.044 [-0.033, +0.133] p=0.37 |
| RE3 Sock Shop | 0.789 ± 0.079 | 0.944 ± 0.019 | 0.767 Nsigma | 0.953 Nsigma | +0.022 [-0.122, +0.167] p=0.84 |
| RE3 Train Ticket | 0.278 ± 0.275 | 0.604 ± 0.163 | 0.867 BARO and Nsigma | 0.973 Nsigma | -0.589 [-0.722, -0.433] p=0.0001 |

RE1, 5-fold cross-validation grouped by (service, fault), used for every design choice:

| Suite / system | STA AC@1 | STA Avg@5 | Best reference AC@1 | Best reference Avg@5 | AC@1 difference, 95% interval, p |
|---|---:|---:|---:|---:|---|
| RE1 Online Boutique | 0.867 ± 0.036 | 0.925 ± 0.018 | 0.728 BARO | 0.894 BARO | +0.139 [+0.080, +0.205] p=0.0001 |
| RE1 Sock Shop | 0.939 ± 0.015 | 0.983 ± 0.005 | 0.856 Nsigma | 0.958 Nsigma | +0.083 [+0.024, +0.144] p=0.006 |
| RE1 Train Ticket | 0.819 ± 0.025 | 0.925 ± 0.017 | 0.592 BARO | 0.814 BARO | +0.227 [+0.157, +0.299] p=0.0001 |

How to read it:

- STA loses on RE3 Train Ticket by a wide margin: BARO and Nsigma rank 26 of 30 code faults first, STA 8 of 30 on average. Nsigma also has the higher Avg@5 on RE3 Sock Shop. STA is ahead with p < 0.05 on RE1 and on RE2 Online Boutique only; RE2 Sock Shop, RE2 Train Ticket, RE3 Online Boutique and RE3 Sock Shop are ties at this sample size.
- ± is the standard deviation over seeds. The last column is a paired bootstrap over cases (10,000 draws) against the reference with the highest AC@1.
- Tolerance: with the pinned environment a rerun gives the same model fingerprint as `benchmarks/results.md` and the same STA digits. This was checked on two Intel Xeon machines (development and GitHub-hosted runner) under Python 3.11 and 3.12; no AMD CPU has been measured. On a setup that gives another fingerprint, expect STA AC@1 / Avg@5 within 0.02 / 0.01 on RE1, 0.04 / 0.03 on RE2 and 0.16 / 0.10 on RE3; these are the largest differences measured across torch 2.2.2, 2.5.1 and 2.7.1. Reference rows are deterministic except for timeouts. Details and the cause of the earlier RE1 Online Boutique mismatch are in [reproducibility](docs/reproducibility.md).
- RE1 Online Boutique AC@1 per seed: 0.912, 0.864, 0.824. Round 2 reported 0.947 from one 25-case split per seed; that number depended on the torch build and is withdrawn.
- These are full-cohort results for per-system models, not the packaged pooled checkpoint. The full table has all rankers, AC@3, timings, and wrong answers, timeouts and failures in separate columns. CIRCA and RCD are compared on a fixed Train Ticket sample with a 1800 s budget; CIRCA finishes no RE2 or RE3 Train Ticket case in that time. The [reference audit](docs/reference_audit.md) compares the adapters with the RCAEval paper and explains the BARO, epsilon-Diagnosis, CIRCA and RCD rows.

## How it works

```mermaid
flowchart LR
    A["Service metrics + incident time"] --> B["Measure change from pre-incident baseline"]
    B --> C["Select k suspect services"]
    C --> D["Score the selected subgraph"]
    D --> E["Rank services"]
    B -->|all-metric change prior| E
```

## Use and reproduce

- [Tutorial](docs/tutorial.md): rank your own CSV, call the Python API, or send a request to FastAPI via Docker.
- [Model card](docs/model_card.md) and [architecture](docs/architecture.md): know what the packaged RE1 model sees and how it differs from the evaluated models.
- [Public data and references](docs/rcaeval_data.md): download, fit and score the same public cases. `make bundle` rebuilds the packaged checkpoint.
- [Frozen paper results](docs/paper_results.md): historical results and the meaning of `benchmark.py`'s regression references. They are not current top-one measurements.
- `make demo` ranks the public showcase case and compares it with BARO. `make showcase` rebuilds the recording and figures. See [showcase setup](showcase/README.md).
- `make scaling` regenerates the synthetic size and timing benchmark. On the Intel Xeon CPU, one thread, batch one and a candidate cap of 16, STA's fitted slope was 3.78 ms per 1,000 services versus 4.33 ms for the full-graph GCN.

## Roadmap and known limitations

- RE2 Train Ticket loss and delay are not fixed: top one is 22 of 45 on loss and 27 of 45 on delay (round 2: 20 and 30). The `ratio` variant raised RE1 Train Ticket AC@1 by 0.059 but lost 0.163 on RE2 Train Ticket and 0.174 on RE2 Online Boutique, so it is not the default.
- RE3 Train Ticket code faults: STA AC@1 is 0.278 with a 0.275 spread over seeds, against 0.867 for BARO and Nsigma. Use a reference ranker for that case type.
- RE1 has metrics only, so logs and traces could not be selected on development data and were not added.
- MicroRCA is unavailable for this comparison because the common metrics input lacks call-edge latency and host topology.
- STA latency grows with the number of services and is slower than the full-graph GCN at small sizes. See `make scaling`.
- The ranker requires a known incident start and currently uses metrics only. It cannot rank a service missing from the export. Scores are not probabilities.
