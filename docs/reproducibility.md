# Reproducing the benchmark numbers

## What is pinned

- Versions: `requirements/constraints-cpu.txt` pins `torch==2.2.2`, `torch_geometric==2.4.0`, `numpy==1.26.4` and `pyarrow==17.0.0`. `make install` and `make dev` apply it. torch 2.2.2 has CPU wheels for Python 3.8 to 3.12; torch 2.0.1, the earlier pin, has none for Python 3.12.
- Numeric path: `python -m rca_pipeline.bench` and `rca bench` restart themselves once with `ATEN_CPU_CAPABILITY=default`, `MKL_CBWR=COMPATIBLE`, `MKL_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. These must be set before torch is imported. They stop torch and MKL from choosing AVX2, AVX-512 or vendor-specific kernels by CPU model.
- Threads and kernels: one intra-op and one inter-op thread for training and scoring, `torch.use_deterministic_algorithms(True)`, oneDNN off.
- Order: cases are read in sorted directory order and candidate services are sorted, so the filesystem does not decide the training order. Seeds fix the fold assignment, the batch order and the selector noise.
- Data: Figshare JSON and Hugging Face Parquet give byte-identical features. The feature fingerprint in `benchmarks/results.md` is the same for both.

Each run writes two fingerprints to its JSON and to `benchmarks/results.md`: a SHA-256 prefix of all prepared features, and a SHA-256 prefix over the parameters of every fitted model. Two runs with equal fingerprints produced the same STA rankings.

## Why RE1 Online Boutique moved by 0.067

The round 2 table reported 0.947 ± 0.019 (per seed 0.96, 0.96, 0.92). The owner's rerun gave 0.880 ± 0.065. Three things combined:

1. The rerun used Python 3.12. torch 2.0.1 has no wheel for it, so pip installed a later torch. Later releases change CPU kernels, and the fitted weights change from the first epochs. On one machine (Intel Xeon), same seeds and data, round 2 protocol:

   | torch | RE1 OB AC@1, seeds 7, 42, 123 | Mean |
   |---|---|---:|
   | 2.0.1 | 0.96, 0.96, 0.92 | 0.947 |
   | 2.2.2, 2.3.1, 2.4.1 | 1.00, 0.96, 0.92 | 0.960 |
   | 2.6.0 | 0.96, 0.92, 0.92 | 0.933 |
   | 2.7.1 | 0.88, 0.88, 0.96 | 0.907 |

2. With one torch version, the CPU still mattered: forcing MKL to its SSE4.2 path or using four threads changed the parameter hash and some rankings. An AMD CPU takes a different MKL path than an Intel one unless `MKL_CBWR` is set.
3. The round 2 split scored 25 cases per system and seed, so one changed ranking moved AC@1 by 0.04. Training samples its selector with Gumbel noise, which turns a last-bit difference into a different model.

The fix has two parts. The numeric path is pinned as above. RE1 is now scored by 5-fold grouped cross-validation, so each seed ranks all 125 cases and one changed ranking moves AC@1 by 0.008.

## Tolerance

Under the pinned environment the expected difference is zero: same fingerprints, same table. Checked so far:

| Comparison | Result |
|---|---|
| Two runs, same machine | Equal fingerprints |
| Python 3.11 and Python 3.12 | Equal fingerprints |
| MKL forced to SSE4.2 (`MKL_ENABLE_INSTRUCTIONS=SSE4_2`) and default AVX-512 | Equal fingerprints |
| Figshare JSON and Hugging Face Parquet | Equal feature fingerprints |
| GitHub-hosted runner (Intel Xeon 6975P-C, CI job `public-bench`) and the development machine (another Intel Xeon) | Equal fingerprints on the Online Boutique subset; the job fails otherwise |
| AMD CPU | Not measured. `MKL_CBWR=COMPATIBLE` is Intel's documented setting for identical results across vendors, but no AMD run has confirmed it here |

If your model fingerprint matches the one in `benchmarks/results.md`, every STA number matches to the printed digit. If it does not (other torch build, unpinned environment variables, a CPU on which the pinned path still differs), use the tolerance printed next to the README table. It is the largest difference between the pinned torch 2.2.2 run and runs of the same command under torch 2.5.1 and 2.7.1, which give different fitted models, rounded up:

| Suite | Cases per system | Largest AC@1 difference | Largest Avg@5 difference | Tolerance AC@1 / Avg@5 |
|---|---:|---:|---:|---|
| RE1 | 125 | 0.016 | 0.007 | 0.02 / 0.01 |
| RE2 | 90 | 0.033 | 0.024 | 0.04 / 0.03 |
| RE3 | 30 | 0.156 | 0.091 | 0.16 / 0.10 |

RE3 has 30 cases per system and the fitted models disagree on it far more than on RE1 or RE2; read its STA numbers with that width. `python -m rca_pipeline.bench_check RESULT.json EXPECTED.json --tolerance 0.04` compares metrics without requiring equal fingerprints.

Reference rankings do not depend on these settings. Their timeouts do: a slower machine times out more CIRCA and RCD cases under the same budget. The table reports timeouts in their own column for that reason.

## Check your run

```sh
make install INSTALL_TARGET='.[data]'
make data DATA_ARGS='--source hf --systems ob --metrics-only'
make bench BENCH_ARGS="--data-root $HOME/data/rcaeval/hf --output /tmp/bench --systems ob --seeds 7 --skip-references"
python -m rca_pipeline.bench_check /tmp/bench/prior.json benchmarks/ci_subset.json
```

This is the CI job. The benchmark step takes under one minute on a GitHub-hosted runner and uses 55 MB of data.
