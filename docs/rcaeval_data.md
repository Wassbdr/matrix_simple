# Public RCAEval data

`make data` downloads the authors' [RCAEval v2 Figshare release](https://doi.org/10.6084/m9.figshare.31048672.v2), published under the MIT licence. Cite Pham, Ha and Zhang, [RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems with Telemetry Data](https://arxiv.org/abs/2412.17015), WWW 2025. The original [Zenodo deposit](https://doi.org/10.5281/zenodo.14590730) lists CC BY 4.0 in its DataCite metadata; this downloader does not use that deposit.

The archive takes about 4.5 GB to download and 38 GB to extract. The downloader checks the expected SHA-256 and Figshare MD5 before extracting. It writes to `~/data/rcaeval/figshare/data` by default; use `make data RCA_DATA=/path/outside/the/clone` to choose a different location.

The authors' [MIT-licensed Parquet conversion](https://huggingface.co/datasets/phamquiluan/RCAEval) on Hugging Face is the smaller option (3.3 GB for all three suites) and gives the same benchmark features, checked by the feature fingerprint in `benchmarks/results.md`. The downloader pins the revision and verifies the case index. It needs the `data` extra, which `make dev` installs; with `make install` use `make install INSTALL_TARGET='.[data]'`. The constraints file pins `pyarrow==17.0.0`, the last release line that runs on the pinned NumPy 1.26.

```sh
make data DATA_ARGS='--source hf'
make data DATA_ARGS='--source hf --systems ob --metrics-only'   # 55 MB subset used by CI
```

`make data` without arguments tries Figshare first and falls back to this mirror. `make bench` reads `~/data/rcaeval/figshare/data` when it exists and `~/data/rcaeval/hf` otherwise; pass `--data-root` to choose.

Keep the data outside Git. Each directory name encodes the system, injected service, fault and repetition; use it to evaluate, not as a model input. The benchmark reads `metrics.json` (or `metrics.parquet`) and `inject_time.txt`. It uses service metrics only, even on cases with logs or traces.

## Reference environments

Install the reference methods separately from STA. These commands assume the upstream clone is a sibling of this checkout:

```sh
git clone https://github.com/phamquiluan/RCAEval ../RCAEval
git -C ../RCAEval checkout 3c3e25f3f50a511beb777117b63ead4acb8fdf5a
python3.12 -m venv ~/.venv-rcaeval
~/.venv-rcaeval/bin/pip install -e '../RCAEval[core]' pyarrow==17.0.0
python3.10 -m venv ~/.venv-rcaeval-rcd
~/.venv-rcaeval-rcd/bin/pip install -e ../RCAEval numpy==1.23.5 pandas==2.0.1 \
    scipy==1.10.1 scikit-learn==1.2.2 networkx==2.5 causal-learn==0.1.2.3 \
    matplotlib==3.7.2 tqdm requests pyarrow==17.0.0
for file in utils/PCUtils/SkeletonDiscovery.py graph/GraphClass.py utils/Fas.py search/ConstraintBased/FCI.py; do
    ln -fs "$(realpath ../RCAEval/lib/causallearn)/$file" \
        "$HOME/.venv-rcaeval-rcd/lib/python3.10/site-packages/causallearn/$file"
done
```

Run `make bench` in the STA environment. Outputs are `benchmarks/results.md` and `benchmarks/prior.json`; reference predictions are cached outside the checkout. The run restarts itself once with the pinned numeric settings described in [reproducibility](reproducibility.md).

The default variant, `prior`, adds an all-metric change prior to the fitted median and IQR design. It was selected on RE1 with seeds 7, 42 and 123 and frozen before RE2 and RE3 were scored. To reproduce the experiments in order:

```sh
for variant in baseline relative onset tails; do
    make bench BENCH_ARGS="--split dev --variant $variant"
done
make bench BENCH_ARGS="--variant ratio"
make bench
```

Resources: each reference process needs about 2 GiB. `make bench` starts as many as available memory allows, capped by the CPU count; `--workers N` overrides it. CIRCA and RCD run on a seed-42 sample of 12 Train Ticket cases per suite with `--tt-timeout 1800` seconds per case, which adds about three hours on six workers because CIRCA uses the whole budget on RE2 and RE3. `--tt-timeout 90` gives the short run; only the CIRCA and RCD Train Ticket rows change. `--skip-references` runs STA alone in about 10 minutes on one core.

Compare all methods on the fixed TT sample rows; the faster methods also report on the full cohort. Timeouts and failures count as misses and are listed in their own columns. The [reference audit](reference_audit.md) explains the reference rows.
