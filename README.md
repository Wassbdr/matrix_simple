# STA Root-Cause Analysis & Kubernetes MLOps Pipeline

Root-cause analysis for microservice incidents, shipped with its full MLOps lifecycle: Select-Then-Analyze (STA) GNN inference, FastAPI + Prometheus serving, MLflow `@champion`/`@challenger` promotion gate, drift detection, Helm deployment and SHA-256 results provenance.

![STA and BARO rank a public RCAEval incident](showcase/demo.gif)

## Quickstart

Rank an incident directly from the packaged checkpoint (`rca_pipeline/re1.pt`), or launch the local serving + Prometheus stack:

```sh
python3 -m venv .venv
make install PYTHON=.venv/bin/python INSTALL_TARGET=".[serve]"
.venv/bin/rca rank examples/incident.csv --inject-time 1700000002

# Local MLOps stack: FastAPI (:8080) + Prometheus (:9090) + optional MLflow (:5000)
docker compose up -d
curl -s http://127.0.0.1:8080/predict -H "Content-Type: application/json" -d @examples/incident_request.json
```

Pass `docker compose --profile mlflow up -d` to include the local MLflow registry for [`rca_pipeline/promote.py`](rca_pipeline/promote.py).

## Production MLOps architecture

Built and validated in shadow mode on a 9-node RKE2 Kubernetes cluster during an AIOps research internship at Devoteam (where the pipeline is used internally alongside the pre-outage early-warning companion [`ewat`](https://github.com/Wassbdr/ewat)):

```mermaid
flowchart LR
    A["Kubernetes Metrics & Chaos Mesh<br/>(k8s/chaos/)"] --> B["STA Training & Optuna HPO<br/>(rca_pipeline/)"]
    B --> C["MLflow Registry<br/>(@challenger)"]
    C --> D{"Human Promotion Gate<br/>(rca_pipeline/promote.py)"}
    D -->|"@champion"| E["FastAPI Serving<br/>/predict, /ready, /metrics"]
    E --> F["Prometheus & Grafana SLOs<br/>(deploy/grafana/)"]
    E --> G["ADWIN & Evidently Drift<br/>(rca_pipeline/drift_detector.py)"]
```

- **Inference API & observability ([`serving/serve.py`](serving/serve.py)):** FastAPI service exposing `POST /predict`, Kubernetes `/health` and `/ready` probes, structured `x-request-id` JSON logs, and Prometheus metrics (`rca_predictions_total`, `rca_predict_latency_seconds`, `rca_model_info`), paired with [`deploy/grafana/rca-model-slo.json`](deploy/grafana/rca-model-slo.json) and [`deploy/prometheus/prometheus.yml`](deploy/prometheus/prometheus.yml).
- **Registry & human promotion gate ([`rca_pipeline/promote.py`](rca_pipeline/promote.py), [`deploy/mlflow/mlflow.yaml`](deploy/mlflow/mlflow.yaml)):** compares `@challenger` against `@champion` on `mrr_mean` (`--min-delta`) and holds promotion until `--apply` is confirmed explicitly.
- **Deployment & rollout suppression ([`rca_pipeline/drift_detector.py`](rca_pipeline/drift_detector.py), [`deploy/helm/`](deploy/helm)):** Helm chart for cluster rollouts, Chaos Mesh fault-injection manifests ([`k8s/chaos/`](k8s/chaos)), and ADWIN / Evidently drift monitoring to suppress false root-cause alerts during benign Kubernetes deployments ([`docs/OPERATIONS.md`](docs/OPERATIONS.md)).
- **Cryptographic provenance (`make verify-manifest`):** CI verifies every tracked benchmark and demo artifact against [`results_transmission/canonical_results_manifest.json`](results_transmission/canonical_results_manifest.json) via stdlib SHA-256 checks.

## Measured RCAEval results & candid boundaries

Evaluated on public [RCAEval](docs/rcaeval_data.md) microservice incidents (metrics only, seeds `7, 42, 123`, single CPU thread per ranker; full tables, timings and paired 10,000-draw bootstrap intervals in [`benchmarks/results.md`](benchmarks/results.md)):

### 1. In-family 5-fold cross-validation (`RE1`, grouped by `(service, fault)`)

| System | STA `AC@1` | STA `Avg@5` | Best reference `AC@1` | Best reference `Avg@5` | Paired `AC@1` gain [95% CI] |
|---|---:|---:|---:|---:|---|
| `RE1` Online Boutique | **0.867 ± 0.036** | **0.925 ± 0.018** | 0.728 (BARO) | 0.894 (BARO) | **+0.139** [+0.080, +0.205], p=0.0001 |
| `RE1` Sock Shop | **0.939 ± 0.015** | **0.983 ± 0.005** | 0.856 (Nsigma) | 0.958 (Nsigma) | **+0.083** [+0.024, +0.144], p=0.006 |
| `RE1` Train Ticket | **0.819 ± 0.025** | **0.925 ± 0.017** | 0.592 (BARO) | 0.814 (BARO) | **+0.227** [+0.157, +0.299], p=0.0001 |

STA ranks incidents in **15 to 55 ms** on CPU (3.78 ms per 1,000 services vs 4.33 ms for a full-graph GCN in `make scaling`, compared with 5 to 18 s for causal baselines CIRCA/RCD).

### 2. Zero-shot transfer to unseen fault families (`RE2` resource/network, `RE3` code bugs)

Models fitted strictly on `RE1` are evaluated without re-tuning on `RE2` and `RE3`:

- **Where transfer holds:** STA significantly outperforms references on **`RE2` Online Boutique** (`0.896` vs `0.800` Nsigma, **+0.096**, `p=0.007`) and matches Nsigma/BARO within statistical noise on `RE2` Sock Shop (`0.874` vs `0.844`), `RE2` Train Ticket (`0.789` vs `0.789`), `RE3` Online Boutique (`0.944` vs `0.900`) and `RE3` Sock Shop (`0.789` vs `0.767`).
- **Known failure mode (`RE3` Train Ticket code faults):** on unseen Java code-level bugs in Train Ticket, zero-shot STA drops to `0.278 ± 0.275` `AC@1` while distribution-free statistical detectors (`BARO`, `Nsigma`) reach `0.867`. Keep statistical rankers alongside STA when code-level faults dominate ([`docs/model_card.md`](docs/model_card.md), [`docs/reference_audit.md`](docs/reference_audit.md)).

## Reproduce & documentation

```sh
make test PYTHON=.venv/bin/python              # unit tests (rca_pipeline + FastAPI serving)
make lint PYTHON=.venv/bin/python              # ruff + mypy
make verify-manifest PYTHON=.venv/bin/python   # SHA-256 provenance verification
make demo PYTHON=.venv/bin/python              # rank public showcase incident vs BARO
```

See the [tutorial](docs/tutorial.md), [architecture](docs/architecture.md), [operations runbook](docs/OPERATIONS.md), [reproducibility notes](docs/reproducibility.md) and [MIT License](LICENSE).
