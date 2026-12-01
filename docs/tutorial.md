# Rank an incident from your own metrics

Export timestamps and numeric readings to CSV. Use one row per timestamp, a `time` column, and one `service_metric` column per signal. Use a hyphen inside service names; the first underscore separates the service from its metric. Timestamps must use the same units as the incident start. Include a normal period before the start and readings at or after it. Do not export service identifiers that contain personal data.

```sh
rca rank examples/incident.csv --inject-time 1700000002 --top-k 2
rca rank examples/incident.csv --inject-time 1700000002 --json
```

To reuse a timestamp, put it in an adjacent `inject_time.txt`. A case directory may contain RCAEval `metrics.json`, `metrics.parquet` (install the `data` extra), `data.csv`, or `metrics.csv`.

```python
from rca_pipeline import rank

for candidate in rank("examples/incident.csv", inject_time=1700000002, top_k=2):
    print(candidate.rank, candidate.service, candidate.score)
```

Scores are relative to this incident, not probabilities. Check the leading service against deployment changes, errors, and upstream dependencies. If the root service has no metric in the export, the model cannot return it.

## From Prometheus

`rca_pipeline.prom_export` runs one range query per metric and writes that CSV. It needs a Prometheus URL and the incident start in Unix seconds:

```sh
python -m rca_pipeline.prom_export --url http://localhost:9090 --namespace shop \
    --incident-start 1700000600 --before 600 --after 600 --step 15 --output incident.csv
rca rank incident.csv --inject-time 1700000600
```

The default queries read cAdvisor series (`container_cpu_usage_seconds_total`, `container_memory_working_set_bytes`, `container_fs_writes_bytes_total`, `container_sockets`) grouped by `pod`. Deployment and StatefulSet pod suffixes are removed, so `checkout-7d9f8c6b5-abcde` becomes `checkout` and replicas of one service are summed.

Your own queries go in a JSON file passed with `--queries`. Each key is a metric suffix and each query must return one series per service under the label given by `--label`. `NAMESPACE` in a query is replaced by `--namespace`. The model was fitted on the suffixes `cpu`, `mem`, `diskio`, `socket`, `workload`, `latency` and `error`; series with other suffixes only feed the change prior.

```json
{
  "cpu": "sum by (service) (rate(container_cpu_usage_seconds_total{namespace=\"NAMESPACE\"}[1m]))",
  "latency": "histogram_quantile(0.9, sum by (service, le) (rate(http_request_duration_seconds_bucket[1m])))",
  "error": "sum by (service) (rate(http_requests_total{code=~\"5..\"}[1m]))"
}
```

```sh
python -m rca_pipeline.prom_export --url http://localhost:9090 --queries queries.json \
    --label service --incident-start 1700000600
```

Set `--step` to the scrape interval. Export at least a few minutes on each side of the start: the ranker compares each series with its own level before the incident. Check that the incident start and the Prometheus timestamps are both in seconds.

## HTTP

Start the default model with `docker compose up --build -d` or install the `serve` extra and run `uvicorn serving.serve:app` from the checkout. Send the same metrics in column-oriented JSON:

```sh
curl --fail-with-body http://localhost:8080/predict \
  -H 'Content-Type: application/json' --data-binary @examples/incident_request.json
```

Use `GET /ready` to check model readiness and `GET /info` for its version. A directory passed via `MODEL_BUNDLE` overrides the packaged model and keeps the older tensor request contract.
