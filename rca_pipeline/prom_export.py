"""Export Prometheus range queries to the CSV layout read by `rca rank`.

Each query must return one series per service. The label named by --label
becomes the service name and the query's key becomes the metric suffix.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import requests

# cAdvisor and kube-state-metrics names; replace them if your stack differs.
DEFAULT_QUERIES = {
    "cpu": 'sum by (pod) (rate(container_cpu_usage_seconds_total{namespace="NAMESPACE",container!=""}[1m]))',
    "mem": 'sum by (pod) (container_memory_working_set_bytes{namespace="NAMESPACE",container!=""})',
    "diskio": 'sum by (pod) (rate(container_fs_writes_bytes_total{namespace="NAMESPACE"}[1m]))',
    "socket": 'sum by (pod) (container_sockets{namespace="NAMESPACE"})',
}


POD_SUFFIX = re.compile(r"-(?:[a-z0-9]{5,10}-[a-z0-9]{5}|[0-9]+)$")


def service_of(labels: dict[str, str], label: str) -> str:
    """Label value as a service name: Deployment and StatefulSet pod suffixes and underscores removed."""
    name = labels.get(label, "")
    if label == "pod":
        name = POD_SUFFIX.sub("", name)
    return name.replace("_", "-")


def to_frame(results: dict[str, list[dict]], label: str = "pod") -> pd.DataFrame:
    """One row per timestamp and one `service_metric` column per series.

    Series of pods that map to the same service are summed. Gaps are filled
    forward, then with zero, as `rca rank` expects complete columns.
    """
    columns: dict[str, pd.Series] = {}
    for metric, series in sorted(results.items()):
        for item in series:
            service = service_of(item["metric"], label)
            if not service:
                continue
            values = pd.Series(
                {int(float(stamp)): float(value) for stamp, value in item["values"]}, dtype=float
            )
            name = f"{service}_{metric}"
            columns[name] = columns[name].add(values, fill_value=0.0) if name in columns else values
    if not columns:
        raise ValueError(f"No series carries the label {label!r}; check the queries and --label.")
    frame = pd.DataFrame(columns).sort_index().ffill().fillna(0.0)
    frame.insert(0, "time", frame.index)
    return frame.reset_index(drop=True)


def fetch(
    url: str, queries: dict[str, str], start: int, end: int, step: int, timeout: int = 30
) -> dict:
    results = {}
    for metric, query in queries.items():
        response = requests.get(
            f"{url.rstrip('/')}/api/v1/query_range",
            params={"query": query, "start": start, "end": end, "step": step},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "success":
            raise ValueError(
                f"Prometheus rejected the {metric} query: {payload.get('error', payload)}"
            )
        results[metric] = payload["data"]["result"]
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", required=True, help="Prometheus base URL, for example http://localhost:9090"
    )
    parser.add_argument("--incident-start", type=int, required=True, help="Unix seconds.")
    parser.add_argument(
        "--before", type=int, default=600, help="Seconds of normal operation to export."
    )
    parser.add_argument("--after", type=int, default=600, help="Seconds of incident to export.")
    parser.add_argument(
        "--step", type=int, default=15, help="Resolution in seconds; use the scrape interval."
    )
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--label", default="pod", help="Label that identifies a service.")
    parser.add_argument(
        "--queries", type=Path, help="JSON object mapping a metric suffix to PromQL."
    )
    parser.add_argument("--output", type=Path, default=Path("incident.csv"))
    args = parser.parse_args(argv)
    queries = json.loads(args.queries.read_text()) if args.queries else DEFAULT_QUERIES
    queries = {
        metric: query.replace("NAMESPACE", args.namespace) for metric, query in queries.items()
    }
    frame = to_frame(
        fetch(
            args.url,
            queries,
            args.incident_start - args.before,
            args.incident_start + args.after,
            args.step,
        ),
        args.label,
    )
    frame.to_csv(args.output, index=False)
    print(
        f"Wrote {args.output}: {len(frame)} rows, {frame.shape[1] - 1} series. "
        f"Rank with: rca rank {args.output} --inject-time {args.incident_start}"
    )


if __name__ == "__main__":
    main()
