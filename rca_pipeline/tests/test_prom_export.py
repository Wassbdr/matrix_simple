import json

import pytest

from rca_pipeline import bench_check, prom_export
from rca_pipeline.ranking import rank


def series(pod, values, start=1700000000, step=15):
    return {
        "metric": {"pod": pod},
        "values": [[start + i * step, str(v)] for i, v in enumerate(values)],
    }


def test_prometheus_matrix_becomes_a_rankable_frame(tmp_path, monkeypatch):
    calm, hot = [0.2] * 8, [0.2] * 4 + [0.9] * 4
    payload = {
        "cpu": [
            series("checkout-7d9f8c6b5-abcde", hot),
            series("cart-5c6d7e8f9-fghij", calm),
            series("cart-5c6d7e8f9-klmno", calm[:6]),
        ],
        "mem": [series("checkout-7d9f8c6b5-abcde", [100.0] * 8), series("cart_db-0", [50.0] * 8)],
    }

    class Response:
        def __init__(self, result):
            self.result = result

        def raise_for_status(self):
            pass

        def json(self):
            return {"status": "success", "data": {"result": self.result}}

    seen = []

    def get(url, params, timeout):
        seen.append((url, params["start"], params["end"], params["step"]))
        return Response(payload["cpu" if "cpu_usage" in params["query"] else "mem"])

    monkeypatch.setattr(prom_export.requests, "get", get)
    queries = tmp_path / "queries.json"
    queries.write_text(
        json.dumps({"cpu": "rate(cpu_usage{namespace='NAMESPACE'}[1m])", "mem": "mem_bytes"})
    )
    out = tmp_path / "incident.csv"
    prom_export.main(
        [
            "--url",
            "http://prom:9090/",
            "--incident-start",
            "1700000060",
            "--before",
            "60",
            "--after",
            "45",
            "--queries",
            str(queries),
            "--output",
            str(out),
        ]
    )
    assert seen[0] == ("http://prom:9090/api/v1/query_range", 1700000000, 1700000105, 15)
    frame = prom_export.pd.read_csv(out)
    assert list(frame.columns) == [
        "time",
        "checkout_cpu",
        "cart_cpu",
        "checkout_mem",
        "cart-db_mem",
    ]
    assert frame["cart_cpu"].tolist() == pytest.approx([0.4] * 6 + [0.2] * 2)
    assert rank(str(out), inject_time=1700000060, top_k=1)[0].service == "checkout"


def test_export_without_the_service_label_is_rejected():
    with pytest.raises(ValueError, match="label 'pod'"):
        prom_export.to_frame({"cpu": [{"metric": {"instance": "a"}, "values": [[1, "2"]]}]})


def test_bench_check_reports_metric_and_fingerprint_drift(tmp_path, capsys):
    row = {
        "method": "sta",
        "suite": "re1",
        "system": "ob",
        "seed": 7,
        "status": "ok",
        "answer": "a",
    }
    run = {
        "features": "f",
        "fingerprint": "m",
        "command": "c",
        "cases": [
            {**row, "ranks": ["a"]},
            {**row, "ranks": ["b", "a"]},
            {**row, "method": "baro", "ranks": []},
        ],
    }
    result, expected = tmp_path / "result.json", tmp_path / "expected.json"
    result.write_text(json.dumps(run))
    bench_check.main([str(result), str(expected), "--write"])
    assert json.loads(expected.read_text())["sta"]["re1/ob"]["ac1"] == 0.5
    bench_check.main([str(result), str(expected)])
    assert "Matches" in capsys.readouterr().out
    run["fingerprint"] = "other"
    run["cases"][1]["ranks"] = ["a"]
    result.write_text(json.dumps(run))
    with pytest.raises(SystemExit, match="fingerprint: other != m"):
        bench_check.main([str(result), str(expected)])
    with pytest.raises(SystemExit, match="re1/ob ac1"):
        bench_check.main([str(result), str(expected), "--tolerance", "0.1"])
    bench_check.main([str(result), str(expected), "--tolerance", "0.5"])
