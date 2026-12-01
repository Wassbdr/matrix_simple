import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rca_pipeline import bench, bench_reference
from rca_pipeline.bench import (
    group_folds,
    paired_bootstrap,
    rows_for_report,
    score,
    summarize,
    train_ticket_errors,
)
from rca_pipeline.bench_data import Case
from rca_pipeline.bench_reference import budget, selected
from rca_pipeline.bench_sta import METRICS, STEPS, prepare


def test_group_folds_hold_out_each_pair_once():
    cases = [
        Case(Path(f"{service}_{fault}_{repeat}"), "re1", "ob", service, fault)
        for service in ("one", "two")
        for fault in ("cpu", "mem", "disk", "delay", "loss")
        for repeat in range(5)
    ]
    folds = group_folds(cases, 42, 5)
    assert [len(test) for _, test in folds] == [10] * 5
    for train, test in folds:
        assert {c.group for c in train}.isdisjoint(c.group for c in test)
        assert set(train + test) == set(cases)
    assert sorted(c.id for _, test in folds for c in test) == sorted(c.id for c in cases)
    assert folds == group_folds(list(reversed(cases))[::-1], 42, 5)


def test_default_workers_follow_available_memory(monkeypatch):
    monkeypatch.setattr(bench.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(
        bench.Path, "read_text", lambda *_a, **_k: "MemTotal: 1 kB\nMemAvailable: 7340032 kB\n"
    )
    assert bench.default_workers() == 3
    monkeypatch.setattr(bench.Path, "read_text", lambda *_a, **_k: "MemAvailable: 67108864 kB\n")
    assert bench.default_workers() == 16


def test_long_budget_applies_only_to_slow_methods_on_train_ticket():
    tt, ob = (Case(Path("x"), "re2", system, "cart", "cpu") for system in ("tt", "ob"))
    assert [budget(tt, m, 90, 1800) for m in ("circa", "rcd", "baro")] == [1800, 1800, 90]
    assert budget(ob, "circa", 90, 1800) == 90


def test_paired_bootstrap_picks_best_reference_and_separates_timeouts():
    rows = []
    for i in range(40):
        meta = {
            "case": f"c{i}",
            "suite": "re2",
            "system": "ob",
            "seed": 7,
            "answer": "a",
            "cohorts": ["all"],
            "latency_ms": 1.0,
        }
        rows.append({**meta, "method": "sta", "status": "ok", "ranks": ["a"]})
        rows.append({**meta, "method": "baro", "status": "ok", "ranks": ["a" if i < 10 else "b"]})
        rows.append(
            {
                **meta,
                "method": "nsigma",
                "status": "ok" if i < 30 else "timeout",
                "ranks": ["a" if i < 20 else "b"] if i < 30 else [],
            }
        )
    best, delta, low, high, p, n = paired_bootstrap(rows)
    assert (best, n) == ("nsigma", 40)
    assert delta == pytest.approx(0.5) and 0 < low < delta < high and p < 0.01
    cells = rows_for_report(rows, "nsigma", "all")
    assert cells[4:] == ("10", "10", "0", "40")


def test_rcaeval_avg5_and_failures():
    result = score(
        [
            {"answer": "a", "ranks": ["a"], "status": "ok"},
            {"answer": "a", "ranks": ["b", "c", "a"], "status": "ok"},
            {"answer": "a", "ranks": ["a"], "status": "timeout"},
        ]
    )
    assert result == pytest.approx({"ac1": 1 / 3, "ac3": 2 / 3, "avg5": 8 / 15})


def test_slow_methods_share_train_ticket_cohort():
    cases = [Case(Path(str(i)), "re2", "tt", "cart", "cpu") for i in range(15)]
    assert selected(cases, "circa", 4, 42) == selected(cases, "rcd", 4, 42)
    assert len(selected(cases, "circa", 4, 42)) == 4
    assert selected(cases, "baro", 4, 42) == cases


def test_circa_fallback_is_a_cached_timeout(tmp_path, monkeypatch):
    def run(*args, **kwargs):
        print("circa failed (TimeoutError: case exceeded); returning the unranked column order")
        return {"ranks": ["cart_cpu"]}

    monkeypatch.setitem(sys.modules, "RCAEval", SimpleNamespace(e2e=SimpleNamespace(circa=run)))
    monkeypatch.setattr(bench_reference, "read_window", lambda *_: (None, 0))
    monkeypatch.setattr(bench_reference, "candidates", lambda _: ("cart",))
    case = Case(tmp_path, "re1", "tt", "cart", "cpu")
    job = (case, "circa", 300, 90, 42, tmp_path / "prediction.json")
    result = bench_reference.compute(job)
    assert result["status"] == "timeout"
    assert result["ranks"] == []
    monkeypatch.setattr(
        bench_reference, "read_window", lambda *_: pytest.fail("cached prediction expected")
    )
    assert bench_reference.compute(job) == result


def test_report_marks_fixed_train_ticket_sample_and_pending_references():
    metadata = {"system": "tt", "suite": "re1", "seed": 42, "answer": "cart", "latency_ms": 2}
    run = {
        "variant": "relative",
        "command": "bench",
        "cpu": "CPU",
        "seeds": [42],
        "rows": 300,
        "tt_limit": 12,
        "folds": 5,
        "timeout": 90,
        "tt_timeout": 1800,
        "cases": [
            {
                **metadata,
                "method": "sta",
                "cohorts": ["all", "fixed TT sample"],
                "status": "ok",
                "ranks": ["cart"],
                "case": "c1",
            },
            {
                **metadata,
                "method": "circa",
                "cohorts": ["fixed TT sample"],
                "status": "pending",
                "ranks": [],
            },
        ],
    }
    report = summarize([run], run)
    assert "seed 42" in report
    assert "| STA | all | 1.000" in report
    assert "| CIRCA | fixed TT sample | pending" in report


def test_sta_tail_preserves_short_downward_deviation(tmp_path):
    before = np.resize([-1, 0, 1], 36)
    after = np.zeros(STEPS * 5)
    after[1] = -8
    frame = pd.DataFrame(
        {"time": np.arange(len(before) + len(after)), "cart_cpu": np.concatenate([before, after])}
    )
    case = Case(tmp_path, "re1", "tt", "cart", "cpu")
    sample = prepare(case, frame, len(before), "tails")
    assert sample.names == ("cart",)
    assert sample.x.shape == (1, 2 * len(METRICS), STEPS)
    assert sample.x[0, len(METRICS), 0] < sample.x[0, 0, 0] < 0
    assert sample.x[0, len(METRICS), 1] == 0


def test_train_ticket_errors_distinguish_selector_and_ranking_misses():
    fields = {"method": "sta", "system": "tt", "answer": "a", "fault": "disk"}
    rows = [
        {**fields, "suite": "re2", "ranks": ranks, "selector_hit": selected, "fault": fault}
        for ranks, selected, fault in [
            (["a"], True, "disk"),
            (["b"], False, "disk"),
            (["b", "a"], True, "socket"),
        ]
    ]
    report = "\n".join(train_ticket_errors({"variant": "relative", "cases": rows}, {"disk"}))
    assert "| disk | 2 | 1 | 1 | 0 |" in report
    assert "| socket | 1 | 0 | 0 | 1 |" in report
    assert "(socket) account for 1 of 2 misses" in report


def test_change_prior_uses_unknown_metrics_without_changing_model_inputs(tmp_path):
    frame = pd.DataFrame(
        {
            "time": range(8),
            "cart_new_metric": [0, 1, 0, 1, 5, 5, 5, 5],
            "orders_cpu": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    case = Case(tmp_path, "re1", "tt", "cart", "cpu")
    original = prepare(case, frame, 4, "relative")
    sample = prepare(case, frame, 4, "prior")
    assert sample.x.equal(original.x)
    assert sample.prior is not None
    assert sample.prior[0] > sample.prior[1]
