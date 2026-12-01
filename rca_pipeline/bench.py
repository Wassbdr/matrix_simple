"""Compare STA and RCAEval references on public service-level ground truth."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, pstdev

import numpy as np
import torch

from rca_pipeline.bench_data import Case, cases_in, read_window
from rca_pipeline.bench_reference import METHODS, budget, cache_file, selected
from rca_pipeline.bench_sta import VARIANTS, fit, prepare, rank
from rca_pipeline.common import (
    numerics_pinned,
    reexec_with_pinned_numerics,
    set_reproducible,
    state_fingerprint,
)

SYSTEMS = {"ob": "Online Boutique", "ss": "Sock Shop", "tt": "Train Ticket"}
DISPLAY = {
    "sta": "STA",
    "baro": "BARO",
    "nsigma": "Nsigma",
    "e_diagnosis": "epsilon-Diagnosis",
    "circa": "CIRCA",
    "rcd": "RCD",
}
METRICS = ("ac1", "ac3", "avg5")
ITERATION_BASE = {
    "relative": "baseline",
    "onset": "relative",
    "tails": "relative",
    "prior": "relative",
    "ratio": "prior",
}
SUITES = ("re1", "re2", "re3")
SETTINGS = ("seeds", "rows", "epochs", "folds", "tt_limit", "timeout", "tt_timeout")
GIB_PER_WORKER = 2.0


def default_workers() -> int:
    """Reference workers that fit in available memory (CIRCA and RCD peak near 2 GiB on Train Ticket)."""
    available = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) / 2**20
    except OSError:
        pass
    if available is None:
        available = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return int(max(2, min(os.cpu_count() or 2, available // GIB_PER_WORKER)))


def group_folds(cases: list[Case], seed: int, k: int) -> list[tuple[list[Case], list[Case]]]:
    """K train/test pairs; all repetitions of a (service, fault) pair share one test fold."""
    by_service: dict[str, set[str]] = defaultdict(set)
    for case in cases:
        by_service[case.service].add(case.fault)
    rng = random.Random(seed)
    fold = {}
    for service, faults in sorted(by_service.items()):
        order = sorted(faults)
        rng.shuffle(order)
        fold.update({(service, fault): i % k for i, fault in enumerate(order)})
    return [
        (
            [case for case in cases if fold[case.group] != i],
            [case for case in cases if fold[case.group] == i],
        )
        for i in range(k)
    ]


def score(results: list[dict]) -> dict[str, float]:
    ranks = [
        result["ranks"].index(result["answer"]) + 1
        if result["status"] == "ok" and result["answer"] in result["ranks"]
        else float("inf")
        for result in results
    ]
    hit = [fmean(rank <= k for rank in ranks) for k in range(1, 6)]
    return {"ac1": hit[0], "ac3": hit[2], "avg5": fmean(hit)}


def references(args: argparse.Namespace, suites: list[str]) -> None:
    rcd_workers = max(1, args.workers // 4)
    groups = [
        (
            args.reference_python,
            [m for m in args.methods if m != "rcd"],
            max(1, args.workers - rcd_workers),
        ),
        (args.rcd_python, [m for m in args.methods if m == "rcd"], rcd_workers),
    ]
    groups = [group for group in groups if group[1]]
    jobs = []
    for executable, _, _ in groups:
        if not Path(executable).is_file():
            raise ValueError(f"Reference Python not found: {executable}. See docs/rcaeval_data.md.")
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    try:
        for executable, methods, workers in groups:
            jobs.append(
                subprocess.Popen(
                    [
                        executable,
                        "-m",
                        "rca_pipeline.bench_reference",
                        "--data-root",
                        str(args.data_root),
                        "--cache",
                        str(args.cache),
                        "--rows",
                        str(args.rows),
                        "--timeout",
                        str(args.timeout),
                        "--tt-limit",
                        str(args.tt_limit),
                        "--tt-timeout",
                        str(args.tt_timeout),
                        "--workers",
                        str(workers),
                        "--systems",
                        *args.systems,
                        "--suites",
                        *suites,
                        "--methods",
                        *methods,
                    ],
                    env=env,
                )
            )
        if any(job.wait() for job in jobs):
            raise ValueError(
                "A reference worker exited unsuccessfully; inspect its output and retry."
            )
    finally:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
                job.wait()


def top_hits(rows: list[dict], k: int = 1) -> list[bool]:
    return [row["status"] == "ok" and row["answer"] in row["ranks"][:k] for row in rows]


def rows_for_report(records: list[dict], method: str, cohort: str) -> tuple:
    matching = [r for r in records if r["method"] == method and cohort in r["cohorts"]]
    if not matching:
        return ("n/a",) * 8
    pending = sum(r["status"] == "pending" for r in matching)
    if pending:
        return ("pending",) * 4 + ("n/a", "n/a", "n/a", f"{len(matching)}; {pending} pending")
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for item in matching:
        by_seed[item["seed"]].append(item)
    values = [score(rs) for rs in by_seed.values()]
    metrics = [
        f"{fmean(v[key] for v in values):.3f} ± {pstdev(v[key] for v in values):.3f}"
        for key in METRICS
    ]
    timing = median(r["latency_ms"] for r in matching)
    timeouts = sum(r["status"] == "timeout" for r in matching)
    failed = sum(r["status"] == "failed" for r in matching)
    wrong = sum(r["status"] == "ok" and r["ranks"][:1] != [r["answer"]] for r in matching)
    return (*metrics, f"{timing:.2f}", str(wrong), str(timeouts), str(failed), str(len(matching)))


def paired_bootstrap(
    records: list[dict], draws: int = 10000
) -> tuple[str, float, float, float, float, int] | None:
    """STA against the reference with the highest AC@1 on the same cases.

    Each case contributes its top-1 hit rate averaged over seeds, so repeated
    predictions of one case are not treated as independent. Cases are resampled
    with replacement; the p-value is two-sided.
    """
    per_method: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in records:
        if "all" in row["cohorts"] and row["status"] != "pending":
            per_method[row["method"]][row["case"]].extend(top_hits([row]))
    sta = per_method.pop("sta", None)
    complete = {m: v for m, v in per_method.items() if sta and v.keys() == sta.keys()}
    if not sta or not complete:
        return None
    case_ids = sorted(sta)
    best = max(sorted(complete), key=lambda m: fmean(fmean(complete[m][c]) for c in case_ids))
    delta = np.array([fmean(sta[c]) - fmean(complete[best][c]) for c in case_ids])
    rng = np.random.default_rng(0)
    means = delta[rng.integers(0, len(delta), (draws, len(delta)))].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return best, float(delta.mean()), float(low), float(high), max(p, 1 / draws), len(delta)


def train_ticket_errors(run: dict, re1_faults: set[str], suite: str = "re2") -> list[str]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in run["cases"]:
        if (row["method"], row["suite"], row["system"]) == ("sta", suite, "tt"):
            grouped[row["fault"]].append(row)
    if not grouped:
        return []
    lines = [
        f"### {suite.upper()}, `{run['variant']}`",
        "",
        "Counts include each case once per training seed.",
        "",
        "| Fault | Attempts | Top-1 hits | Miss, root outside top-k | Miss, root inside top-k |",
        "|---|---:|---:|---:|---:|",
    ]
    for fault, rows in sorted(grouped.items()):
        misses = [row for row in rows if not row["ranks"] or row["ranks"][0] != row["answer"]]
        inside = sum(row["selector_hit"] for row in misses)
        lines.append(
            f"| {fault} | {len(rows)} | {len(rows) - len(misses)} | {len(misses) - inside} | {inside} |"
        )
    misses = sum(row["ranks"][:1] != [row["answer"]] for rows in grouped.values() for row in rows)
    unseen_faults = grouped.keys() - re1_faults
    if re1_faults and unseen_faults:
        unseen = [row for fault in unseen_faults for row in grouped[fault]]
        unseen_misses = sum(row["ranks"][:1] != [row["answer"]] for row in unseen)
        names = ", ".join(sorted(unseen_faults))
        lines += [
            "",
            f"Fault types absent from the RE1 cohort ({names}) account for {unseen_misses} of {misses} misses.",
        ]
    return [*lines, ""]


def summarize(outputs: list[dict], latest: dict) -> str:
    lines = [
        "# Public RCAEval benchmark",
        "",
        latest["command"],
        "",
        f"STA variant in the comparison tables: `{latest['variant']}`.",
        "",
        f"CPU: {latest['cpu']}; one thread per ranker. Seeds: {latest['seeds']}; "
        f"{latest['rows']} samples on each side of injection at most, metrics only. "
        "Latency is median wall time from a loaded window to a ranking, including STA feature preparation.",
        "",
        f"RE1 is scored by {latest['folds']}-fold cross-validation per seed: every (service, fault) pair is "
        "held out once with all its repetitions, so each RE1 case is ranked once per seed by a model that "
        "never saw its pair. RE2 and RE3 are transfer sets ranked by a model fitted on all RE1 cases of the "
        "same system; nothing is fitted or selected on them. "
        "AC@k is a top-k hit rate; Avg@5 averages AC@1 through AC@5. The ± value is the standard deviation "
        "over seeds. Wrong counts rankings whose first service is not the injected one; timeouts and "
        "failures are counted separately and score as misses.",
        "",
        f"Numeric path pinned (see docs/reproducibility.md): {'yes' if latest.get('pinned') else 'no'}. "
        f"Feature fingerprint `{latest.get('features', 'n/a')}`; "
        f"model fingerprint `{latest.get('fingerprint', 'n/a')}`.",
        "",
        "MicroRCA: unavailable on the common metrics input. The upstream implementation requires "
        "call-edge latency and host topology; its example also lacks the expected source latency CSV.",
        "",
    ]
    if latest["tt_limit"]:
        lines.extend(
            [
                f"CIRCA and RCD use {latest['tt_limit']} Train Ticket cases per suite sampled with seed 42 "
                f"and a {latest['tt_timeout']} s budget per case there ({latest['timeout']} s elsewhere). "
                "Compare them only with the other methods in the fixed TT sample rows.",
                "",
            ]
        )
    comparisons = []
    for suite in SUITES:
        for system, title in SYSTEMS.items():
            records = [r for r in latest["cases"] if r["system"] == system and r["suite"] == suite]
            if not records:
                continue
            lines += [
                f"## {suite.upper()} / {title}",
                "",
                "| Method | Cohort | AC@1 | AC@3 | Avg@5 | Median ms | Wrong | Timeout | Failed | Attempts |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for method, cohort in [(m, "all") for m in DISPLAY] + [
                (m, "fixed TT sample") for m in DISPLAY
            ]:
                cells = rows_for_report(records, method, cohort)
                if cells[0] == "n/a":
                    continue
                lines.append(f"| {DISPLAY[method]} | {cohort} | " + " | ".join(cells) + " |")
            lines.append("")
            test = paired_bootstrap(records)
            if test:
                best, delta, low, high, p, n = test
                sta = fmean(top_hits([r for r in records if r["method"] == "sta"]))
                comparisons.append(
                    f"| {suite.upper()} / {title} | {n} | {sta:.3f} | {DISPLAY[best]} | {sta - delta:.3f} | "
                    f"{delta:+.3f} | [{low:+.3f}, {high:+.3f}] | {p:.4f} |"
                )
    if comparisons:
        lines += [
            "## Paired comparison with the best reference",
            "",
            "Best reference: highest AC@1 on the full suite. Paired bootstrap over cases, 10000 draws, "
            "RNG seed 0; each case carries its STA top-1 hit rate averaged over seeds. "
            "The interval is the 95% percentile interval of the AC@1 difference; p is two-sided.",
            "",
            "| Suite / system | Cases | STA AC@1 | Best reference | Its AC@1 | Difference | 95% interval | p |",
            "|---|---:|---:|---|---:|---:|---|---:|",
            *comparisons,
            "",
        ]
    baseline = next((run for run in outputs if run["variant"] == "baseline"), None)
    if baseline is not None:
        blog = {
            (r["case"], r["seed"]): r
            for r in baseline["cases"]
            if (r["method"], r["suite"], r["system"]) == ("baro", "re1", "ob")
        }
        missed: dict[str, list[bool]] = defaultdict(list)
        for row in baseline["cases"]:
            if (row["method"], row["suite"], row["system"]) != ("sta", "re1", "ob"):
                continue
            baro = blog[row["case"], row["seed"]]
            answer = [row["answer"]]
            if (
                baro["status"] == "ok"
                and baro["ranks"][:1] == answer
                and row["ranks"][:1] != answer
            ):
                missed[row["fault"]].append(row["selector_hit"])
        if missed:
            lines += [
                "## Online Boutique RE1 baseline errors",
                "",
                "| Fault | BARO hit at 1, STA missed | Root in STA top-k |",
                "|---|---:|---:|",
            ]
            for fault, hits in sorted(missed.items()):
                lines.append(f"| {fault} | {len(hits)} | {sum(hits)} |")
            lines.append("")
    re1_faults = set(latest.get("re1_tt_faults", []))
    incumbent = next((run for run in outputs if run["variant"] == "relative"), latest)
    breakdown = train_ticket_errors(incumbent, re1_faults)
    if incumbent is not latest:
        breakdown += train_ticket_errors(latest, re1_faults)
    breakdown += train_ticket_errors(latest, re1_faults, "re3")
    if breakdown:
        lines += ["## Train Ticket transfer errors", "", *breakdown]
        metrics = latest.get("tt_metric_families", {})
        if "re2" in metrics:
            new_metrics = ", ".join(sorted(set(metrics["re2"]) - set(metrics.get("re1", []))))
            if new_metrics:
                lines += [
                    f"Train Ticket metric families present only in RE2: {new_metrics}. "
                    "The fault breakdown does not attribute a miss to a metric family. "
                    "The prior scores all available families together, so its gains do not isolate either family.",
                    "",
                ]
    by_variant = {out["variant"]: out for out in outputs}
    for i, out in enumerate(outputs):
        previous = by_variant.get(ITERATION_BASE.get(out["variant"], ""))
        lines += [
            f"## Iteration {i}: {VARIANTS[out['variant']]}",
            "",
            f"Delta against `{previous['variant']}`."
            if previous
            else "No earlier design measured.",
            "",
            "| Suite / system | AC@1 | Delta | Avg@5 | Delta |",
            "|---|---:|---:|---:|---:|",
        ]
        for suite in SUITES:
            for system, title in SYSTEMS.items():

                def sta_metrics(run: dict) -> tuple[float, float] | None:
                    by_seed: dict[int, list[dict]] = defaultdict(list)
                    for item in run["cases"]:
                        if (item["method"], item["suite"], item["system"]) == (
                            "sta",
                            suite,
                            system,
                        ):
                            by_seed[item["seed"]].append(item)
                    values = [score(rs) for rs in by_seed.values()]
                    if not values:
                        return None
                    return fmean(v["ac1"] for v in values), fmean(v["avg5"] for v in values)

                current = sta_metrics(out)
                if current is None:
                    continue
                before = sta_metrics(previous) if previous else None
                a, b = current
                da, db = (
                    (f"{a - before[0]:+.3f}", f"{b - before[1]:+.3f}") if before else ("n/a", "n/a")
                )
                lines.append(f"| {suite.upper()} / {title} | {a:.3f} | {da} | {b:.3f} | {db} |")
        lines.append("")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> None:
    suites = ["re1"] if args.split == "dev" else list(SUITES)
    cases = [
        case
        for case in cases_in(args.data_root)
        if case.suite in suites and case.system in args.systems
    ]
    if not args.skip_references:
        references(args, suites)
    set_reproducible()
    records: list[dict] = []
    fingerprints: list[str] = []
    features = hashlib.sha256()
    tt_metric_families: dict[str, set[str]] = defaultdict(set)
    sampled_ids = {
        case.id
        for case in selected(cases, "circa", args.tt_limit, 42)
        if args.tt_limit and case.system == "tt"
    }

    def record(case: Case, seed: int, fitted) -> None:
        extra = ["fixed TT sample"] if case.id in sampled_ids else []
        meta = {
            "case": case.id,
            "suite": case.suite,
            "system": case.system,
            "answer": case.service,
            "fault": case.fault,
            "seed": seed,
        }
        records.append(
            {**meta, "method": "sta", "cohorts": ["all", *extra], **rank(fitted, prepared[case.id])}
        )
        for method in args.methods:
            restrict = case.system == "tt" and args.tt_limit and method in ("circa", "rcd")
            if restrict and not extra:
                continue
            limit = budget(case, method, args.timeout, args.tt_timeout)
            path = cache_file(args.cache, case, method, args.rows, limit, 42)
            value = (
                json.loads(path.read_text())
                if path.is_file()
                else {
                    "status": "pending",
                    "ranks": [],
                    "latency_ms": 0.0,
                }
            )
            records.append(
                {
                    **meta,
                    "method": method,
                    "cohorts": extra if restrict else ["all", *extra],
                    **value,
                }
            )

    for system in args.systems:
        development = [case for case in cases if (case.system, case.suite) == (system, "re1")]
        holdout = [case for case in cases if case.system == system and case.suite != "re1"]
        if not development:
            continue
        prepared = {}
        for case in development + holdout:
            frame, cutoff = read_window(case, args.rows)
            if system == "tt":
                tt_metric_families[case.suite].update(
                    col.split("_", 1)[1] for col in frame.columns if "_" in col
                )
            sample = prepared[case.id] = prepare(case, frame, cutoff, args.variant)
            features.update(sample.x.numpy().tobytes())
            if sample.prior is not None:
                features.update(sample.prior.numpy().tobytes())
        for seed in args.seeds:
            for train, test in group_folds(development, seed, args.folds):
                fitted = fit([prepared[c.id] for c in train], seed, args.epochs, args.variant)
                fingerprints.append(state_fingerprint(fitted.model))
                for case in test:
                    record(case, seed, fitted)
            if holdout:
                fitted = fit([prepared[c.id] for c in development], seed, args.epochs, args.variant)
                fingerprints.append(state_fingerprint(fitted.model))
                for case in holdout:
                    record(case, seed, fitted)
            print(
                f"{system} seed={seed}: RE1={len(development)} in {args.folds} folds, "
                f"transfer={len(holdout)}",
                flush=True,
            )
    if not records:
        raise ValueError(
            "No scored cases. Supply the complete RE1 release for training and development."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    cpu = platform.processor()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    path = args.output / f"{args.variant}.json"
    seeded = ",".join(map(str, args.seeds))
    scope = "" if list(args.systems) == list(SYSTEMS) else f" --systems {' '.join(args.systems)}"
    scope += "" if list(args.methods) == list(METHODS) else f" --methods {' '.join(args.methods)}"
    output = {
        "cpu": cpu,
        "seeds": args.seeds,
        "rows": args.rows,
        "epochs": args.epochs,
        "folds": args.folds,
        "tt_limit": args.tt_limit,
        "timeout": args.timeout,
        "tt_timeout": args.tt_timeout,
        "variant": args.variant,
        "pinned": numerics_pinned(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "features": features.hexdigest()[:16],
        "fingerprint": hashlib.sha256("".join(fingerprints).encode()).hexdigest()[:16],
        "fingerprints": fingerprints,
        "re1_tt_faults": sorted({c.fault for c in cases if (c.suite, c.system) == ("re1", "tt")}),
        "tt_metric_families": {
            suite: sorted(families) for suite, families in tt_metric_families.items()
        },
        "command": f"`make bench BENCH_ARGS='--variant {args.variant} --split {args.split} "
        f"--seeds {seeded} --epochs {args.epochs} --folds {args.folds} --rows {args.rows} "
        f"--tt-limit {args.tt_limit} --timeout {args.timeout} --tt-timeout {args.tt_timeout}{scope}'`",
        "cases": records,
    }
    path.write_text(json.dumps(output, indent=2) + "\n")
    outputs = [
        json.loads(p.read_text())
        for variant in VARIANTS
        if (p := args.output / f"{variant}.json").is_file()
    ]
    matching = [
        prior for prior in outputs if all(prior.get(key) == output[key] for key in SETTINGS)
    ]
    (args.output / "results.md").write_text(summarize(matching, output))
    print(
        f"Wrote {path} and {args.output / 'results.md'}; model fingerprint {output['fingerprint']}"
    )


def main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    root = Path.home() / "data" / "rcaeval"
    default_data = root / "figshare" / "data"
    if not default_data.exists() and (root / "hf").exists():
        default_data = root / "hf"
    parser = argparse.ArgumentParser(description=__doc__, prog=prog)
    parser.add_argument("--data-root", type=Path, default=default_data)
    parser.add_argument("--cache", type=Path, default=root / "reference-cache")
    parser.add_argument("--output", type=Path, default=Path("benchmarks"))
    parser.add_argument("--reference-python", default=str(Path.home() / ".venv-rcaeval/bin/python"))
    parser.add_argument("--rcd-python", default=str(Path.home() / ".venv-rcaeval-rcd/bin/python"))
    parser.add_argument(
        "--seeds", type=lambda value: [int(seed) for seed in value.split(",")], default=[7, 42, 123]
    )
    parser.add_argument("--rows", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--folds", type=int, default=5, help="RE1 cross-validation folds.")
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="Reference processes; default allows 2 GiB of available memory each.",
    )
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument(
        "--tt-timeout",
        type=int,
        default=1800,
        help="Per-case budget for CIRCA and RCD on the Train Ticket sample.",
    )
    parser.add_argument("--tt-limit", type=int, default=12)
    parser.add_argument("--split", choices=("dev", "all"), default="all")
    parser.add_argument("--variant", choices=VARIANTS, default="prior")
    parser.add_argument("--systems", nargs="+", choices=tuple(SYSTEMS), default=list(SYSTEMS))
    parser.add_argument("--methods", nargs="*", choices=METHODS, default=list(METHODS))
    parser.add_argument("--skip-references", action="store_true", help="Use cached results only.")
    args = parser.parse_args(argv)
    if (
        min(args.rows, args.epochs, args.workers, args.timeout, args.tt_timeout) <= 0
        or args.tt_limit < 0
    ):
        parser.error(
            "Rows, epochs, workers and timeouts must be positive; TT limit cannot be negative."
        )
    if args.folds < 2:
        parser.error("Use at least two folds.")
    try:
        run(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    reexec_with_pinned_numerics("rca_pipeline.bench", sys.argv[1:])
    main()
