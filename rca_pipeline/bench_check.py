"""Compare a benchmark output with a committed expectation.

Usage: python -m rca_pipeline.bench_check RESULT.json EXPECTED.json [--write]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from rca_pipeline.bench import METRICS, score

EXACT = ("features", "fingerprint")


def digest(run: dict) -> dict:
    """Fingerprints plus STA metrics per suite and system, averaged over seeds."""
    groups: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in run["cases"]:
        if row["method"] == "sta":
            groups[f"{row['suite']}/{row['system']}"][row["seed"]].append(row)
    metrics = {
        name: {
            key: round(sum(score(rows)[key] for rows in seeds.values()) / len(seeds), 6)
            for key in METRICS
        }
        for name, seeds in sorted(groups.items())
    }
    return {**{key: run[key] for key in EXACT}, "command": run["command"], "sta": metrics}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("expected", type=Path)
    parser.add_argument(
        "--write", action="store_true", help="Record the result as the expectation."
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="Allowed absolute metric difference; 0 also requires equal fingerprints.",
    )
    args = parser.parse_args(argv)
    got = digest(json.loads(args.result.read_text()))
    if args.write:
        args.expected.write_text(json.dumps(got, indent=2) + "\n")
        return
    want = json.loads(args.expected.read_text())
    problems = []
    if not args.tolerance:
        problems += [f"{key}: {got[key]} != {want[key]}" for key in EXACT if got[key] != want[key]]
    if got["sta"].keys() != want["sta"].keys():
        problems.append(f"suites: {sorted(got['sta'])} != {sorted(want['sta'])}")
    for name in got["sta"].keys() & want["sta"].keys():
        for key in METRICS:
            gap = abs(got["sta"][name][key] - want["sta"][name][key])
            if gap > args.tolerance + 1e-9:
                problems.append(
                    f"{name} {key}: {got['sta'][name][key]} != {want['sta'][name][key]}"
                )
    if problems:
        raise SystemExit(
            "Benchmark differs from " + str(args.expected) + ":\n" + "\n".join(sorted(problems))
        )
    print(f"Matches {args.expected}: fingerprint {got['fingerprint']}, {len(got['sta'])} suites.")


if __name__ == "__main__":
    main()
