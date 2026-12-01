"""Development and held-out parts of the public RCAEval suites.

Development: all of RE1 (scored by grouped cross-validation) plus a seeded part of RE2.
Held out: the rest of RE2 and all of RE3. The RE2 part is drawn by (service, fault)
pair, two services per fault and system, so no pair is in both parts.

Usage: python -m rca_pipeline.bench_split [--data-root DIR] [--write | --check]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from rca_pipeline.bench_data import Case, cases_in

SPLIT_SEED = 2026
DEV_SERVICES_PER_FAULT = 2
SPLIT_FILE = Path(__file__).resolve().parents[1] / "benchmarks" / "split.json"


def re2_dev_ids(cases: list[Case], seed: int = SPLIT_SEED) -> set[str]:
    """Ids of the RE2 cases used for development."""
    services: dict[tuple[str, str], set[str]] = defaultdict(set)
    for case in cases:
        if case.suite == "re2":
            services[case.system, case.fault].add(case.service)
    chosen = set()
    for (system, fault), names in sorted(services.items()):
        rng = random.Random(f"{seed}/{system}/{fault}")
        chosen.update(
            (system, fault, name) for name in rng.sample(sorted(names), DEV_SERVICES_PER_FAULT)
        )
    return {c.id for c in cases if c.suite == "re2" and (c.system, c.fault, c.service) in chosen}


def part(case: Case, dev_ids: set[str]) -> str:
    """'dev' or 'heldout' for a case."""
    return "dev" if case.suite == "re1" or case.id in dev_ids else "heldout"


def digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def manifest(cases: list[Case]) -> dict:
    """Case ids and their SHA-256 per part, suite and system."""
    dev_ids = re2_dev_ids(cases)
    groups: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        groups[f"{part(case, dev_ids)}/{case.suite}/{case.system}"].append(case.id)
    return {
        "seed": SPLIT_SEED,
        "dev_services_per_fault": DEV_SERVICES_PER_FAULT,
        "parts": {
            name: {"cases": len(ids), "sha256": digest(ids)} for name, ids in sorted(groups.items())
        },
        "re2_dev": sorted(case.id for case in cases if case.id in dev_ids),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    root = Path.home() / "data" / "rcaeval"
    default = root / "figshare" / "data"
    parser.add_argument(
        "--data-root", type=Path, default=default if default.exists() else root / "hf"
    )
    parser.add_argument("--write", action="store_true", help="Write benchmarks/split.json.")
    parser.add_argument(
        "--check", action="store_true", help="Fail if the split differs from benchmarks/split.json."
    )
    args = parser.parse_args(argv)
    got = manifest(cases_in(args.data_root))
    if args.write:
        SPLIT_FILE.write_text(json.dumps(got, indent=2) + "\n")
    elif args.check and got != json.loads(SPLIT_FILE.read_text()):
        raise SystemExit(f"Split differs from {SPLIT_FILE}")
    print(json.dumps(got["parts"], indent=2))


if __name__ == "__main__":
    main()
