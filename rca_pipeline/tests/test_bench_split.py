import json
from pathlib import Path

from rca_pipeline.bench_data import Case
from rca_pipeline.bench_split import DEV_SERVICES_PER_FAULT, SPLIT_FILE, manifest, part, re2_dev_ids


def _cases() -> list[Case]:
    return [
        Case(Path(f"{suite}{system}_{service}_{fault}_{rep}"), suite, system, service, fault)
        for suite in ("re1", "re2", "re3")
        for system in ("ob", "tt")
        for service in ("a", "b", "c", "d", "e")
        for fault in ("cpu", "loss")
        for rep in (1, 2, 3)
    ]


def test_re2_dev_takes_whole_service_fault_pairs_and_is_stable():
    cases = _cases()
    dev = re2_dev_ids(cases)
    assert dev == re2_dev_ids(list(reversed(cases)))
    assert len(dev) == 2 * 2 * DEV_SERVICES_PER_FAULT * 3
    pairs = {(c.system, c.group) for c in cases if c.id in dev}
    assert all((c.id in dev) == ((c.system, c.group) in pairs) for c in cases if c.suite == "re2")
    assert {part(c, dev) for c in cases if c.suite == "re1"} == {"dev"}
    assert {part(c, dev) for c in cases if c.suite == "re3"} == {"heldout"}


def test_committed_split_lists_its_parts():
    split = json.loads(SPLIT_FILE.read_text())
    assert split["parts"]["dev/re2/tt"]["cases"] == 36
    assert split["parts"]["heldout/re2/tt"]["cases"] == 54
    assert len(split["re2_dev"]) == 108
    assert set(manifest(_cases())["parts"]) >= {
        "dev/re1/ob",
        "dev/re2/ob",
        "heldout/re2/ob",
        "heldout/re3/ob",
    }
