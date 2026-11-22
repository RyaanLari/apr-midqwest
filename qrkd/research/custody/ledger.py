"""Write reproducible identity-only allocation records using the accepted P1 rules."""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from workstreams.reviewer.proto001 import rules


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_namespace(directory, name, inputs, sources, *, vision, include_test):
    """Rows carry source IDs, content digests and provenance, never labels or scores."""
    directory.mkdir(parents=True, exist_ok=True)
    assigned = rules.allocation(name, inputs)
    groups = {row["component"] for row in assigned.values()}
    output = directory / f"{name}.rows.jsonl.gz"
    with output.open("xb") as binary:
        with gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0) as zipped:
            for row in inputs:
                entry = {**row, **assigned[row["id"]]}
                line = json.dumps(entry, separators=(",", ":"), ensure_ascii=False)
                zipped.write((line + "\n").encode("utf8"))
    config = rules.DESIGN
    dose = config["training_dose"]["vision" if vision else "language"]
    test_cap = config["confirmation"]["subset_limits"]["vision_groups" if vision else "language_groups"]
    caps = {"train": dose["fit_examples_max" if vision else "fit_documents_max"],
            "dev": dose["dev_examples_max" if vision else "dev_documents_max"]}
    if include_test:
        caps.update(rep=max(1, len(groups)), core=test_cap, extension=test_cap, transfer=test_cap)
    selected = {}
    selections = {}
    for lane, cap in caps.items():
        identities = rules.select_ids(assigned, name, lane, cap)
        selected[lane] = [int(key.split(":")[1]) for key in identities] if vision else identities
        selections[lane] = {
            "physical_rows": len(identities),
            "unique_groups": len({assigned[key]["component"] for key in identities}),
        }
    selection = directory / f"{name}.selected.json"
    write_json(selection, selected)
    return {
        "namespace": name, "sources": sources, "rows": len(inputs), "unique_groups": len(groups),
        "rows_per_lane": dict(sorted(Counter(row["lane"] for row in assigned.values()).items())),
        "selected": selections, "files": {p.name: file_hash(p) for p in (output, selection)},
        "id_format": ("zero-based physical row in official train for train/dev and official test for "
                      "rep/core/extension/transfer" if vision else "SPEC-002 source document ID"),
    }
