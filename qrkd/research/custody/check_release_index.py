"""Verify the active P1 identity ledgers without opening examples or model outputs."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path


BASE = Path(__file__).resolve().parents[2]
CUSTODY = BASE / "research/evidence/custody"
LEDGERS = {
    "mnist": "v1/vision/vision-manifest.json",
    "cifar10": "v1/vision/vision-manifest.json",
    "ptb": "v1/language/language-manifest.json",
    "wikitext2": "v2/wikitext2/manifest.json",
    "imdb": "v2/imdb/manifest.json",
}
LANES = ("train", "dev", "rep", "core", "extension", "transfer")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_namespace(name, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    record = manifest["namespaces"][name] if "namespaces" in manifest else manifest["namespace"]
    if record["namespace"] != name:
        raise ValueError(f"Unexpected namespace in {manifest_path}")
    row_file = manifest_path.with_name(f"{name}.rows.jsonl.gz")
    selection_file = manifest_path.with_name(f"{name}.selected.json")
    for path in (row_file, selection_file):
        if digest(path) != record["files"][path.name]:
            raise ValueError(f"Changed identity file: {path}")
    with gzip.open(row_file, "rt", encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    selection = json.loads(selection_file.read_text(encoding="utf8"))
    if len(rows) != record["rows"] or set(selection) != set(LANES):
        raise ValueError(f"Missing records or lane in {name}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate source ID in {name}")

    # Eligible members of a component may occur in only one lane. Excluded
    # duplicate source rows can legitimately share that component.
    lane_of_group = {}
    eligible = {lane: {} for lane in LANES}
    for row in rows:
        lane = row["lane"]
        if lane == "excluded_known_overlap":
            continue
        if lane not in eligible or lane_of_group.setdefault(row["component"], lane) != lane:
            raise ValueError(f"Unexpected or overlapping eligible lane in {name}")
        key = int(row["id"].split(":")[1]) if name in {"mnist", "cifar10"} else row["id"]
        if key in eligible[lane]:
            raise ValueError(f"Ambiguous selection key in {name}/{lane}")
        eligible[lane][key] = row["component"]
    verified = {}
    for lane in LANES:
        keys = selection[lane]
        candidates = eligible[lane]
        if len(set(keys)) != len(keys) or not set(keys).issubset(candidates):
            raise ValueError(f"Invalid selected rows in {name}/{lane}")
        selected_groups = {candidates[key] for key in keys}
        if {key for key, group in candidates.items() if group in selected_groups} != set(keys):
            raise ValueError(f"Partially selected group in {name}/{lane}")
        summary = {"physical_rows": len(keys), "unique_groups": len(selected_groups)}
        if summary != record["selected"][lane]:
            raise ValueError(f"Selection disagrees with source manifest in {name}/{lane}")
        verified[lane] = summary
    return {
        "manifest": manifest_path.relative_to(BASE).as_posix(),
        "manifest_sha256": digest(manifest_path),
        "rows_sha256": digest(row_file),
        "selection_sha256": digest(selection_file),
        "source_rows": len(rows),
        "eligible_components": len(lane_of_group),
        "excluded_source_rows": sum(row["lane"] == "excluded_known_overlap" for row in rows),
        "selected": verified,
    }, {row["content"] for row in rows}


def build():
    namespaces, language_content = {}, {}
    for name, relative in LEDGERS.items():
        namespaces[name], content = check_namespace(name, CUSTODY / relative)
        if name in {"ptb", "wikitext2", "imdb"}:
            language_content[name] = content
    overlaps = {
        f"{first}/{second}": len(language_content[first] & language_content[second])
        for first, second in itertools.combinations(sorted(language_content), 2)
    }
    return {
        "protocol": "PROTO-001-P1/A1 with SPEC-002-W2 and PROTO-001-IMDB-G2",
        "verification_code_sha256": digest(Path(__file__)),
        "namespaces": namespaces,
        "all_language_source_rows_shared_normalized_content_digests": overlaps,
        "scope": "Known normalized whole-document content and recorded source groups. "
                 "Unobserved author identity and public teacher pretraining exposure remain unresolved.",
        "official_scored_rows": 0,
        "release": "Identity index only. Each protected outcome requires its own release.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    destination = parser.parse_args().output
    value = json.dumps(build(), indent=2) + "\n"
    if destination:
        destination.write_text(value, encoding="utf8", newline="\n")
    else:
        print(value, end="")
