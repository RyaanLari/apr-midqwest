"""Read an approved train/development release separately from the corpus payloads."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from qrkd.cli import sha256
from qrkd.comparative_design import digest
from qrkd.language_eval import canonical_text


CORPORA = ("wikitext2", "ptb", "imdb")
LANES = ("train", "dev")


def read_json(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


@dataclass(frozen=True)
class Release:
    corpus: str
    generation: str
    manifest: Path
    manifest_sha256: str
    files: dict
    selected_rows: dict
    counts: dict


@dataclass(frozen=True)
class SourceRecord:
    document_id: str
    source_group: str
    text: str


def load_release(directory, corpus, expected_sha256):
    """Bind authorization metadata before reading a corpus source payload."""
    if corpus not in CORPORA:
        raise ValueError("Unsupported registered language corpus")
    if corpus == "imdb":
        manifest = directory / "manifest.json"
        if not manifest.is_file():
            raise ValueError("IMDb scoring requires the accepted PROTO-001-IMDB-G2 manifest")
        return _load_descriptor(directory, corpus, manifest, expected_sha256, "PROTO-001-IMDB-G2")
    return _load_descriptor(directory, corpus, directory / "language-manifest.json", expected_sha256, "P1")


def load_historical_imdb_for_comparison(directory, expected_sha256):
    """Authenticate the superseded roster for score-free old/new comparison only."""
    return _load_descriptor(directory, "imdb", directory / "language-manifest.json",
                            expected_sha256, "historical-imdb-v1")


def _load_descriptor(directory, corpus, manifest, expected_sha256, generation):
    identity = sha256(manifest)
    if identity != expected_sha256:
        raise ValueError("Corpus release manifest SHA-256 differs from the approved value")
    details = read_json(manifest)
    if generation == "PROTO-001-IMDB-G2":
        if details.get("protocol") != generation or details["namespace"].get("namespace") != "imdb":
            raise ValueError("IMDb release does not carry the accepted G2 Stanford subject protocol")
        scope = details["namespace"]
    else:
        scope = details["namespaces"][corpus]
    selected_path = directory / f"{corpus}.selected.json"
    if sha256(selected_path) != scope["files"][selected_path.name]:
        raise ValueError("Selected corpus roster differs from its release bind")
    index = read_json(selected_path)
    selected = {lane: tuple(index[lane]) for lane in LANES}
    counts = {lane: scope["selected"][lane] for lane in LANES}
    for lane in LANES:
        values = selected[lane]
        if (len(values) != counts[lane]["physical_rows"] or len(values) != len(set(values))
                or not values or any(not isinstance(value, str) or not value for value in values)):
            raise ValueError(f"Missing, invalid or duplicate released physical IDs for {lane}")
    if set(selected["train"]) & set(selected["dev"]):
        raise ValueError("Training and development release IDs overlap")
    hashes = {lane: scope["files"][f"{corpus}.{lane}.jsonl"] for lane in LANES}
    return Release(corpus, generation, manifest, identity, hashes, selected, counts)


def _read_lane(release, source_directory, lane):
    path = source_directory / f"{release.corpus}.{lane}.jsonl"
    if sha256(path) != release.files[lane]:
        raise ValueError(f"{lane} source bytes differ from the approved release")
    expected_partition = "train" if lane == "train" else "validation"
    docs = {}
    with path.open("rb") as reader:
        for line in reader:
            row = json.loads(line)
            identifier, group, text = (row[key] for key in ("document_id", "source_group", "text"))
            if not isinstance(identifier, str) or not identifier or row["split"] != expected_partition or identifier in docs:
                raise ValueError(f"Wrong split or duplicate document ID in {lane} source")
            if release.generation == "PROTO-001-IMDB-G2" and not identifier.startswith("imdb:published-train:"):
                raise ValueError("The G2 train/development files must be sourced from the published train partition")
            if not isinstance(group, str) or not group or not isinstance(text, str):
                raise ValueError("Malformed source group or text")
            docs[identifier] = SourceRecord(identifier, group, canonical_text(text))
    if tuple(docs) != release.selected_rows[lane]:
        raise ValueError(f"Physical {lane} document order or multiplicity differs from release")
    if len({doc.source_group for doc in docs.values()}) != release.counts[lane]["unique_groups"]:
        raise ValueError(f"Physical {lane} source-group count differs from release")
    return docs


def _check_group_separation(train, dev):
    metadata = []
    for docs in (train, dev):
        groups = {}
        for doc in docs.values():
            text_key = digest(doc.text)
            if groups.setdefault(text_key, doc.source_group) != doc.source_group:
                raise ValueError("Exact canonical content appears in two source groups")
        metadata.append((set(docs), {d.source_group for d in docs.values()}, set(groups)))
    if any(first & second for first, second in zip(*metadata)):
        raise ValueError("Released train and development overlap in IDs, groups or exact canonical text")


def load_sources(release, source_directory, lane):
    """Authenticate corpus sources and return one train or development lane."""
    if lane not in LANES:
        raise ValueError("This development scorer has access only to released train and development lanes")
    return load_released_sources(release, source_directory)[lane]


def load_released_sources(release, source_directory):
    rows = {lane: _read_lane(release, source_directory, lane) for lane in LANES}
    _check_group_separation(rows["train"], rows["dev"])
    return rows


def groups_for(records):
    groups = defaultdict(list)
    for document in records.values():
        groups[document.source_group].append(document.document_id)
    return dict(groups)
