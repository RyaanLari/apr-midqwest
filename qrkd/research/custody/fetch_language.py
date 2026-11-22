"""Retrieve only pinned source objects needed for language identity allocation."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

from workstreams.classical_baselines.language_sources import sources
from .ledger import write_json


def metadata(url):
    request = Request(url, headers={"User-Agent": "QRKD-identity-custody/1.0"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def official_objects():
    for name, repo, rev, directory in (
        ("wikitext2-test.parquet", "Salesforce/wikitext", sources.WIKI_REV, "wikitext-2-raw-v1"),
        ("imdb-test.parquet", "stanfordnlp/imdb", sources.IMDB_REV, "plain_text"),
    ):
        path = f"{directory}/test-00000-of-00001.parquet"
        index = f"https://huggingface.co/api/datasets/{repo}/tree/{rev}/{directory}"
        record, = [entry for entry in metadata(index) if entry["path"] == path]
        yield name, f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}", {
            "index": index, "bytes": record["size"], "algorithm": "sha256", "digest": record["lfs"]["oid"],
        }
    rev = sources.PTB_REV
    index = f"https://api.github.com/repos/wojzaremba/lstm/git/trees/{rev}?recursive=1"
    entry, = [item for item in metadata(index)["tree"] if item["path"] == "data/ptb.test.txt"]
    yield "ptb-test.txt", f"{sources.PTB}/data/ptb.test.txt", {
        "index": index, "bytes": entry["size"], "algorithm": "git-blob-sha1", "digest": entry["sha"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = {}
    try:
        for name, url, identity in official_objects():
            record = sources.fetch(args.output, name, url)
            records[name] = {**record, "upstream": identity}
            if not record["accepted"]:
                raise OSError(f"Retrieval failed for {name}")
            data = (args.output / name).read_bytes()
            digest = (hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                      if identity["algorithm"] == "git-blob-sha1" else hashlib.sha256(data).hexdigest())
            if len(data) != identity["bytes"] or digest != identity["digest"]:
                raise ValueError(f"Official content identity failed for {name}")
            records[name]["upstream_digest_verified"] = True
    finally:
        write_json(args.output / "retrieval.json", {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                                   "purpose": "group identities", "files": records})


if __name__ == "__main__":
    main()
