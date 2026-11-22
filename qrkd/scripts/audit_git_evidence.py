"""Check which signed evidence bytes can be reconstructed from a Git commit alone."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess


def byte_match(blob, expected):
    if hashlib.sha256(blob).hexdigest() == expected:
        return "git_blob"
    if b"\0" in blob:
        return "mismatch"
    try:
        blob.decode("utf-8")
    except UnicodeDecodeError:
        return "mismatch"
    lf = blob.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    if b"\r" not in lf and blob in (lf, crlf):
        for name, candidate in (("lf_checkout", lf), ("crlf_checkout", crlf)):
            if hashlib.sha256(candidate).hexdigest() == expected:
                return name
    return "mismatch"


def audit(root, ref):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    commit = git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()
    files = {}
    for entry in git("ls-tree", "-rz", commit).split(b"\0"):
        if entry:
            header, name = entry.split(b"\t", 1)
            files[name.decode()] = header.split()[2]
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=root, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as reader:
        cache = {}

        def read(name):
            oid = files[name]
            if oid not in cache:
                reader.stdin.write(oid + b"\n")
                reader.stdin.flush()
                found, kind, size = reader.stdout.readline().split()
                if found != oid or kind != b"blob":
                    raise ValueError(f"Missing Git blob for {name}")
                data = reader.stdout.read(int(size))
                if len(data) != int(size) or reader.stdout.read(1) != b"\n":
                    raise ValueError(f"Incomplete Git blob for {name}")
                cache[oid] = data
            return cache[oid]

        try:
            state = json.loads(read("state/campaign.json"))
            raw = {}
            for name in files:
                if name.startswith("research/evidence/retained/") and name.endswith(".json"):
                    index = json.loads(read(name))
                    directory = index.get("canonical_directory", index.get("destination", "artifacts"))
                    entries = index["files"] if "files" in index else index["sha256"]
                    for relative, info in entries.items():
                        path = f"{directory}/{relative}".replace("\\", "/")
                        raw.setdefault(path, set()).add(info["sha256"] if isinstance(info, dict) else info)
            candidates = {}
            for path in files:
                candidates.setdefault(path.rsplit("/", 1)[-1], []).append(path)
            aliases, checks, receipts = {}, {}, {}
            for kind, group in (("task", "tasks"), ("question", "questions")):
                for key, row in state[group].items():
                    receipt = row.get("reviewer_record")
                    if not receipt:
                        continue
                    path = receipt["path"]
                    if path not in files or byte_match(read(path), receipt["sha256"]) == "mismatch":
                        raise ValueError(f"The reviewed receipt for {key} cannot be reconstructed from {commit}: {path}")
                    review = json.loads(read(path))
                    if (review["target"] != {"kind": kind, "id": key} or review["decision"] != "accept" or
                            review["recommended_status"] != row["status"] or review["producer_id"] == review["reviewer_id"]):
                        raise ValueError(f"Signed receipt identity or decision differs for {key}")
                    items = [receipt, *review["evidence"]]
                    if not set(row["evidence"]) <= {item["path"] for item in review["evidence"]}:
                        raise ValueError(f"Acceptance cites an unreviewed file for {key}")
                    counts = Counter()
                    for item in items:
                        path, expected = item["path"], item["sha256"]
                        if path in files:
                            status = byte_match(read(path), expected)
                        else:
                            status = "retained_hash_only" if path in raw else "external_file"
                            if path in raw and raw[path] != {expected}:
                                status = "mismatch"
                            else:
                                for candidate in candidates.get(path.rsplit("/", 1)[-1], []):
                                    match = byte_match(read(candidate), expected)
                                    if match != "mismatch":
                                        aliases[path] = {"tracked_path": candidate, "byte_match": match}
                                        status = "git_alias"
                                        break
                        checks[path, expected] = status
                        counts[status] += 1
                    receipts[key] = dict(sorted(counts.items()))
        finally:
            reader.stdin.close()
    return {"commit": commit, "scientific_receipts": len(receipts), "per_receipt": receipts,
            "unique_path_hash_counts": dict(sorted(Counter(checks.values()).items())),
            "reconstructible_path_aliases": dict(sorted(aliases.items())),
            "exceptions": [{"path": path, "sha256": digest, "status": status}
                           for (path, digest), status in sorted(checks.items())
                           if status in {"mismatch", "external_file"}],
            "scope": "Git blob and checkout cases reproduce the signed SHA-256. A retained hash verifies the recorded inventory pointer only. Use qrkd.py verify-reviews with local raw artifacts to check their bytes."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref", nargs="?", default="HEAD")
    args = parser.parse_args()
    result = audit(Path(__file__).resolve().parents[1], args.ref)
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result["unique_path_hash_counts"].get("mismatch")))
