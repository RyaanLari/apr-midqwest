"""Trace the six previously evaluated GPT-2 excerpts through revised source grouping."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from .check_release_index import BASE, CUSTODY, LEDGERS, digest


def trace():
    original = BASE / "artifacts/eval001-gpt2-packed-fp64-20261122T052420Z/packed_evaluation.json"
    selected = json.loads(original.read_bytes())["selection"]
    grouped = defaultdict(list)
    for item in selected:
        grouped[item["corpus"]].append(item)
    traced = []
    for name, excerpts in grouped.items():
        ledger = (CUSTODY / LEDGERS[name]).with_name(name + ".rows.jsonl.gz")
        with gzip.open(ledger, "rt", encoding="utf8") as stream:
            rows = {row["id"]: row for row in map(json.loads, stream)}
        for item in excerpts:
            row = rows[item["document_id"]]
            changed = row["lane"] != item["split"]
            fit_members = [
                key for key, other in rows.items()
                if other["lane"] == "train" and other["component"] == row["component"]
            ] if changed else []
            ids = json.dumps(item["selected_ids"], separators=(",", ":")).encode("ascii")
            traced.append({
                "document_id": row["id"], "original_split": item["split"],
                "current_lane": row["lane"], "component": row["component"],
                "provenance": row.get("provenance", []),
                "excerpt_tokens": len(item["selected_ids"]),
                "next_token_targets": len(item["selected_ids"]) - 1,
                "excerpt_token_ids_sha256": hashlib.sha256(ids).hexdigest(),
                "row_ledger_sha256": digest(ledger),
                "changed_membership_fit_ids": fit_members,
            })
    return {
        "protocol": "EVAL-001 authentic packed FP64 input eligibility under P1/W2/G2",
        "source_receipt": str(original.relative_to(BASE).as_posix()),
        "source_sha256": digest(original), "trace_code_sha256": digest(Path(__file__)),
        "excerpts": traced,
        "original_targets": sum(r["next_token_targets"] for r in traced),
        "targets_from_examples_with_revised_eligibility": sum(
            r["next_token_targets"] for r in traced if r["original_split"] != r["current_lane"]
        ),
        "protected_scoring_calls": 0,
    }


if __name__ == "__main__":
    print(json.dumps(trace(), indent=2))
