"""Check all exposed G2 train/dev rows and produce a score-free smoke selector."""

import argparse
import json
from pathlib import Path

from run import HERE, bind_cpu, digest, load_tokenizer, read_json, sha256, software, write_json
from release import groups_for, load_historical_imdb_for_comparison, load_release, load_released_sources, load_sources
from scorer import encode_doc
from qrkd.comparative_language import windows_for


def rejected(fn, fragment):
    try:
        fn()
    except ValueError as error:
        if fragment in str(error):
            return True
        raise
    raise AssertionError(f"Unaccepted release or lane entered source access: {fragment}")


def profile(release, sources, tokenizer, size):
    result = {}
    for lane, docs in sources.items():
        rows = []
        for identifier, doc in docs.items():
            tokens = encode_doc(tokenizer, doc)
            if any(not 0 <= token < size for token in tokens):
                raise ValueError(f"Tokenizer output exceeds registered vocabulary: {identifier}")
            rows.append({"document_id": identifier, "source_group": doc.source_group, "tokens": len(tokens),
                         "canonical_text_sha256": digest(doc.text), "token_ids_sha256": digest(tokens)})
        result[lane] = {"source_payload_sha256": release.files[lane], "physical_rows": len(rows),
                        "source_groups": len({row["source_group"] for row in rows}),
                        "owned_targets": sum(max(0, row["tokens"]-1) for row in rows),
                        "ordered_id_sha256": digest(list(docs)), "member_and_tokens_sha256": digest(rows),
                        "rows": rows}
    return result


def choose(sources, tokenizer, protocol):
    data = sources["dev"]
    groups = groups_for(data)
    salt = protocol["imdb_g2_correction"]["smoke_selection_salt"]
    recipe = protocol["window_recipe"]
    ranked = sorted((group for group, ids in groups.items() if len(ids) == 1),
                    key=lambda group: (digest([salt, group]), group))
    for group in ranked:
        identifier = groups[group][0]
        tokens = encode_doc(tokenizer, data[identifier])
        first = next(iter(windows_for(identifier, tokens, 0, recipe["context"], recipe["stride"])), None)
        if first is not None:
            selected = [first.start, first.end, first.first_target]
            return ([{"source_group": group, "documents": [{"document_id": identifier, "windows": [selected]}]}],
                    {"document_id": identifier, "source_group": group, "owned_tokens": first.owned,
                     "window": selected, "context_tokens_sha256": digest(first.ids),
                     "owner_keys_sha256": digest([(identifier, key) for key in range(first.first_target, first.end)])})
    raise ValueError("The source-only smoke recipe has no eligible singleton-group development row")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups-output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.groups_output.exists():
        raise FileExistsError("Use unused output names for the G2 source-only audit")
    protocol_path = HERE / "protocol_g2.json"
    protocol = read_json(protocol_path)
    runtime = software(bind_cpu(protocol["device"]["os_logical_cpu"]))
    tokenizer, size = load_tokenizer(args.project_root, protocol)
    current_data = protocol["release_pins"]["imdb"]
    old_data = protocol["imdb_g2_correction"]["historical_source_for_metadata_comparison"]
    current_path, old_path = (args.project_root / info["canonical_directory"] for info in (current_data, old_data))
    current = load_release(current_path, "imdb", current_data["sha256"])
    old = load_historical_imdb_for_comparison(old_path, old_data["sha256"])
    checks = {
        "active_consumer_rejects_genuine_historical_manifest": rejected(
            lambda: load_release(old_path, "imdb", old_data["sha256"]), "requires the accepted"),
        "current_path_rejects_historical_manifest_sha": rejected(
            lambda: load_release(current_path, "imdb", old_data["sha256"]), "differs"),
        "current_release_rejects_historical_source_payloads": rejected(
            lambda: load_released_sources(current, old_path), "source bytes differ"),
        "protected_source_lane_rejected_before_any_source_open": rejected(
            lambda: load_sources(current, current_path, "transfer"), "only"),
    }
    before, after = load_released_sources(old, old_path), load_released_sources(current, current_path)
    old_profile, current_profile = (profile(release, sources, tokenizer, size)
                                    for release, sources in ((old, before), (current, after)))
    overlap = {}
    for lane in ("train", "dev"):
        intersection = set(before[lane]) & set(after[lane])
        if any(before[lane][item].text != after[lane][item].text for item in intersection):
            raise ValueError("Shared old/new physical source rows have changed canonical text")
        overlap[lane] = {"shared_physical_ids": len(intersection),
                         "old_only": len(before[lane]) - len(intersection),
                         "new_only": len(after[lane]) - len(intersection),
                         "shared_canonical_text_unchanged": True}
    if (current.counts["train"] != {"physical_rows": 1604, "unique_groups": 256}
            or current.counts["dev"] != {"physical_rows": 35, "unique_groups": 32}
            or overlap["train"]["shared_physical_ids"] != 48 or overlap["dev"]["shared_physical_ids"] != 1):
        raise ValueError("Independently read G2 selected memberships differ from the accepted record")
    old_sample, current_sample = (choose(sources, tokenizer, protocol) for sources in (before, after))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.groups_output.parent.mkdir(parents=True, exist_ok=True)
    args.groups_output.write_bytes((json.dumps(current_sample[0], indent=2) + "\n").encode("utf-8"))
    receipt = {
        "protocol_sha256": sha256(protocol_path), "runtime": runtime, "script_sha256": sha256(Path(__file__)),
        "historical": {"manifest_sha256": old.manifest_sha256, "generation": old.generation,
                       "lanes": old_profile, "source_only_sample": old_sample[1]},
        "current": {"manifest_sha256": current.manifest_sha256, "generation": current.generation,
                    "lanes": current_profile, "source_only_sample": current_sample[1]},
        "comparison": overlap, "negative_controls": checks, "source_groups_and_exact_text_disjoint_between_lanes": True,
        "smoke_selector_sha256": sha256(args.groups_output), "model_calls": 0, "protected_lane_access": False,
    }
    write_json(args.output, receipt)
    print(json.dumps({"output_sha256": sha256(args.output), "selector_sha256": sha256(args.groups_output),
                      "train_rows": len(after["train"]), "dev_rows": len(after["dev"]),
                      "smoke_owned_targets": current_sample[1]["owned_tokens"], "negative_controls": checks}))


if __name__ == "__main__":
    main()
