"""Verify the compact M1 result directly from immutable private Git objects."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import zipfile


ROOT = Path(__file__).resolve().parents[1]
BASE = "595c54bb3f7e67683662ce9e23d6258e549f81b2"
RESULT = "982b6d5b60b8324bd7c6597bf031eefb8737bd39"
DIRECTORY = "handoff/wiki4080/fallback/"
SEEDS = (104729, 104759)
SLOTS = {"ordinary_kd": 3, "trig_r1": 0}


def blob(commit, path):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def require(condition, description):
    if not condition:
        raise ValueError(description)


def verify(commit):
    announcement = blob(commit, DIRECTORY + "COMPLETE.json")
    complete = json.loads(announcement)
    baseline = json.loads(blob(BASE, "research/evidence/milestone1/baseline-v1.json"))
    require(complete["status"] == "COMPLETE", "Incomplete packet")
    require(complete["input_sha"] == baseline["input_commit"], "Input pin")
    require(complete["runner"]["base_commit"] == baseline["runner_commit"], "Runner pin")
    require(complete["pinned_scientific_artifacts"]["baseline"]["commit"] == BASE, "Parent baseline")
    require(complete["laptop_device"] == baseline["device"]["name"], "Baseline device")
    require(complete["original_desktop"]["completed"] == 0, "Prior 4080-only outcome")
    for link in complete["pinned_scientific_artifacts"].values():
        require(digest(blob(link["commit"], link["path"])) == link["git_blob_sha256"], link["path"])
    peer_link = complete["external_peer_arithmetic"]
    peer_bytes = blob(peer_link["commit"], peer_link["path"])
    require(digest(peer_bytes) == peer_link["sha256"], "Peer result hash")
    peer = json.loads(peer_bytes)
    archive = complete["native_archive"]
    index_bytes = blob(commit, archive["inventory_path"])
    require(digest(index_bytes) == archive["inventory_sha256"], "ZIP inventory hash")
    data = blob(commit, archive["path"])
    require(digest(data) == archive["sha256"] and len(data) == archive["bytes"], "ZIP payload")
    inventory = json.loads(index_bytes)["source_paths_relative_to_producer_and_zip"]
    signed = {fit["job_id"]: fit for fit in baseline["fits"]}
    published = {(row["seed"], row["family"]): row for row in complete["results"]}
    expected = {(seed, family) for seed in SEEDS for family in SLOTS}
    require(set(published) == expected and len(complete["results"]) == 4, "Four unique fit identities")
    identities = {}
    means = {}
    article_owners = []
    with zipfile.ZipFile(io.BytesIO(data)) as zipped:
        require(zipped.testzip() is None, "ZIP CRC")
        require(set(zipped.namelist()) == set(inventory) and len(zipped.namelist()) == len(inventory) == 29, "ZIP roster")
        for name, record in inventory.items():
            value = zipped.read(name)
            require(len(value) == record["bytes"] and digest(value) == record["sha256"], name)
        for seed, family in sorted(expected):
            slot = SLOTS[family]
            job = f"trial__development__{family}__s{slot}__{seed}"
            folder = f"trial/{job}/"
            rbytes = zipped.read(folder + "receipt.json")
            receipt = json.loads(rbytes)
            setup = json.loads(zipped.read(folder + "setup.json"))["identity"]
            seal = json.loads(zipped.read(folder + "endpoint-seal.json"))
            truth = signed[job]["metrics"]
            row = published[seed, family]
            require(row["slot"] == slot and setup["job_id"] == receipt["job_id"] == job, job)
            require(receipt["trial"] == signed[job]["recipe"] == setup["trial"], "Objective")
            require(setup["gpu"] == complete["laptop_device"], "Execution device")
            require(setup["initialization_sha256"] == truth["init"], "Seed initialization")
            require(setup["schedule_sha256"] == receipt["schedule_sha256"] == truth["train_tape"], "Schedule")
            require(setup["teacher_tensor_sha256"] == truth["teacher"], "Teacher")
            require(seal["files"] == signed[job]["source_files"], "Endpoint seal")
            for name in ("receipt.json", "setup.json", "progress.jsonl"):
                require(digest(zipped.read(folder + name)) == seal["files"][name], folder + name)
            require(digest(rbytes) == truth["receipt_sha256"] == row["receipt_sha256"], "Published receipt")
            require(receipt["checkpoint_sha256"] == row["checkpoint_sha256"] == truth["checkpoint_sha256"], "Student checkpoint pin")
            require(receipt["applied_updates"] == truth["updates"] == 127, "Applied updates")
            require(receipt["owned_train_tokens"] == row["owned_train_tokens"] == truth["train_targets"], "Training ownership")
            dev = receipt["development"]
            require(dev["owned_key_sha256"] == truth["dev_ownership"] == complete["registered_development_token_digest"], "Development identities")
            docs = dev["documents"]
            owners = [(doc["id"], doc["owned_targets"]) for doc in docs]
            count = sum(n for _, n in owners)
            require(len(owners) == len(set(doc for doc, _ in owners)) == 32 and count == 129276, "Article owners and denominator")
            if article_owners:
                require(owners == article_owners, "Changed document identities or token ownership")
            else:
                article_owners = owners
            mean = math.fsum(doc["nll_sum"] for doc in docs) / count
            require(abs(mean - row["mean_nll"]) < 1e-12, "Token-weighted NLL")
            require(math.isclose(math.exp(mean), row["ppl"], rel_tol=1e-12), "Perplexity")
            identities[seed, family] = (truth["teacher"], truth["init"], truth["train_tape"], truth["dev_ownership"])
            means[seed, family] = mean
    effects = {}
    for seed in SEEDS:
        require(identities[seed, "ordinary_kd"] == identities[seed, "trig_r1"], "Within-seed pairing")
        effect = means[seed, "trig_r1"] - means[seed, "ordinary_kd"]
        peer_pair = next(pair for pair in peer["pairs"] if pair["seed"] == seed)
        require(abs(effect - complete["paired_effects"][str(seed)]) < 1e-12, "Published signed difference")
        require(abs(effect - float(peer_pair["trig_r1_minus_ordinary_kd_mean_nll"])) < 1e-12, "Peer arithmetic")
        effects[str(seed)] = effect
    return {"return_commit": commit, "complete_sha256": digest(announcement), "archive_sha256": digest(data),
            "verified_archive_members": len(inventory), "baseline_commit": BASE, "reviewed_fits": len(signed),
            "development_articles": len(article_owners), "development_targets_per_fit": 129276,
            "applied_updates_per_fit": 127, "device": complete["laptop_device"],
            "peer_commit": peer_link["commit"], "trig_minus_kd_nats_per_token_using_fsum": effects}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", default=RESULT)
    args = parser.parse_args()
    print(json.dumps(verify(args.commit), indent=2, allow_nan=False))
