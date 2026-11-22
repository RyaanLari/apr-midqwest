"""P1 contrast identities, immutable arm recipes and protected release preflight."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workstreams" / "reviewer" / "proto001"))
from rules import CRITICAL, DESIGN, compare  # frozen P1 and A1

TASKS = {row["id"]: row for row in json.loads((ROOT / "research/tasks.json").read_bytes())["tasks"]}
QUESTIONS = DESIGN["confirmation"]["comparison_ids"]
REGISTRY = {contrast: question for question, contrasts in QUESTIONS.items() for contrast in contrasts}
CORE = [contrast for question in ("C01", "C02", "C03", "C04") for contrast in QUESTIONS[question]]
SEEDS = DESIGN["confirmation_seeds"]
PORTFOLIOS = {"candidate": ("dense_fidelity_r1", "first_wire_hs_r1"),
              "reference": ("linear", "trig_r1")}
CONTROLS = {"permute": "teacher_permutation", "collapse": "collapsed",
            "random_teacher": "random_teacher", "matched_noise": "matched_noise"}
SELECTION_AUTHORITIES = {"C01": "BASE-002", "C02": "BASE-002", "C03": "CTRL-001", "C04": "GEOM-001"}
GEOMETRY = {"layer": "tap", "pool": "pooling", "normalize": "normalization",
            "pairs": "tuples", "scale": "weight"}
SOURCES = {"cifar10_compact": "mnist", **{key: "wikitext2" for key in QUESTIONS["C05"][1:]}}
DESIGN_SHA = hashlib.sha256((ROOT / "workstreams/reviewer/proto001/design.json").read_bytes()).hexdigest()
PAIR_FIELDS = ("initial_state", "schedule", "tuple_tape", "rng", "optimizer_recipe", "inputs",
               "teacher", "student_arch", "preprocessing", "evaluator")


class Invalid(ValueError):
    """Structured eligibility error."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def sha(value, field):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), f"Invalid SHA-256: {field}")
    return value


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
                          .encode("utf-8")).hexdigest()


def time_utc(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(parsed.utcoffset() is not None, "Timestamp has no offset")
    return parsed


def metric_of(contrast):
    return "vision" if contrast.split("_", 1)[0] in {"mnist", "cifar10"} else "language"


def namespace_of(contrast):
    return contrast.split("_", 1)[0]


def budget_of(contrast):
    return "compute" if contrast.endswith("_compute") else "trial"


def keyed(rows, field):
    result = {row[field]: row for row in rows}
    require(len(result) == len(rows), f"Duplicate {field}")
    return result


def design_gate(packet):
    require(packet["protocol"] == "PROTO-001-P1-A1", "Wrong protocol or amendment")
    require(packet["design_sha256"] == DESIGN_SHA, "Wrong frozen design digest")


def selection_of(arm, contrast, side):
    selection = arm["selection"]
    family, slot = selection["family"], selection["slot"]
    require(type(slot) is int and 0 <= slot < 6, "Unregistered family-local slot")
    question = REGISTRY[contrast]
    if question in {"C01", "C05"}:
        expected = "dense_fidelity_r1" if side == "candidate" else "ordinary_kd"
        require(family == expected, f"{contrast} has wrong {side} family")
    if question == "C02":
        require(family in PORTFOLIOS[side] and slot in DESIGN["trial_policy"]["portfolio"]["slots"],
                "Family outside equal-opportunity portfolio")
    if question in {"C03", "C04"}:
        require(family == "dense_fidelity_r1", "Control or geometry must inherit the C01 R1 family")
    kd = DESIGN["trial_policy"]["kd_configs"][slot] if family == "ordinary_kd" else {"T": 2, "kd": 0.5}
    require(selection["kd"] == kd, "KD temperature or mixture outside registered slot")
    geometry = selection["geometry"]
    if family == "ordinary_kd":
        require(geometry is None, "Ordinary KD has a relation geometry")
        require(selection["target"] == "none", "Ordinary KD has a relation target")
    else:
        require(set(geometry) == set(GEOMETRY.values()) | {"input_scale"}, "Wrong geometry factors")
        frozen = DESIGN["trial_policy"]["relation_configs"][slot]
        for part in ("tap", "pooling", "normalization", "tuples"):
            sha(geometry[part], part)
        require(geometry["input_scale"] == frozen["scale"], "Relation input scale disagrees with slot")
        if not (question == "C04" and contrast.endswith("_scale") and side == "reference"):
            require(geometry["weight"] == frozen["lambda"], "Relation weight disagrees with slot")
        require(type(geometry["weight"]) in (int, float) and 0 <= geometry["weight"] < float("inf"),
                "Invalid relation weight")
        target = (CONTROLS[contrast.split("_", 1)[1]]
                  if question == "C03" and side == "reference" else "true_teacher")
        require(selection["target"] == target, "Wrong teacher relation intervention")
    require(sha(arm["selection_sha256"], "selection") == digest(selection), "Selection digest mismatch")
    sha(arm["recipe_or_checkpoints_sha256"], "checkpoint or reproducible recipe")
    return selection


def check_contrast(lock, source_arms):
    contrast = lock["contrast"]
    candidate = selection_of(lock["candidate"], contrast, "candidate")
    reference = selection_of(lock["reference"], contrast, "reference")
    question = REGISTRY[contrast]
    namespace = namespace_of(contrast)
    expected_lane = "transfer" if question == "C05" else "core"
    require(lock["lane"] == expected_lane, "Cross-lane contrast")
    require(lock["seeds"] == SEEDS and all(type(seed) is int for seed in lock["seeds"]),
            "Paired seed roster differs from P1")
    for field in ("ledger_sha256", "source_sha256", "owner_sha256", "analysis_sha256",
                  "paired_plan_sha256"):
        sha(lock[field], field)
    require(lock["namespace"] == namespace, "Cross-domain ledger")
    if question in {"C03", "C04"}:
        anchor = source_arms[f"{namespace}_kd_trial"]["candidate"]["selection"]
        require(candidate == anchor, "Candidate differs from winning C01 equal-trial relation")
        if question == "C03":
            require({**reference, "target": "true_teacher"} == candidate,
                    "C03 changed more than the relation target")
        else:
            changed = GEOMETRY[contrast.split("_", 1)[1]]
            require(set(candidate) == set(reference), "C04 changed method fields")
            require({**reference, "geometry": candidate["geometry"]} == candidate,
                    "C04 changed a field outside geometry")
            actual = {key for key in candidate["geometry"] if candidate["geometry"][key] != reference["geometry"][key]}
            require(actual == {changed}, "C04 replacement must change exactly its registered factor")
    if question == "C05":
        source = f"{SOURCES[contrast]}_kd_trial"
        require(lock["inherited_from"] == source, "Incorrect C05 source-domain selection")
        require(contrast == lock["target_architecture"], "Nonregistered C05 target architecture")
        for field in ("shape_adapter_sha256", "horizon_sha256", "overlap_audit_sha256"):
            sha(lock[field], field)
        require(lock["retuned"] is False, "C05 transfer retuned")
        for side, selection in (("candidate", candidate), ("reference", reference)):
            require(selection == source_arms[source][side]["selection"], "C05 changed source selection")
    return expected_lane


def release_check(packet):
    """Return readiness for core and disjoint C05 metadata. Never open score files."""
    design_gate(packet)
    releases = keyed(packet["dependencies"], "task")
    locks = keyed(packet["locks"], "contrast")
    require(set(locks) <= REGISTRY.keys(), "Unregistered contrast in bundle")
    scope = packet["scope"]
    require(scope in {"synthetic_readiness", "protected_readiness"}, "Nonmetadata bundle scope")
    known = packet["lane_ledger"]
    require(set(known) == {"core", "transfer"}, "Missing reserved lane metadata")
    for lane, by_namespace in known.items():
        for namespace, item in by_namespace.items():
            require(namespace in DESIGN["membership"]["namespaces"] and item["lane"] == lane,
                    "Lane authority has wrong scope")
            for field in ("ledger_sha256", "source_sha256", "owner_sha256", "custody_sha256"):
                sha(item[field], field)
    if "wikitext2" in known["core"] and "wikitext2" in known["transfer"]:
        a, b = known["core"]["wikitext2"], known["transfer"]["wikitext2"]
        require(a["source_sha256"] == b["source_sha256"], "WikiText source revisions disagree")
        require(a["ledger_sha256"] != b["ledger_sha256"] and a["owner_sha256"] != b["owner_sha256"],
                "Core and transfer reuse the same WikiText ledger or owners")
    frozen = time_utc(packet["analysis_frozen_utc"])
    earliest = {lane: time_utc(value) for lane, value in packet["first_score_access_utc"].items()
                if value is not None}
    require(set(packet["first_score_access_utc"]) == {"core", "transfer"}, "Missing lane chronology")
    for access in earliest.values():
        require(frozen < access, "Analysis froze after or at first score access")
    outcomes = {}
    for task, contrasts in (("CONF-001", CORE), ("TRANSFER-001", QUESTIONS["C05"])):
        errors = {}
        dependency_error = []
        for dep in TASKS[task]["depends_on"]:
            record = releases.get(dep)
            if record is None or record["status"] != "accepted":
                dependency_error.append(dep)
            else:
                sha(record["record_sha256"], dep)
        for contrast in contrasts:
            try:
                lane = check_contrast(locks[contrast], locks)
                lock = locks[contrast]
                source_task = SELECTION_AUTHORITIES.get(REGISTRY[contrast])
                if source_task and source_task not in dependency_error:
                    selections = releases[source_task]["reviewed_selections"][contrast]
                    for side in ("candidate", "reference"):
                        require(selections[side] == lock[side]["selection_sha256"],
                                "Lock moved away from the reviewed development selection")
                authority = known[lane][lock["namespace"]]
                for field in ("ledger_sha256", "source_sha256", "owner_sha256"):
                    require(lock[field] == authority[field], f"{field} differs from lane ledger")
                require(lock["analysis_sha256"] == packet["analysis_sha256"], "Analysis lock mismatch")
                sha(lock["lock_record_sha256"], "lock record")
                plans = lock["seed_plan_sha256"]
                require(set(plans) == {str(seed) for seed in SEEDS}, "Seed plan roster differs from P1")
                require(lock["paired_plan_sha256"] == digest(plans), "Seed plan collection digest mismatch")
                for plan_hash in plans.values():
                    sha(plan_hash, "seed plan")
                lock_utc = time_utc(lock["locked_utc"])
                if lane in earliest:
                    require(lock_utc < earliest[lane], "Contrast lock after or at first score access")
                    require(all(time_utc(releases[dep]["released_utc"]) < earliest[lane]
                                for dep in TASKS[task]["depends_on"] if dep not in dependency_error),
                            "Dependency released after or at first score access")
            except (Invalid, KeyError, TypeError, ValueError) as error:
                errors[contrast] = str(error)
        outcomes[task] = {"missing_releases": dependency_error, "contrast_errors": errors,
                          "metadata_complete": not (dependency_error or errors)}
        if task == "TRANSFER-001":
            outcomes[task]["endpoint_metadata_complete"] = {
                contrast: not dependency_error and contrast not in errors for contrast in contrasts}
    return {"scope": scope, "production_score_authorized": False, "gates": outcomes}
