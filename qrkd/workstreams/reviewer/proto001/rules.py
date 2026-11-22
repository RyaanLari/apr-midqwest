"""Prospective model-free allocation and paired conditional inference for P1."""
import hashlib
import json
import math
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path

DESIGN = json.loads(Path(__file__).with_name("design.json").read_text(encoding="utf8"))
CRITICAL = {4: 3.3352949398170852, 8: 3.8552257560648977, 10: 4.029337177642779}


def digest(salt, namespace, component):
    if namespace not in DESIGN["membership"]["namespaces"]:
        raise ValueError("Unknown dataset namespace")
    encoded = json.dumps([salt, namespace, component], separators=(",", ":"),
                         ensure_ascii=False).encode("utf8")
    return hashlib.sha256(encoded).digest()


def bucket(salt, namespace, component):
    return int.from_bytes(digest(salt, namespace, component)[:4], "big") * 10000 // 2**32


def text_key(document):
    normalized = " ".join(unicodedata.normalize("NFC", document).casefold().split())
    if not normalized:
        raise ValueError("Empty normalized document")
    return hashlib.sha256(normalized.encode("utf8")).hexdigest()


def allocation(namespace, rows):
    """Input IDs are unique per corpus. Optional provenance includes source system."""
    rows = list(rows)
    by_id = {}
    links = {}
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in rows:
        identity, key = row["id"], row["content"]
        if identity in by_id or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Duplicate ID or malformed content SHA-256")
        if row["split"] not in {"train", "dev", "test"}:
            raise ValueError("Unknown source split")
        by_id[identity] = row
        root(key)
        for tag in row.get("provenance", []):
            previous = links.setdefault(tag, key)
            a, b = sorted([root(key), root(previous)])
            parent[b] = a

    members = defaultdict(set)
    for row in rows:
        members[root(row["content"])].add(row["split"])
    result = {}
    s = DESIGN["membership"]
    for identity, row in by_id.items():
        component = root(row["content"])
        splits = members[component]
        if row["split"] == "test" and splits != {"test"}:
            lane = "excluded_known_overlap"
        elif row["split"] == "dev" and "train" in splits:
            lane = "excluded_known_overlap"
        elif row["split"] != "test":
            if row["split"] == "train" and namespace in {"mnist", "cifar10"}:
                lane = "train" if bucket(s["train_dev_salt"], namespace, component) < 9000 else "dev"
            else:
                lane = row["split"]
        elif bucket(s["official_test_salt"], namespace, component) < 4000:
            lane = "rep"
        else:
            v = bucket(s["lane_salt"], namespace, component)
            lane = "core" if v < 6000 else "extension" if v < 8000 else "transfer"
        result[identity] = {"component": component, "lane": lane}
    return result


def select_ids(allocated, namespace, lane, count):
    if type(count) is not int or count < 1:
        raise ValueError("Positive group cap required")
    groups = defaultdict(list)
    for identity, item in allocated.items():
        if item["lane"] == lane:
            groups[item["component"]].append(identity)
    salt = DESIGN["confirmation"]["subset_salt"]
    ordered = sorted(groups, key=lambda key: (digest(salt, namespace, key), key))
    return [identity for key in ordered[:count] for identity in sorted(groups[key])]


def verify_evaluated_ids(expected_keys, observed_keys):
    target, actual = list(expected_keys), list(observed_keys)
    if not target or len(set(target)) != len(target) or len(set(actual)) != len(actual):
        raise ValueError("Empty target or duplicate evaluation key")
    if set(target) != set(actual):
        raise ValueError("Scored ID set differs from the lock")


def score(metric, records):
    rows = list(records)
    if not rows or any(type(n) is not int or n < 1 or not math.isfinite(x) or x < 0 for x,n in rows):
        raise ValueError("Expected finite nonnegative sums and positive integer counts")
    if metric not in {"vision", "language"} or (metric == "vision" and
            any(x > n or not float(x).is_integer() for x,n in rows)):
        raise ValueError("Invalid metric or accuracy counts")
    return math.fsum(x for x,n in rows) / sum(n for x,n in rows)


def compare(question, comparison_id, metric, candidate, reference):
    """Mappings hold one already correctly aggregated score per training seed."""
    ids = DESIGN["confirmation"]["comparison_ids"][question]
    if comparison_id not in ids:
        raise ValueError("Unregistered comparison")
    expected_metric = "vision" if comparison_id.startswith(("mnist","cifar10")) else "language"
    if metric != expected_metric:
        raise ValueError("Metric disagrees with registered domain")
    seeds = DESIGN["confirmation_seeds"]
    if set(candidate) != set(seeds) or set(reference) != set(seeds):
        raise ValueError("Incomplete or extraneous seed")
    sign = 1 if metric == "vision" else -1
    values = []
    for key in seeds:
        a,b = candidate[key],reference[key]
        if not all(math.isfinite(x) and x >= 0 and (metric != "vision" or x <= 1) for x in (a,b)):
            raise ValueError("Ineligible score")
        values.append(sign*(a-b))
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half = CRITICAL[len(ids)]*sd/math.sqrt(len(values))
    lo,hi = mean-half,mean+half
    delta = DESIGN["endpoints"]["thresholds"][metric]
    magnitude = max(1.0, abs(lo), abs(hi), *candidate.values(), *reference.values())
    tolerance = 16 * math.ulp(magnitude)
    if tolerance >= delta / 10:
        raise ValueError("Insufficient binary64 resolution for the effect threshold")

    def snap(endpoint):
        for boundary in (-delta, delta):
            if abs(endpoint-boundary) <= tolerance:
                return boundary
        return endpoint

    decision_lo, decision_hi = snap(lo), snap(hi)
    if decision_lo > delta:
        decision = "material_benefit"
    elif decision_hi < -delta:
        decision = "material_harm"
    elif decision_lo >= -delta and decision_hi <= delta:
        decision = "practical_equivalence"
    elif decision_hi < delta:
        decision = "excludes_material_benefit"
    else:
        decision = "unresolved"
    return {"benefit_by_seed": values, "mean": mean, "sd": sd, "halfwidth":half,
            "bounds":[lo,hi], "decision_bounds":[decision_lo,decision_hi],
            "boundary_tolerance":tolerance, "decision":decision, "family_size":len(ids)}


def choose(candidates, metric):
    """Rank two-seed development results. Failures consume slots and cannot win."""
    if metric not in {"vision","language"}:
        raise ValueError("Unknown metric")
    valid = []
    for family, slot, measurements in candidates:
        if set(measurements) != set(DESIGN["development_seeds"]):
            continue
        values = list(measurements.values())
        if all(math.isfinite(x) and x >= 0 and (metric != "vision" or x <= 1) for x in values):
            utility = statistics.mean(values) * (-1 if metric == "vision" else 1)
            valid.append((utility, slot, family))
    if not valid:
        raise ValueError("No eligible two-seed development configuration")
    _,slot,family = min(valid)
    return family,slot
