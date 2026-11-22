"""Executable EXT-004 preparation. All functions take explicit inputs. No training or scoring CLI."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from qrkd import baselines, comparative_relations, extension_screen as ext

CFG = json.loads((ROOT / "configs/experiments/ext004_preparation.json").read_bytes())
REG = {m["id"]: m for m in json.loads(
    (ROOT / "research/specifications/extensions/EXT-001-R1.json").read_bytes())["methods"]}


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def schedule(components, seed):
    fit = [r["rows"][0] for r in components["fit"]]
    if len(set(fit)) != len(fit) or len(fit) != CFG["steps"] * CFG["batch"]:
        raise ValueError("Expected one full epoch of unique source rows")
    random.Random(seed + 710011).shuffle(fit)
    return [fit[k:k + CFG["batch"]] for k in range(0, len(fit), CFG["batch"])]


def queue(components, *, replication=None):
    arms = list(CFG["arms"])
    seeds = CFG["seeds"]
    if replication is not None:
        match = next(c for c in CFG["contrasts"] if c["id"] == replication)
        arms = [match["candidate"], *match["comparators"]]
        seeds = CFG["replication_seeds"]
    jobs = []
    for seed in seeds:
        order = arms.copy()
        random.Random(seed + 330017).shuffle(order)
        plan = digest(schedule(components, seed))
        jobs.extend(dict(seed=seed, arm=arm, ordered_batches_sha256=plan, steps=CFG["steps"],
                         pairs_per_update=CFG["batch"] * (CFG["batch"] - 1) // 2) for arm in order)
    return jobs


def grams(raw, arm, bandwidth):
    a = CFG["arms"][arm]
    if a["kind"] == "trig_r1":
        rows = comparative_relations.prepare_rows(raw.double().flatten(1), a["scale"])
        n = len(rows)
        pairs = torch.cartesian_prod(torch.arange(n), torch.arange(n))
        return baselines.kernel_values(rows, pairs, baselines.KernelSpec("trig_r1", n_qubits=4)).reshape(n, n)
    m = REG[a["method"]]
    z = ext.angles(raw.double(), CFG["qubits"], m["layout"])
    if a["kind"] == "exact":
        encoding = ext.encode(z, m)
        return ext.kernel(encoding, encoding, m, CFG["qubits"])
    if a["kind"] == "EDGE-STAR":
        az, bz = z.chunk(2, 1)
        f = torch.stack((az.sin(), az.cos(), bz.sin(), bz.cos()), -1)
        edges = f[:, :1, :, None] * f[:, 1:, None, :]
        joined = F.normalize(torch.cat((f.flatten(1), edges.flatten(1)), 1), dim=1)
        return joined @ joined.T
    return ext.classical(z, z, m, a["kind"], bandwidth)


def bandwidth_from_fit_teacher(raw):
    z = ext.angles(raw.detach().double(), CFG["qubits"], "row_major")
    distances = torch.pdist(z)
    positive = distances[distances > 0]
    if not positive.numel():
        raise ValueError("No positive teacher fit distance")
    return float(positive.median())


@dataclass(frozen=True)
class TargetBlock:
    keys: tuple
    context: str
    arm: str
    bandwidth: float
    target: torch.Tensor


def teacher_block(raw, keys, arm, bandwidth, context):
    if not isinstance(context, str) or len(context) != 64:
        raise ValueError("Expected verified SHA-256 of native teacher source manifest")
    if len(keys) != raw.shape[0] or len(set(keys)) != len(keys):
        raise ValueError("Ambiguous teacher identity")
    with torch.no_grad():
        return TargetBlock(tuple(keys), context, arm, bandwidth, grams(raw, arm, bandwidth).detach())


def relation(raw, keys, block, arm, bandwidth, context):
    if (context, arm, bandwidth) != (block.context, block.arm, block.bandwidth):
        raise ValueError("Teacher source, relation identity or bandwidth changed")
    if tuple(keys) != block.keys or len(keys) != raw.shape[0]:
        raise ValueError("Teacher/student ordered endpoints differ")
    i, j = torch.triu_indices(len(keys), len(keys), offset=1, device=raw.device)
    return F.smooth_l1_loss(grams(raw, arm, bandwidth)[i,j], block.target.detach()[i,j], beta=CFG["huber_beta"])


def kd_background(logits, teacher_logits, labels):
    temperature = CFG["T"]
    kd = F.kl_div(F.log_softmax(logits / temperature, dim=1),
                  F.softmax(teacher_logits.detach() / temperature, dim=1), reduction="batchmean")
    return (CFG["ce_coefficient"] * F.cross_entropy(logits, labels) +
            CFG["kd_coefficient"] * temperature**2 * kd)


def family(contrast_id, *, independent=False):
    if independent:
        return next(len(c["comparators"]) for c in CFG["contrasts"] if c["id"] == contrast_id)
    return sum(len(c["comparators"]) for c in CFG["contrasts"])


def bounds(candidate_hits, reference_hits, n, m):
    """Paired P1-style simultaneous intervals and decision-only A1 endpoint snapping."""
    from scipy.stats import t
    from statistics import mean, stdev
    if len(candidate_hits) != 8 or len(reference_hits) != 8 or n <= 0 or m < 1:
        raise ValueError("Incomplete registered family")
    if any(type(h) is not int or not 0 <= h <= n for h in (*candidate_hits, *reference_hits)):
        raise ValueError("Require aligned integer accuracy numerators and fixed denominator")
    delta = CFG["delta_accuracy"]
    effects = [(a-b)/n for a,b in zip(candidate_hits,reference_hits)]
    center = mean(effects)
    width = t.ppf(1 - CFG["alpha"] / (2*m), 7) * stdev(effects) / math.sqrt(8)
    lo, hi = center-width, center+width
    eps = 16 * math.ulp(max(1., abs(lo), abs(hi)))
    def snap(x):
        for edge in (-delta, delta):
            if abs(x-edge) <= eps:
                return edge
        return x
    return {"mean": center, "halfwidth": width, "raw": [lo,hi], "snapped": [snap(lo),snap(hi)], "eps": eps}


def replication_choice(scores, denominator):
    if denominator != CFG["mnist_development_groups"]:
        raise ValueError("Incomplete registered discovery evaluation set")
    expected = set(CFG["arms"])
    if set(scores) != expected:
        raise ValueError("Missing development controls")
    seeds = CFG["seeds"]
    if any(set(s) != set(seeds) for s in scores.values()):
        raise ValueError("Missing or unpaired registered seeds")
    eligible = []
    for c in CFG["contrasts"]:
        candidate = [scores[c["candidate"]][s] for s in seeds]
        checks = [bounds(candidate, [scores[ref][s] for s in seeds], denominator,
                         family(c["id"]))["snapped"][0] for ref in c["comparators"]]
        if all(lower > CFG["delta_accuracy"] for lower in checks):
            eligible.append(c["id"])
    return next((c for c in CFG["eligibility_priority"] if c in eligible), None)
