"""Immutable configuration and schedule design for comparative development jobs."""

from dataclasses import asdict, dataclass
import hashlib
import json
import random


KD = "ordinary_kd"
TASK = "task_only"
RKD = "rkd_distance_angle"
R1 = "dense_fidelity_r1"


@dataclass(frozen=True)
class Trial:
    phase: str
    group: str
    family: str
    slot: int
    seed: int
    temperature: float
    beta: float
    relation_coefficient: float
    scale: float

    @property
    def id(self):
        return f"{self.phase}__{self.group}__{self.family}__s{self.slot}__{self.seed}"


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                     sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def seed_for(study, seed, stream, epoch=0) -> int:
    return int(digest([study, seed, stream, epoch])[:16], 16)


def epoch_order(ids, study, seed, stream, epoch):
    requested = list(sorted(ids))
    random.Random(seed_for(study, seed, stream, epoch)).shuffle(requested)
    return requested


def training_batches(ids, *, study, seed, batch_size, steps):
    if batch_size < 1 or len(ids) < batch_size or len(ids) != len(set(ids)):
        raise ValueError("Need distinct eligible records and at least one full batch")
    out = []
    epoch = 0
    while len(out) < steps:
        current = epoch_order(ids, study, seed, "batch-order", epoch)
        for begin in range(0, len(current) - batch_size + 1, batch_size):
            out.append((epoch, current[begin:begin + batch_size]))
            if len(out) == steps:
                break
        epoch += 1
    return out


def resolve_trial(policy, phase, group, family, slot, seed):
    if family == KD:
        value = policy["kd_configs"][slot]
        return Trial(phase, group, family, slot, seed, value["T"], value["kd"], 0, 1)
    if family in (TASK, RKD):
        return Trial(phase, group, family, slot, seed, 2, 0 if family == TASK else 0.5, 0, 1)
    value = policy["relation_configs"][slot]
    return Trial(phase, group, family, slot, seed, 2, 0.5, value["lambda"], value["scale"])


def registered_queue(design, phase):
    policy = design["trial_policy"]
    seeds = design["development_seeds"]
    families = [*policy["generic_families"], *policy["quantum_families"]]
    plan = []

    def add(group, arms):
        for seed in seeds:
            for family, slot in arms:
                plan.append(resolve_trial(policy, phase, group[family] if isinstance(group, dict) else group,
                                          family, slot, seed))

    if phase == "trial":
        for slot in range(6):
            add("development", [(KD, slot), (R1, slot)])
        for slot in policy["portfolio"]["slots"]:
            add("development", [(x, slot) for x in ("linear", "trig_r1", "first_wire_hs_r1")])
        used = {(item.family, item.slot) for item in plan}
        for family in families:
            for slot in range(6):
                if (family, slot) not in used:
                    add("development", [(family, slot)])
        add("development", [(TASK, 0), (RKD, 0)])
    elif phase == "compute":
        for slot in policy["compute"]["order"]:
            add({KD: "C01-KD", R1: "C01-R1"}, [(KD, slot), (R1, slot)])
        classic = [(family, slot) for family in ("linear", "trig_r1") for slot in policy["portfolio"]["slots"]]
        quantum = [(family, slot) for family in (R1, "first_wire_hs_r1") for slot in policy["portfolio"]["slots"]]
        for slot in policy["compute"]["order"]:
            add({classic[slot][0]: "C02-classical", quantum[slot][0]: "C02-quantum"},
                [classic[slot], quantum[slot]])
    else:
        raise ValueError("Only prospective development phases trial and compute are supported")
    if len({item.id for item in plan}) != len(plan):
        raise ValueError("Queue aliases two experimental slots")
    return plan


def queue_record(design):
    result = {
        phase: [{"job_id": trial.id, **asdict(trial)} for trial in registered_queue(design, phase)]
        for phase in ("trial", "compute")
    }
    return {"design_sha256": digest(design), "queues_sha256": digest(result), **result}
