"""Verify FP32 normal/subnormal support at the two predeclared utility anchors."""

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
from time import perf_counter

from replay import SEEDS, compute, git, load_slot, make_student, model_digest, psutil, setup, sha, torch, write


def describe(tensors):
    tiny = torch.finfo(torch.float32).tiny
    nonzero, nsub, count = 0, 0, 0
    minimum = None
    squares = []
    for tensor in tensors:
        if tensor is None:
            continue
        x = tensor.abs()
        count += x.numel()
        live = x.ne(0)
        nonzero += int(torch.count_nonzero(live))
        nsub += int(torch.count_nonzero(live & (x < tiny)))
        if torch.any(live):
            value = x[live].min().item()
            minimum = value if minimum is None else min(minimum, value)
        squares.append(torch.linalg.vector_norm(tensor, dtype=torch.float64).item()**2)
    return {"numel": count, "exact_zero": count-nonzero,
            "subnormal_nonzero_coordinates": nsub, "min_abs_nonzero": minimum,
            "l2_norm": math.sqrt(math.fsum(squares)), "fp32_normal_minimum": tiny}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "ledger", "teacher_model", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    process = psutil.Process()
    process.cpu_affinity([2])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    print(f"GRAD-LM-01 FP32 precision audit PID {process.pid}", flush=True)
    started = datetime.now(timezone.utc).isoformat()
    begin = perf_counter()
    reg, teacher, schedules, identity = setup(args.archive, args.ledger, args.teacher_model)
    rows = []
    for seed in SEEDS:
        saved, info = load_slot(args.archive, "ordinary_kd", seed)
        model = make_student(saved["identity"], seed, reg, saved)
        assert model_digest(model) == info["final_model_tensor_sha256"]
        batch = schedules[seed][0][0]
        base, relation, costs = compute(model, teacher, batch, reg)
        base_info, relation_info = describe(base), describe(relation)
        assert base_info["numel"] == relation_info["numel"] == 30339456
        rows.append({"seed": seed, "batch": 1, "owned_targets": costs["owned_targets"],
                     "checkpoint": info, "base": base_info, "weighted_relation": relation_info})
        print(f"{seed}: base subnormals={base_info['subnormal_nonzero_coordinates']}; "
              f"relation subnormals={relation_info['subnormal_nonzero_coordinates']}", flush=True)
        del model, saved, base, relation
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, {"pid": process.pid, "affinity": process.cpu_affinity(), "input": identity,
                        "started_utc": started, "source_commit": git("rev-parse", "HEAD").decode().strip(),
                        "torch": torch.__version__, "wall_s": perf_counter()-begin, "anchors": rows})


if __name__ == "__main__":
    main()
