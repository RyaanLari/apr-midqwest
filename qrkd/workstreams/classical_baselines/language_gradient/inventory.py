"""Inspect only authenticated M1 endpoint checkpoints for parameter and optimizer payloads."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import psutil
import torch

SEEDS = (104729, 104759)
ARMS = (("ordinary_kd", 3), ("trig_r1", 0))
FINGERPRINTS = {
    ("ordinary_kd", 104729): "bc54aad8c7076d67648c0b9a5e06dddf4dcb304ebbcbd54d81d2c8f337a4d8b1",
    ("ordinary_kd", 104759): "6fd8cffda1d896033aa72ea1c709101f1d663a1390b94adbd78ac02fdf7b69e2",
    ("trig_r1", 104729): "7b3b43538d3bd66033761e373404d814604b40639558fd64bdb5d015f681cbef",
    ("trig_r1", 104759): "4014226ddb234a82ead8734b9913cfc9687d56ee9ead3308ed58be7621202d9a",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def slot_path(archive, family, seed):
    slots = dict(ARMS)
    return archive / "trial" / f"trial__development__{family}__s{slots[family]}__{seed}"


def load_slot(archive, family, seed):
    root = slot_path(archive, family, seed)
    path = root / "student.latest.pt"
    observed = sha(path)
    assert observed == FINGERPRINTS[family, seed]
    receipt = read(root / "receipt.json")
    assert receipt["checkpoint_sha256"] == observed and receipt["status"] == "complete"
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert json.dumps(saved["identity"], sort_keys=True) == json.dumps(read(root / "setup.json")["identity"], sort_keys=True)
    assert saved["step"] == receipt["steps"] and saved["owned_tokens"] == receipt["owned_train_tokens"]
    return saved, {"family": family, "seed": seed, "bytes": path.stat().st_size,
                   "checkpoint_path": str(path), "checkpoint_sha256": observed,
                   "receipt_sha256": sha(root / "receipt.json"), "setup_sha256": sha(root / "setup.json"),
                   "final_model_tensor_sha256": receipt["final_model_tensor_sha256"]}


def gradient_paths(value, prefix=()):
    if isinstance(value, torch.Tensor):
        if value.grad is not None:
            yield "/".join(prefix)
    elif isinstance(value, dict):
        for key, child in value.items():
            if str(key) in {"grad", "grads", "gradients", "param_grads"}:
                yield "/".join((*prefix, str(key)))
            yield from gradient_paths(child, (*prefix, str(key)))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from gradient_paths(child, (*prefix, str(index)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    process = psutil.Process()
    process.cpu_affinity([2])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(f"GRAD-LM-01 inventory PID {process.pid}", flush=True)
    rows = []
    for seed in SEEDS:
        for family, _ in ARMS:
            saved, meta = load_slot(args.archive, family, seed)
            opt = saved["optimizer"]
            gradient_slots = list(gradient_paths(saved))
            rows.append({
                **meta, "step": saved["step"], "owned_tokens": saved["owned_tokens"],
                "optimizer_updates_applied": saved["applied_updates"], "checkpoint_fields": sorted(saved),
                "model_state_tensors": len(saved["student"]), "gradient_payload_paths": gradient_slots,
                "seed_schedule_sha256": saved["identity"]["schedule_sha256"],
                "initialization_sha256": saved["identity"]["initialization_sha256"],
                "adamw_param_groups": len(opt["param_groups"]), "adamw_parameter_state_count": len(opt["state"]),
                "adamw_state_tensor_keys": sorted({key for state in opt["state"].values() for key in state}),
                "adamw_step_range": [min(s["step"].item() for s in opt["state"].values()),
                                     max(s["step"].item() for s in opt["state"].values())],
                "tied_input_output_storage": saved["student"]["lm_head.weight"].data_ptr() ==
                saved["student"]["transformer.wte.weight"].data_ptr(),
                "archived_amp_state": saved["scaler"],
            })
            print(f"{family} {seed}: step {saved['step']}, gradients {gradient_slots}, optimizer states "
                  f"{len(opt['state'])}", flush=True)
            del saved, opt
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"phase": "checkpoint inspection", "pid": process.pid, "affinity": process.cpu_affinity(),
                   "platform": platform.platform(), "torch": torch.__version__, "checkpoints": rows},
                  stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
