"""One minibatch through the upstream trainer and a MerLin parameter-connectivity check."""
import argparse
import datetime as dt
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

from audit_src002 import CONFIG, FIX, PROTOCOL, SRC, Fixture, load_loss, save, sha, torch, F

from torch.utils.data import DataLoader, TensorDataset


class Model(torch.nn.Module):
    def __init__(self, w, head, trainable):
        super().__init__()
        self.w = torch.nn.Parameter(w.detach().clone(), requires_grad=trainable)
        self.register_buffer("head", head.detach().clone())
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        h = F.softplus(x @ self.w)
        return h @ self.head, h


def trainer_step(train, loss_module, fixture, kd, qk):
    # All three controls share the exact same student initial parameters and examples.
    student = Model(fixture.w, fixture.head, True)
    teacher = Model(fixture.teacher_w, torch.eye(FIX["teacher_width"], FIX["num_classes"],
                                                dtype=fixture.w.dtype), False)
    weights = loss_module.DistillationLoss(kd=kd, dr=0, ar=0, qk=qk, qk_backend="simple")
    calls = []
    weights.register_forward_hook(lambda model, args, output: calls.append(output.detach().item()))
    loader = DataLoader(TensorDataset(fixture.x, fixture.labels), batch_size=FIX["batch_size"])
    cfg = train.TrainConfig(epochs=1, lr=.001, device="cpu", verbose=False, max_batches=1)
    result = train.train_student(student, teacher, loader, loader, cfg, weights)
    return {"teacher_calls":teacher.calls,"loss_calls":len(calls),"loss_values":calls,
            "distill_history":result["history"]["distill"],
            "teacher_grad_none":teacher.w.grad is None,
            "teacher_weights_unchanged":torch.equal(teacher.w,fixture.teacher_w)}, student.w.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_output_dir",type=Path)
    out = parser.parse_args().new_output_dir
    out.mkdir(parents=True, exist_ok=False)
    begin = dt.datetime.now(dt.timezone.utc)
    cput = time.process_time()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source_index = json.loads(Path("workstreams/quantum_extensions/src001_sources.json").read_bytes())["sources"]
    hashes = {r["path"]: r["sha256"] for r in source_index if "sha256" in r}
    for name in ["utils.py","losses.py","train.py"]:
        if sha(SRC/name)!=hashes["merlin/lib/"+name]:
            raise ValueError(f"Pinned {name} differs from the freeze")
    # Load the original modules with relative imports, without the repository's CLI/bootstrap.
    package = types.ModuleType("pinned_qrkd")
    package.__path__=[str(SRC.resolve())]
    sys.modules[package.__name__] = package
    train = importlib.import_module("pinned_qrkd.train")
    losses = importlib.import_module("pinned_qrkd.losses")
    checks = []
    for seed in FIX["seeds"]:
        f = Fixture(seed)
        scratch, w0 = trainer_step(train, losses, f, 0, 0)
        only, wq = trainer_step(train, losses, f, 0, .1)
        active, _ = trainer_step(train, losses, f, .5, .1)
        w = torch.nn.Parameter(f.w.clone())
        s = f.features(w)
        probe = losses.DistillationLoss(kd=0, dr=0, ar=0, qk=1, qk_backend="merlin")
        q = probe(s@f.head, f.teacher_logits, s, f.teacher)
        named = list(probe.named_parameters())
        grads = torch.autograd.grad(q, [w]+[v for _,v in named], allow_unused=True)
        photos = {name: None if g is None else g.norm().item() for (name,_),g in zip(named,grads[1:])}
        checks.append({"seed":seed, "ce_only":scratch, "ce_plus_q_only":only, "ce_plus_kd_plus_q":active,
                       "ce_vs_ce_q_step_delta":(wq-w0).norm().item(),"ce_update_norm":(w0-f.w).norm().item(),
                       "photonic_output_requires_grad":q.requires_grad,"photonic_student_disconnected":grads[0] is None,
                       "photonic_internal_grad_norms":photos,
                       "passes":scratch["loss_calls"]==only["loss_calls"]==only["teacher_calls"]==0
                       and active["loss_calls"]==active["teacher_calls"]==1 and torch.equal(w0,wq)
                       and grads[0] is None and any(v is not None for v in photos.values())})
    end = dt.datetime.now(dt.timezone.utc)
    save(out/"measurements.json", {"protocol":"SRC-002-P1a","phase":"exploratory source-audit follow-up",
         "run_id":out.name,"start_utc":begin.isoformat(),"end_utc":end.isoformat(),
         "cpu_s":time.process_time()-cput,"wall_s":(end-begin).total_seconds(),"pid":os.getpid(),
         "commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         "dirty":subprocess.check_output(["git","status","--porcelain"],text=True).strip(),
         "source_hashes":{name:sha(SRC/name) for name in ["utils.py","losses.py","train.py"]},
         "config_sha256":sha(PROTOCOL),"script_sha256":sha(Path(__file__)),
         "seeds":checks,"all_pass":all(c["passes"] for c in checks)})
    print("Trainer and internal-gradient checks:", [c["passes"] for c in checks])
    if not all(c["passes"] for c in checks):
        raise SystemExit(1)


if __name__=="__main__":
    main()
