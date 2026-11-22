"""Fixed EXT-005 real-feature pilot on a single CPU thread, without final or late data."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from qrkd import dense
from qrkd.cached_teacher_relation import CLASSICAL_TARGET, QUANTUM_TARGET, TargetCache, TargetContext
from qrkd.cached_teacher_relation import cached_rbf_loss, generate_targets, rbf_pairs
from qrkd.feature_bank import TrajectoryBank


ROOT=Path(__file__).resolve().parents[3]
SPEC=dense.KernelSpec(4,2,"fidelity")
CONFIG=ROOT/"configs/experiments/ext005_bank_pilot.json"


def timed(fn):
    start=time.perf_counter_ns()
    value=fn()
    return value,(time.perf_counter_ns()-start)*1e-9


def permute(cache, seed):
    pairs=sorted(cache.entries)
    values=[cache.entries[pair] for pair in pairs]
    random.Random(seed).shuffle(values)
    return TargetCache(cache.context,((a,b,value) for (a,b),value in zip(pairs,values)))


def prepare(bank, cohort, config, output):
    cell=bank.load(cohort,0,purpose="fit" if cohort=="fit" else "validate")
    student,teacher=cell.vectors("flatten_chw_C")
    x=torch.from_numpy(student.copy()).double()
    teacher=torch.from_numpy(teacher.copy()).double().reshape(len(x),32,6).mean(2)
    keys=tuple(cell.keys)
    pairs=torch.from_numpy(cell.pairs.copy()).long()
    occurrences=cell.endpoint_pairs()
    caches, cost={},{}
    for kind in (QUANTUM_TARGET,CLASSICAL_TARGET):
        ctx=TargetContext(config["bank_sha256"],config["teacher_sha256"],cohort,"fixed-unit-scale-v1",
                          "trunk.relu3",config["teacher_preprocess"],kind)
        cache,gen_s=timed(lambda:generate_targets(teacher,keys,occurrences,context=ctx))
        path=output/f"{cohort}-{kind}.json"
        sha,save_s=timed(lambda:cache.save(path))
        loaded,load_s=timed(lambda:TargetCache.load(path,sha256=sha,context=ctx))
        values=loaded.lookup(occurrences,context=ctx,like=x)
        direct_indices=pairs.flip((0,1))
        if kind==QUANTUM_TARGET:
            direct=dense.pair_values(teacher,direct_indices,SPEC).values
        else:
            direct=rbf_pairs(teacher,direct_indices)
        difference=float((direct-values.flip(0)).abs().max())
        assert difference<1e-12
        caches[kind]=loaded
        cost[kind]={"context":asdict(ctx),"generated_distinct_pairs":len(cache.entries),
                    "registered_occurrences":len(occurrences),"generate_seconds":gen_s,"serialize_seconds":save_s,
                    "load_and_verify_seconds":load_s,"file":path.name,"sha256":sha,"file_bytes":path.stat().st_size,
                    "target_range":[float(values.min()),float(values.max())],"target_mean":float(values.mean()),
                    "target_sd":float(values.std()),"max_error_vs_reversed_direct":difference,
                    "payload_value_bytes_only":len(cache.entries)*8}
    caches["permuted"]=permute(caches[QUANTUM_TARGET],config["permute_seed"])
    permuted=caches["permuted"].lookup(occurrences,context=caches["permuted"].context,like=x)
    true=caches[QUANTUM_TARGET].lookup(occurrences,context=caches[QUANTUM_TARGET].context,like=x)
    cost["permuted_changed_occurrences"]=int((permuted!=true).sum())
    return {"x":x,"teacher":teacher,"keys":keys,"pairs":pairs,"semantic_pairs":occurrences,"caches":caches,
            "labels":torch.tensor([r["label"] for r in cell.rows]),"generation":cost}


def chosen_cache(data, arm):
    kind={"classical_target_rbf":CLASSICAL_TARGET, "permuted_quantum_target_rbf":"permuted"}.get(arm,QUANTUM_TARGET)
    return data["caches"][kind]


def relation(z, data, rows, arm):
    pairs=data["pairs"][rows]
    occurrences=[data["semantic_pairs"][i] for i in rows.tolist()]
    cache=chosen_cache(data,arm)
    if arm=="original_qrkd":
        pred=dense.pair_values(z,pairs,SPEC).values
        targets=cache.lookup(occurrences,context=cache.context,like=z)
        return F.huber_loss(pred,targets,delta=1.)
    return cached_rbf_loss(z,data["keys"],occurrences,cache,context=cache.context)


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter=nn.Linear(192,32,dtype=torch.float64)
        self.head=nn.Linear(32,10,dtype=torch.float64)

    def forward(self, x):
        z=torch.tanh(self.adapter(x))
        return self.head(z),z


@torch.no_grad()
def evaluate(model,data,arm):
    logits,z=model(data["x"])
    pred=dense.pair_values(z,data["pairs"],SPEC).values if arm=="original_qrkd" else rbf_pairs(z,data["pairs"])
    quantum=data["caches"][QUANTUM_TARGET]
    true=quantum.lookup(data["semantic_pairs"],context=quantum.context,like=z)
    own=chosen_cache(data,arm)
    target=own.lookup(data["semantic_pairs"],context=own.context,like=z)
    return {"examples":len(z),"correct":int((logits.argmax(1)==data["labels"]).sum()),
            "ce":float(F.cross_entropy(logits,data["labels"])),
            "assigned_target_huber":float(F.huber_loss(pred,target)),
            "assigned_target_mse":float((pred-target).square().mean()),
            "quantum_target_mse":float((pred-true).square().mean())}


def state_hash(model):
    h=hashlib.sha256()
    for key,tensor in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def pilot(arm,seed,fit,validation,items,pairs,c):
    torch.manual_seed(seed)
    model=Probe()
    initial=state_hash(model)
    before={which:evaluate(model,bank,arm) for which,bank in (("fit",fit),("validation",validation))}
    optimizer=torch.optim.Adam(model.parameters(),lr=c["lr"])
    start=time.perf_counter_ns()
    first_relation_norm=None
    for n,(ids,draw) in enumerate(zip(items,pairs)):
        optimizer.zero_grad(set_to_none=True)
        logits,z=model(fit["x"])
        loss=F.cross_entropy(logits[ids],fit["labels"][ids])
        if arm!="task":
            reg=relation(z,fit,draw,arm)
            if n==0:
                first_relation_norm=float(torch.autograd.grad(reg,model.adapter.weight,retain_graph=True)[0].norm())
                assert first_relation_norm>0
            loss=loss+c["lambda"]*reg
        loss.backward()
        optimizer.step()
    duration=(time.perf_counter_ns()-start)*1e-9
    return {"arm":arm,"seed":seed,"init_sha256":initial,"final_sha256":state_hash(model),"before":before,
            "final":{which:evaluate(model,bank,arm) for which,bank in (("fit",fit),("validation",validation))},
            "train_seconds":duration,"first_relation_adapter_grad_norm":first_relation_norm,
            "online_student_fidelity_occurrences":int(pairs.numel()) if arm=="original_qrkd" else 0,
            "online_teacher_fidelity_occurrences":0,
            "training_cache_occurrences":int(pairs.numel()) if arm!="task" else 0}


def microcost(fit, draw, repeats):
    zbase=fit["x"][:,:32].contiguous()
    rows=draw.tolist()
    names=("quantum_target_rbf","original_qrkd")
    measurements={name:[] for name in names}
    for rep in range(repeats+1):
        for name in (names if rep%2==0 else names[::-1]):
            z=zbase.clone().requires_grad_()
            def forward_backward():
                return torch.autograd.grad(relation(z,fit,draw,name),z)[0]
            grad,sec=timed(forward_backward)
            assert torch.isfinite(grad).all()
            if rep:
                measurements[name].append(sec)
    endpoints=[fit["semantic_pairs"][i] for i in rows]
    ctx=fit["caches"][QUANTUM_TARGET].context
    cold=[]
    for _ in range(repeats):
        _,sec=timed(lambda: generate_targets(fit["teacher"],fit["keys"],endpoints,context=ctx))
        cold.append(sec)
    measurements["cold_teacher_quantum_generation"]=cold
    return {"per_repeat_seconds":measurements,"median_seconds":{k:median(v) for k,v in measurements.items()},
            "occurrences":len(rows),"distinct_target_pairs":len({tuple(sorted(p)) for p in endpoints})}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("bank",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    c=json.loads(CONFIG.read_bytes())
    a.output.mkdir()
    bank=TrajectoryBank(a.bank,expected_manifest_sha256=c["bank_sha256"])
    assert bank.manifest["models"]["teacher"]["checkpoint_sha256"]==c["teacher_sha256"]
    fit=prepare(bank,"fit",c,a.output)
    validation=prepare(bank,"validation",c,a.output)
    assert set(fit["keys"]).isdisjoint(validation["keys"])
    items=torch.randint(len(fit["x"]),(c["steps"],c["batch"]),generator=torch.Generator().manual_seed(c["order_seed"]))
    pairs=torch.randint(len(fit["pairs"]),(c["steps"],c["pair_batch"]),generator=torch.Generator().manual_seed(c["pair_seed"]))
    result={
        "method":c["id"],"code_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "tracked_status":subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True),
        "config_sha256":hashlib.sha256(CONFIG.read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
        "torch":str(torch.__version__),"numpy":np.__version__,"python":platform.python_version(),"device":"cpu",
        "bank_id":bank.manifest["run_id"],"bank_sha256":c["bank_sha256"],"cpu_threads":torch.get_num_threads(),
        "steps":c["steps"],"image_draw_sha256":hashlib.sha256(items.numpy().tobytes()).hexdigest(),
        "pair_draw_sha256":hashlib.sha256(pairs.numpy().tobytes()).hexdigest(),
        "qpu_shots":0,"fit_cache":fit["generation"],"validation_cache":validation["generation"],
        "common_upstream_bank_capture_cpu_seconds":bank.manifest["process_cpu_s"],
        "relation_timing":microcost(fit,pairs[0],c["timing_repeats"]),
        "training":[pilot(arm,seed,fit,validation,items,pairs,c) for seed in c["seeds"] for arm in c["arms"]],
    }
    for seed in c["seeds"]:
        assert len({r["init_sha256"] for r in result["training"] if r["seed"]==seed})==1
    for cohort in ("fit","validation"):
        for kind in (QUANTUM_TARGET,CLASSICAL_TARGET):
            meta=result[cohort+"_cache"][kind]
            assert hashlib.sha256((a.output/meta["file"]).read_bytes()).hexdigest()==meta["sha256"]
    with (a.output/"measurements.json").open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
