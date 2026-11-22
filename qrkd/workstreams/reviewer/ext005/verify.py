"""Independent S02 cache validation, training and cost reconstruction on real frozen-bank rows."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import numpy as np
import torch
from torch import nn

REF = "a6d05fed8c4087e41fb86d0c8ae20d0ca23bb933"
Q = "S02_dense_fidelity_4w_r2"
R = "rbf_mean_squared_difference_v1"


def hashbytes(data):
    return hashlib.sha256(data).hexdigest()


def quantum(z, pairs):
    """Endpoint overlap after one staircase and a second local layer, expressed in all bitstrings."""
    used, p = torch.unique(pairs, return_inverse=True)
    x = z[used]
    theta = x.reshape(len(x), -1, 4).sum(1)/2
    c, s = torch.cos(theta), torch.sin(theta)
    basis = torch.arange(16)
    bits = (basis[:,None] >> torch.arange(3,-1,-1)) & 1
    initial = torch.where(bits[None,:,:].bool(),s[:,None,:],c[:,None,:]).prod(-1)
    permuted = initial[:, basis ^ (basis >> 1)]
    amp = torch.ones((len(x),16,16),dtype=z.dtype)
    for q in range(4):
        dst, src = bits[:,None,q], bits[None,:,q]
        scale = torch.where(dst==src, c[:,q,None,None], torch.where(dst>src,s[:,q,None,None],-s[:,q,None,None]))
        amp = amp * scale
    after = (amp*permuted[:,None,:]).sum(-1)
    return (after[p[:,0]]*after[p[:,1]]).sum(1).square()


def rbf(z, pairs):
    return (-(z[pairs[:,0]]-z[pairs[:,1]]).square().mean(1)).exp()


def main(store):
    torch.set_num_threads(1)
    folder = store/"EXT-005-V1-20261122"
    bank = store/"BANK-001-B1-MNIST-20261122"
    read = lambda p: json.loads(p.read_bytes())
    experiment = read(folder/"measurements.json")
    config = json.loads(subprocess.check_output(["git","show",REF+":configs/experiments/ext005_bank_pilot.json"]))
    evidence = json.loads(subprocess.check_output(["git","show",REF+":research/evidence/EXT-005-V1.json"]))
    for row in evidence["artifacts"]:
        p = folder/Path(row["path"]).name
        assert (hashbytes(p.read_bytes()),p.stat().st_size) == (row["sha256"],row["bytes"])
    assert hashbytes((bank/"manifest.json").read_bytes()) == config["bank_sha256"]
    assert read(bank/"manifest.json")["models"]["teacher"]["checkpoint_sha256"] == config["teacher_sha256"]
    checks, data = {},{}
    for cohort in ("fit","validation"):
        rows = read(bank/(cohort+".rows.json"))
        keys = [r["key"] for r in rows]
        labels = torch.tensor([r["label"] for r in rows],dtype=torch.long)
        x = np.load(bank/(cohort+".student_000.npz"))
        t = np.load(bank/(cohort+".teacher.npz"))
        assert list(x["keys"]) == keys == list(t["keys"])
        x = torch.tensor(x["values"],dtype=torch.float64).flatten(1)
        teacher = torch.tensor(t["values"],dtype=torch.float64).reshape(len(x),32,6).mean(2)
        pairs = torch.tensor(np.load(bank/(cohort+".pairs.npy")),dtype=torch.long)
        stored = {}
        for kind, f in ((R,rbf),(Q,quantum)):
            obj = read(folder/(cohort+"-"+kind+".json"))
            assert obj["context"] == experiment[cohort+"_cache"][kind]["context"]
            assert obj["context"]["kernel"] == kind and obj["context"]["cohort"] == cohort
            by_id = {(a,b):value for a,b,value in obj["targets"]}
            assert len(obj["targets"]) == len(by_id) == len(pairs)
            ordered = [tuple(sorted((keys[i],keys[j]))) for i,j in pairs.tolist()]
            cache_values = torch.tensor([by_id[k] for k in ordered],dtype=torch.float64)
            computed = f(teacher,pairs)
            maximum = float((computed-cache_values).abs().max())
            checks[cohort+"_"+kind+"_max"] = maximum
            assert maximum < 1e-13
            stored[kind] = computed.detach()
            if kind == Q:
                ordered_values = [by_id[k] for k in sorted(by_id)]
                random.Random(config["permute_seed"]).shuffle(ordered_values)
                permuted = dict(zip(sorted(by_id),ordered_values))
                stored["perm"] = torch.tensor([permuted[k] for k in ordered],dtype=torch.float64)
                assert int((stored["perm"]!=cache_values).sum()) == experiment[cohort+"_cache"]["permuted_changed_occurrences"]
        data[cohort] = (keys,x,labels,pairs,stored)
    assert set(data["fit"][0]).isdisjoint(data["validation"][0])
    _, x,y,p,targets = data["fit"]
    _, v,vy,vp,vt = data["validation"]
    gen = lambda seed: torch.Generator().manual_seed(seed)
    items = torch.randint(len(x),(64,32),generator=gen(config["order_seed"]))
    draws = torch.randint(len(p),(64,32),generator=gen(config["pair_seed"]))
    for ar,key in ((items,"image_draw_sha256"),(draws,"pair_draw_sha256")):
        assert hashbytes(ar.numpy().tobytes()) == experiment[key]
    hit, diffs = {}, []
    for row in experiment["training"]:
        arm, seed = row["arm"],row["seed"]
        chosen = {"permuted_quantum_target_rbf":"perm","classical_target_rbf":R}.get(arm,Q)
        torch.manual_seed(seed)
        layer = nn.Linear(192,32,dtype=torch.float64)
        head = nn.Linear(32,10,dtype=torch.float64)
        opt = torch.optim.Adam([*layer.parameters(),*head.parameters()],lr=config["lr"])
        for n,(images,indices) in enumerate(zip(items,draws)):
            opt.zero_grad()
            z = layer(x).tanh()
            pred = head(z[images])
            loss = nn.functional.cross_entropy(pred,y[images])
            if arm != "task":
                picked = p[indices]
                prob = quantum(z,picked) if arm == "original_qrkd" else rbf(z,picked)
                residual = prob - targets[chosen][indices]
                relation = .5 * residual.square().mean()
                if n == 0:
                    grad = torch.autograd.grad(relation,layer.weight,retain_graph=True)[0]
                    diffs.append(abs(float(grad.norm())-row["first_relation_adapter_grad_norm"]))
                    if arm == "quantum_target_rbf":
                        # Huber is quadratic here. Independently accumulate signed occurrences on the native probe weight.
                        za,zb = z[picked[:,0]],z[picked[:,1]]
                        endpoint = (-2/(len(indices)*32))*residual.detach()[:,None]*prob.detach()[:,None]*(za-zb).detach()
                        da = endpoint*(1-za.detach().square())
                        db = -endpoint*(1-zb.detach().square())
                        wg = da.T@x[picked[:,0]] + db.T@x[picked[:,1]]
                        diffs.append(float((wg-grad).abs().max()))
                loss = loss + config["lambda"]*relation
            loss.backward()
            opt.step()
        with torch.no_grad():
            valz = layer(v).tanh()
            logits = head(valz)
            correct = int((logits.argmax(1)==vy).sum())
            hit.setdefault(arm,[]).append(correct)
            assert correct == row["final"]["validation"]["correct"]
            ce = float(nn.functional.cross_entropy(logits,vy))
            mse = float(((quantum(valz,vp) if arm=="original_qrkd" else rbf(valz,vp))-vt[Q]).square().mean())
            diffs.extend((abs(ce-row["final"]["validation"]["ce"]),abs(mse-row["final"]["validation"]["quantum_target_mse"])))
            assert row["training_cache_occurrences"] == (0 if arm=="task" else 2048)
            assert row["online_teacher_fidelity_occurrences"] == 0
            assert row["online_student_fidelity_occurrences"] == (2048 if arm=="original_qrkd" else 0)
    assert len(experiment["training"]) == 15 and max(diffs)<1e-10
    assert hit["quantum_target_rbf"]==hit["classical_target_rbf"]==hit["permuted_quantum_target_rbf"]
    timings = experiment["relation_timing"]
    return {"cache_max_errors":checks,"paired_validation_hits":hit,"training_updates_replayed":15*64,
            "max_loss_or_gradient_discrepancy":max(diffs),"student_fidelity_calls_per_arm_seed":[0,0,0,2048,0],
            "qpu_shots":experiment["qpu_shots"],"archived_relation_timing_medians":timings["median_seconds"],
            "native_probe_weight_derivative_independently_checked_seeds":3,
            "shared_fit_pairs_and_eval_pairs":[len(p),len(vp)],"full_fit_target_scalar_bytes":len(p)*8}


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])),indent=2))
