"""Exercise the frozen fitting-only donor API and materialize its observed identifier roster."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

from target_bank import EXPECTED_PLAN_SHA, TargetBank, build_rows, make_plan, pack


HERE = Path(__file__).resolve().parent
WITNESS = HERE.parent/"language_warm_suffix"/"full-suffix.json"


def emit(path, value):
    with path.open("xb") as f:
        f.write((json.dumps(value,ensure_ascii=False,indent=2)+"\n").encode("utf8"))


def rejected(f):
    try:
        f()
    except ValueError:
        return True
    raise AssertionError("Expected rejection")


def main():
    import torch
    import torch.nn.functional as F
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan",type=Path)
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan=make_plan(WITNESS)
    assert plan["plan_sha256"]==EXPECTED_PLAN_SHA
    if args.plan:
        emit(args.plan,plan)
    rows=plan["rows"]
    live=[r for r in rows if r["pair_occurrences"]]
    by={r["step"]:r for r in rows}
    donors={r["step"]:r["donor_step"] for r in live}
    # Traverse the physical permutation rather than relying on aggregate counts.
    walk=[]; step=128
    while step not in walk:
        walk.append(step); step=donors[step]
    assert len(walk)==126 and step==128
    fit={}
    for r in rows:
        t=r["step"]
        val=[t/512, ((7*t)%511)/512, t/512, ((3*t)%511)/512] if r["pair_occurrences"] else []
        fit[t]=torch.tensor(val,dtype=torch.float32)
    rng=torch.get_rng_state().clone()
    bank=TargetBank.from_ordered(plan,fit)
    receipt=bank.receipt()
    assert receipt["vector_marginals_equal"] and receipt["edge_role_marginals_equal"] and receipt["changed_vectors"]==126
    signed=[]; norm=[]
    for r in rows:
        step=r["step"]
        edges=r["pair_indices"]
        p=torch.tensor([.22,.47,.81],requires_grad=True)
        teacher=fit[r["donor_step"]].clone() if edges else torch.empty(0)
        q=p[[0,1,0,2]] if edges else p[:0]
        new=bank.lookup(step,r["batch_sha256"],r["relation_sha256"],like=q)
        assert torch.equal(new,teacher) and not new.requires_grad and new.grad_fn is None
        base=(p*p).sum()  # distinct ordinary differentiable path, unchanged by assignment
        loss=base+4*F.huber_loss(q,new,delta=1.) if edges else base
        obs=torch.autograd.grad(loss,p)[0]
        want=2*p.detach()
        if edges:
            want += torch.stack([2*(p[0]-teacher[0]),p[1]-teacher[1],p[2]-teacher[3]]).detach()
        signed.append(float((obs-want).abs().max()))
        norm.append(float(obs.norm()))
        if edges:
            new.zero_()
            again=bank.lookup(step,r["batch_sha256"],r["relation_sha256"],like=q)
            assert torch.equal(again,teacher)
    assert max(signed)<2e-7 and min(norm)>0 and torch.equal(torch.get_rng_state(),rng)
    # Mutation of caller-owned source tensors, nested receipt metadata or source plan never changes the bank.
    cloned=fit[donors[128]].clone()
    fit[donors[128]].zero_()
    receipt["rows"][0]["displaced_values"][0]=42
    rec2=bank.receipt()
    assert rec2["rows"][0]["displaced_values"]==cloned.tolist()
    fit[donors[128]]=cloned
    bad=deepcopy(plan);bad["rows"][0]["donor_step"]=128
    r=rows[0]
    rejected_controls={
        "changed_plan":rejected(lambda:TargetBank.from_ordered(bad,fit)),
        "missing_source":rejected(lambda:TargetBank.from_ordered(plan,{s:t for s,t in fit.items() if s!=129})),
        "attached_teacher":rejected(lambda:TargetBank.from_ordered(plan,{**fit,128:fit[128].clone().requires_grad_()})),
        "changed_duplicate":rejected(lambda:TargetBank.from_ordered(plan,{**fit,128:torch.tensor([0.,.2,.1,.3])})),
        "nonfinite":rejected(lambda:TargetBank.from_ordered(plan,{**fit,128:torch.tensor([0.,float("nan"),0.,.3])})),
        "non_native_precision":rejected(lambda:TargetBank.from_ordered(plan,{**fit,128:fit[128].double()})),
        "nonempty_at_empty_step":rejected(lambda:TargetBank.from_ordered(plan,{**fit,164:torch.ones(1)})),
        "all_vectors_identical":rejected(lambda:TargetBank.from_ordered(plan,{s:torch.zeros_like(t) for s,t in fit.items()})),
        "off_tape":rejected(lambda:bank.lookup(127,r["batch_sha256"],r["relation_sha256"],like=fit[128])),
        "other_batch":rejected(lambda:bank.lookup(128,rows[1]["batch_sha256"],r["relation_sha256"],like=fit[128])),
        "other_semantics":rejected(lambda:bank.lookup(128,r["batch_sha256"],rows[1]["relation_sha256"],like=fit[128])),
        "wrong_live_shape":rejected(lambda:bank.lookup(128,r["batch_sha256"],r["relation_sha256"],like=fit[128][:2])),
        "singleton_layout":rejected(lambda:build_rows(json.loads(WITNESS.read_bytes())["rows"][:1]))}
    # Real coincident values in a subset must be retained as directed, without searching for a new map.
    fit[donors[128]]=fit[128].clone()
    coincident=TargetBank.from_ordered(plan,fit).receipt()
    assert coincident["changed_vectors"]==125 and coincident["rows"][0]["aligned_values"]==coincident["rows"][0]["displaced_values"]
    result={"scope":"real fitting IDs, artificial FP32 teacher and student values","plan_sha256":plan["plan_sha256"],
            "plan_file_sha256":sha256(args.plan.read_bytes()).hexdigest() if args.plan else None,
            "active":len(live),"empty":[r["step"] for r in rows if not r["pair_occurrences"]],
            "cycle_length":len(walk),"cross_article":rec2["cross_article"],"article_count":len({r["article_id"] for r in live}),
            "pair_occurrences":sum(r["pair_occurrences"] for r in rows),"first_four_donor_steps":[r["donor_step"] for r in rows[:4]],
            "max_synthetic_student_vjp_error":max(signed),"detached_targets":True,"preserves_live_RNG":True,
            "returned_copy_isolation":True,"subset_coincident_targets_retained":True,"rejected":rejected_controls,
            "torch":torch.__version__,"compute_threads":torch.get_num_threads(),"cuda_initialized":torch.cuda.is_initialized(),
            "real_model_forwards":0,"real_student_updates":0,"endpoint_reads":0}
    if args.output:
        emit(args.output,result)
    print(json.dumps(result))


if __name__=="__main__":
    main()
