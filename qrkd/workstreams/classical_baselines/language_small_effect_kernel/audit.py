"""Score-blind native actor, dense row-L2 loss, and conditional Gaussian fit-cache audit."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""

import numpy as np
import torch
from torch.nn import functional as F

from exact_route import bind, OBJECTIVE_SHA, ROUTE_SHA, _load
from conditional_gaussian import angle_difference, pair_values, relation_term

ROOT=Path(__file__).resolve().parents[3]
OWN=ROOT/"workstreams/classical_baselines"
sys.path[:0]=[str(ROOT/"src"),str(OWN/"language_row_l2"),str(OWN/"language_geometry_review")]
from qrkd import comparative_language_train as native
from qrkd.language_training import Window
from smoke_actor import SyntheticLM
from verify import reference as dense_native_reference
from verify_geometry import BATCHES, retrieve as fit_cache

FROZEN="a1625acc68fc09d20ddf7e0909005923c92b69f8"
GPU="5f3d8d31483eb36e3f1487450f6a8ef6c82acb47"
HIST="handoff/language-minilm-v1/l2-r1-pre/"
RESULT_PATH="handoff/language-minilm-v1/peer/w2-l2-r1-gpu/"
EDGES=((0,1),(1,2),(0,1),(2,3))
PAIR=torch.tensor(EDGES,dtype=torch.long)
SIGNED=(.3,-.4,.8,-.6)
WEIGHT=.025
WIRE=np.arange(32)%4


def git(path,rev=GPU):
    return subprocess.check_output(["git","show",f"{rev}:{path}"],cwd=ROOT)


def sha(v):
    return sha256(v).hexdigest()


def mdiff(a,b):
    return float(np.max(abs(np.asarray(a)-np.asarray(b))))


def pool(x):
    return x.reshape(x.shape[0],32,-1).mean(-1)


def history(temp):
    f0=HIST+"runner/objective.py"
    f1=HIST+"gpu/runner/route.py"
    actual={f:git(f) for f in (f0,f1)}
    assert sha(actual[f0])==OBJECTIVE_SHA and sha(actual[f1])==ROUTE_SHA
    for f in (f0,f1):
        (temp/Path(f).name).write_bytes(actual[f])
    gate=git(HIST+"gpu/GATE.json")
    launch=json.loads(git(HIST+"gpu/LAUNCH.json"))
    assert sha(gate)==launch["gate_sha256"]=="6b3d67b534dab1aa69c29999ad4ffe3cfeb37931674587bba93cdf781d3109f5"
    payload=json.loads(gate)
    assert payload["source_sha256"]["objective.py"]==OBJECTIVE_SHA and payload["source_sha256"]["route.py"]==ROUTE_SHA
    dz=git(RESULT_PATH+"fit-attempts.jsonl")
    lines=dz.splitlines()
    a=json.loads(lines[0])
    q=json.loads(git(RESULT_PATH+"calibration-anchors.jsonl").splitlines()[0])
    v=a["values"]
    own=a["owned_targets"]
    assert a["logical_step"]==1 and a["batch_sha256"]==q["roster_sha256"]
    assert own==v["valid_targets"]==q["owned_targets"]==319
    assert v["relation"]["pairs"]==[list(x) for x in EDGES] and q["windows"][0]["relation"]["shared_plan"]["keys"]==v["relation"]["keys"]
    span=[(r["student_hidden_dtype"],r["teacher_hidden_dtype"]) for r in q["windows"]]
    agent=a["observation"]
    assert all(x==("torch.float32","torch.float32") for x in span)
    assert v["optimizer_applied"] and agent["amp_before"]["scale"]==65536
    r0=v["relation"]["raw_losses"]["relation"]
    expected=.5*(v["task_ce_sum"]+v["kd_sum"])/own+WEIGHT*r0
    assert abs(expected-v["objective"])<=1e-6
    out=dict(source={f:{"ref":GPU,"sha256":sha(x),"bytes":len(x)} for f,x in actual.items()},
             gate_sha256=sha(gate),native_fit_journal_sha256=sha(dz),
             first_real_fit=dict(batch_sha256=a["batch_sha256"],owned=own,pairs=v["relation"]["pairs"],
                 task_ce_sum=v["task_ce_sum"],temperature2_KD_T_squared_sum=v["kd_sum"],raw_huber=r0,
                 objective=v["objective"],objective_reconstruction=expected,
                 objective_reconstruction_abs=abs(expected-v["objective"]),source_loss_scale=agent["amp_before"]["scale"],
                 student_and_teacher_hidden_dtype=span))
    return out


class GradientMeter:
    def __init__(self,model):
        self.parameters=tuple(model.parameters())
        self.saved=None

    def zero_grad(self,set_to_none):
        assert set_to_none
        for p in self.parameters:
            p.grad=None

    def observe(self):
        assert self.saved is None and all(p.grad is not None for p in self.parameters)
        self.saved=tuple(p.grad.detach().clone() for p in self.parameters)


class ObservationOnlyScaler:
    def is_enabled(self):
        return False

    def get_scale(self):
        return 1.

    def scale(self,loss):
        return loss

    def step(self,optimizer):
        optimizer.observe()

    def update(self):
        pass


def fixture_windows():
    return (
        Window("synthetic:train:x",0,0,1,(1,6,3,4,9,14,21,0,7)),
        Window("synthetic:train:x",0,4,8,(9,14,21,0,7,1,14,24,3)),
        Window("synthetic:train:y",0,0,2,(2,3,7,4)),
        Window("synthetic:train:z",0,3,6,(5,9,8,9,12,11,7)),
    )


def oracle(student,teacher,windows):
    """Untiled gold/teacher distribution gradients plus independent dense R1 raw pullback."""
    params=tuple(student.parameters())
    ownership=sum(w.end-w.first_target for w in windows)
    base=None
    ce_parts,kd_parts=[],[]
    for index,w in enumerate(windows):
        ids=torch.tensor([w.ids])
        attention=torch.ones_like(ids,dtype=torch.bool)
        s=student.transformer(ids,attention,False,True).last_hidden_state[0]
        with torch.no_grad():
            t=teacher.transformer(ids,attention,False,True).last_hidden_state[0]
        pos=range(w.first_target-w.start-1,len(w.ids)-1)
        if index==0:
            anchors=[1,3,6,7]
            assert all(i in pos for i in anchors)
            a=s[anchors]
            b=t[anchors]
            _,_,relation_scalar,reference_grad=dense_native_reference(a.detach().double().numpy(),b.double().numpy())
            raw_relation_gradient=torch.autograd.grad(
                a,params,torch.tensor(reference_grad,dtype=a.dtype),retain_graph=True)
        sx=student.lm_head(s[list(pos)])
        tx=teacher.lm_head(t[list(pos)])
        targets=ids[0,[k+1 for k in pos]]
        ce=F.cross_entropy(sx,targets,reduction="sum")
        pl=(tx/2).log_softmax(-1)
        kl=4*(pl.exp()*(pl-(sx/2).log_softmax(-1))).sum()
        ce_parts.append(ce.item());kd_parts.append(kl.item())
        a=.5*(ce+kl)/ownership
        base=a if base is None else base+a
    bgrad=torch.autograd.grad(base,params)
    return dict(owned=ownership,ce=math.fsum(ce_parts),kd=math.fsum(kd_parts),base=float(base.detach()),
                weighted_relation=relation_scalar),bgrad,tuple(a+b for a,b in zip(bgrad,raw_relation_gradient,strict=True))


def grad_compare(g,h):
    left,right=[torch.cat([a.reshape(-1).double() for a in v]) for v in (g,h)]
    return dict(max_abs=float((left-right).abs().max()),relative_l2=float((left-right).norm()/right.norm()),
                coordinate_count=left.numel())


def actor_fixture(actor,historical_wrap,objective):
    torch.manual_seed(209837)
    teacher=SyntheticLM(768).eval().requires_grad_(False)
    student=SyntheticLM(384).train()
    windows=fixture_windows()
    original=SimpleNamespace(family="trig_r1",slot=0,temperature=2,beta=.5,relation_coefficient=.025,scale=1.)
    plain=SimpleNamespace(family="ordinary_kd",slot=3,temperature=2,beta=.5,relation_coefficient=0.,scale=1.)
    spec={"n_qubits":4,"logical_rows":4,"microbatch_rows":1,"head_tile_tokens":3}
    losses={"huber_delta":1.,"rkd_distance_weight":1.,"rkd_angle_weight":2.}
    state=[p.detach().clone() for m in (student,teacher) for p in m.parameters()]
    rng=torch.get_rng_state()
    native_semantics=native._semantic_terms
    out={}
    grads={}
    for name,entry,tr in (("historical",historical_wrap,original),("bound_multi_seed",actor,original),("ordinary",native,plain)):
        meter=GradientMeter(student)
        out[name]=entry.train_update(teacher,student,meter,ObservationOnlyScaler(),
                                     windows,0,spec,losses,tr,{})
        assert native._semantic_terms is native_semantics and meter.saved is not None
        grads[name]=meter.saved
    expected,before_weights,with_relation=oracle(student,teacher,windows)
    assert out["historical"]==out["bound_multi_seed"]
    assert all(torch.equal(a,b) for a,b in zip(grads["historical"],grads["bound_multi_seed"],strict=True))
    assert out["ordinary"]["relation"] is None
    recognized=out["bound_multi_seed"]
    for k in ("task_ce_sum","kd_sum","valid_targets"):
        assert recognized[k]==out["ordinary"][k]
    assert recognized["valid_targets"]==expected["owned"]==19
    assert recognized["relation"]["pairs"]==list(EDGES) and len(recognized["relation"]["keys"])==4
    assert math.isclose(recognized["task_ce_sum"],expected["ce"],rel_tol=4e-7,abs_tol=2e-6)
    assert math.isclose(recognized["kd_sum"],expected["kd"],rel_tol=4e-7,abs_tol=2e-6)
    assert math.isclose(recognized["objective"],expected["base"]+expected["weighted_relation"],rel_tol=4e-7,abs_tol=2e-6)
    report={k:grad_compare(grads[k],b) for k,b in (("bound_multi_seed",with_relation),("ordinary",before_weights))}
    assert max(r["relative_l2"] for r in report.values())<=8e-7
    assert all(torch.equal(a,b) for a,b in zip(state,(q for m in (student,teacher) for q in m.parameters()),strict=True))
    assert all(p.grad is None for p in teacher.parameters()) and torch.equal(rng,torch.get_rng_state())
    return dict(scope="synthetic zero-step 384/768 actors, native optimizer entry intercepted by a read-only meter",
                historical_vs_bound_same_bit_raw_losses_and_native_step_observation=True,
                historical_vs_bound_same_bit_all_student_gradients=True,
                base_terms_exact_vs_ordinary=True,ordinary=out["ordinary"],historical_row_l2=out["historical"],
                independently_untiled_oracle=expected,parameter_gradient_vs_dense_oracle=report,updates=0)


def gaussian_reference(s,t,weights=None):
    def features(x):
        b=x.reshape(len(x),32,-1).mean(-1)
        denom=np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)
        z=b/denom
        a=z.reshape(len(x),8,4).sum(1)
        d=np.array([a[i]-a[j] for i,j in EDGES])
        k=np.exp(-np.sum(d*d,axis=1)/4)
        return z,denom,d,k
    z,den,d,k=features(s)
    target=features(t)[3]
    diff=k-target
    seed=WEIGHT*diff/len(EDGES) if weights is None else np.asarray(weights)
    d_a=np.zeros((len(s),4))
    for (i,j),dz in zip(EDGES,seed[:,None]*(-.5*d*k[:,None]),strict=True):
        d_a[i]+=dz
        d_a[j]-=dz
    d_z=d_a[:,WIRE]
    d_b=(d_z-np.where(den>1e-12, np.sum(d_z*z,axis=1,keepdims=True)*z,0.))/den
    step=s.shape[-1]//32
    return k,target,WEIGHT*.5*np.mean(diff**2),np.repeat(d_b/step,step,axis=1)


def normalized_routes(s,t,objective):
    a=s.clone().requires_grad_(True)
    b=t.clone().requires_grad_(True)
    sp,tp=pool(a),pool(b)
    out={}
    gradients={}
    stats={}
    for method in ("exact","foil"):
        if method=="exact":
            values=lambda h:objective.ordered_values(h,PAIR,native.baselines)
            aux=objective.relation_term(sp,tp,PAIR,PAIR,native.baselines)
            oracle=dense_native_reference
        else:
            values=lambda h:pair_values(h,PAIR,objective)
            aux=relation_term(sp,tp,PAIR,PAIR,objective,native.baselines)
            oracle=gaussian_reference
        candidate=values(sp)
        fixed=values(tp.detach())
        live,teacher=torch.autograd.grad(WEIGHT*aux,(a,b),allow_unused=True,retain_graph=True)
        w=torch.tensor(SIGNED,dtype=a.dtype)
        raw_signed=torch.autograd.grad(candidate@w,a,retain_graph=True)[0]
        assert teacher is None and not fixed.requires_grad and torch.isfinite(live).all()
        assert candidate[0]==candidate[2] and fixed[0]==fixed[2]
        expected=oracle(s.double().numpy(),t.double().numpy())
        if method=="foil":
            sg=oracle(s.double().numpy(),t.double().numpy(),weights=w.double().numpy())[3]
        else:
            sg=oracle(s.double().numpy(),t.double().numpy(),seed=w.double().numpy())[3]
        diag=dict(score_error=max(mdiff(expected[0],candidate.detach()),mdiff(expected[1],fixed)),
                  weighted_scalar_error=abs(expected[2]-WEIGHT*aux.detach().item()),
                  weighted_full_raw_gradient_error=mdiff(expected[3],live),signed_raw_gradient_error=mdiff(sg,raw_signed))
        tol=1e-11 if s.dtype==torch.float64 else 3e-6
        grad_tol=1e-11 if s.dtype==torch.float64 else 3e-7
        assert diag["score_error"]<=tol and max(diag["weighted_full_raw_gradient_error"],diag["signed_raw_gradient_error"])<=grad_tol
        out[method]=dict(student_scores=candidate.detach().tolist(),teacher_scores=fixed.tolist(),
                         weighted_huber=WEIGHT*aux.detach().item(),parity=diag,teacher_gradient_absent=True)
        gradients[method]=(live,raw_signed)
    for k,gg in enumerate(("weighted_huber","signed_score")):
        u,v=(gradients[m][k].detach().double().flatten() for m in ("exact","foil"))
        stats[gg]=dict(exact_norm=u.norm().item(),foil_norm=v.norm().item(),
                       relative_difference=(u-v).norm().item()/u.norm().item(),
                       cosine=(u@v/(u.norm()*v.norm())).item())
    scope={}
    for role,h in (("student",sp),("teacher",tp)):
        d=angle_difference(h,PAIR,objective).detach().abs().amax(dim=1)
        gap=np.array(out["foil"][role+"_scores"])-np.array(out["exact"][role+"_scores"])
        scope[role]=dict(max_abs_wire_difference=d.tolist(),occurrences_small=int((d<=.5).sum().item()),
                         occurrences_outside_pi=int((d>=math.pi).sum().item()),
                         foil_minus_exact_score=gap.tolist(),max_abs_score_gap=float(np.max(abs(gap))))
    return dict(routes=out,raw_gradient_comparison=stats,scope=scope)


def run(temp):
    recorded=history(temp)
    bound,objective,source=bind(native,temp/"objective.py",temp/"route.py")
    actual=_load(temp/"route.py",ROUTE_SHA,"direct_signed_route")
    same=actual.native_with_row_l2(native,objective)
    fixture=actor_fixture(bound,same,objective)
    try:
        bind(native,temp/"objective.py",temp/"objective.py")
    except ValueError:
        source["cross_bound_mutated_route_rejected"]=True
    else:
        raise AssertionError("Nonhistorical source unexpectedly accepted")
    rows,hashes,keys,cache=fit_cache()
    records=[]
    for i in BATCHES:
        student,teacher=f"{i}/student",f"{i}/teacher"
        assert keys[student]==keys[teacher]
        s,t=torch.from_numpy(rows[student]),torch.from_numpy(rows[teacher])
        records.append(dict(window=i,semantic_keys=keys[student],student_hidden_sha256=hashes[student],
                            teacher_hidden_sha256=hashes[teacher],fp64=normalized_routes(s,t,objective),
                            fp32=normalized_routes(s.float(),t.float(),objective)))
    return dict(protocol=FROZEN,historical_4070_binding=recorded,bound_source=source,synthetic_native_fixture=fixture,
                fit_only_cache=cache,retained_feature_foil_comparison=records,foil_condition="independent favorable small-effect result and separate budget",
                torch=torch.__version__,numpy=np.__version__,model_state_loads=0,applied_updates=0,
                development_score_or_label_accesses=0,cuda_initialized=torch.cuda.is_initialized())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with TemporaryDirectory(prefix="row-l2-transport-",dir=args.output.resolve().parent) as d:
        result=run(Path(d))
    assert not result["cuda_initialized"]
    with args.output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Exact historical native route, unaltered base, read-only toy full gradients and fit-only foil checks passed.")
