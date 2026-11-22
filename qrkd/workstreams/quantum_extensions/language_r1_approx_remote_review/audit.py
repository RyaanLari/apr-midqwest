"""Rebuild enrollment, exact values and both full raw-input cotangents from the public fit receipts."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import unicodedata

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[key]="1"
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"language_efficiency_cost"))
sys.path.insert(0,str(HERE.parent/"language_r1_approx_review"))
import account
import review
import numpy as np
from tokenizers import Tokenizer

C="746cf41b54680c4d3b9e82bd2f9d8afdcd6f1d7d"
P="handoff/language-minilm-v1/peer/fit-only-alternative/"
SCHEDULE=(10,31,52,73,94,115)


def item(name):
    return json.loads(account.blob(C,P+name))


def enroll(canonical,reg,e):
    art=canonical/"artifacts"
    data=account.checked(art/"proto001-wikitext-articles-v2/wikitext2.train.jsonl",e["fit_file_sha256"])
    tok=Tokenizer.from_str(account.checked(art/"spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json",
                                           e["tokenizer_file_sha256"]).decode())
    docs={}
    for line in data.splitlines():
        row=json.loads(line)
        t=unicodedata.normalize("NFC", row["text"].replace("\r\n","\n").replace("\r","\n"))
        assert row["split"]=="train" and row["document_id"] not in docs
        docs[row["document_id"]]=tok.encode(t,add_special_tokens=False).ids
    s,t=[account.plan(docs,reg,seed) for seed in (104729,104759)]
    assert (account.digest(s),account.digest(t))==(e["fit_tape_sha256"],e["other_seed_fit_tape_sha256"])
    before=json.loads((HERE.parent/"language_r1_approx_review"/"numeric.json").read_bytes())
    old={x["semantic_window"].split("/")[1] for x in before["cases"].values()}
    assert old=={s[0][0]["document_id"],t[0][0]["document_id"]}==set(e["excluded_first_documents"])
    used=set(old)
    r=[]
    for initial,pin in zip(SCHEDULE,e["batches"],strict=True):
        skips=[]
        for j in range(initial,len(s)):
            b=s[j]
            relation=account.relation(b,docs)
            doc=b[0]["document_id"]
            if doc not in used and len(relation["keys"])==4:
                break
            skips.append([j,doc])
        else: raise ValueError("Enrollment exhausted")
        assert pin["target_zero_based"]==initial and pin["actual_zero_based"]==j and b==pin["full_B4"]
        assert pin["keys"]==relation["keys"] and pin["relative_pair_order"]==relation["pairs"]
        local=[k["offset"]-b[0]["start"] for k in relation["keys"]]
        assert local==pin["positions_row0"] and len(set(local))==4
        ids,am,owned=[],[],[]
        length=max(w["end"]-w["start"] for w in b)
        for w in b:
            seq=docs[w["document_id"]][w["start"]:w["end"]]
            ids.append(seq+[50256]*(length-len(seq)))
            am.append([i<len(seq) for i in range(length)])
            owned.append([w["first_owned"]<=w["start"]+i+1<w["end"] for i in range(length-1)])
        assert account.digest(dict(ids=ids,attention=am,owned=owned))==pin["ids_attention_owned_sha256"]
        assert [len(b),length]==pin["batch_shape"] and sum(map(sum,owned))==pin["full_owned_count"]
        assert all(owned[0][i] for i in local)
        used.add(doc)
        r.append(dict(target=initial,actual=j,skipped=skips,document=doc,active_positions=local,
                      old_doc_overlap_any_B4=sorted(old&{w["document_id"] for w in b})))
    return dict(old=sorted(old),selected=r,unique_selected_first_docs=len(used-old),shared_training_source=len(docs))


def assert_close(a,b,absolute=2e-13,relative=1e-9):
    assert np.allclose(a,b,rtol=relative,atol=absolute),(a,b)


def values(d,mode):
    if mode=="r1":
        # One-qubit ket overlap at each signed separation, squared and multiplied.
        return np.prod(np.cos(d/2),axis=-1)**2
    return np.exp(-np.sum(d*d,axis=-1)/4)


def gradients(d,method):
    # Independent complex-step gradients of the score with respect to each of four angle differences.
    result=[]
    for q in range(4):
        perturbed=d.astype(complex)
        perturbed[:,q]+=1e-20j
        result.append(values(perturbed,method).imag/1e-20)
    return np.stack(result,axis=1)


def vjp_full(d,mode,w,locations):
    # Fixed native adapter linear pullback on the full four-window hidden. Teacher constant.
    jac=gradients(d,mode)
    g=np.zeros((4,128,384))
    for e,(i,j) in enumerate(review.EDGES):
        contribution=(jac[e]*w[e])@review.adapter(384).T
        g[0,locations[i]]+=contribution
        g[0,locations[j]]-=contribution
    return g


def stats(a,b,direction):
    x,y=a.ravel(),b.ravel()
    delta=y-x
    na,nb=np.linalg.norm(x),np.linalg.norm(y)
    dot=x@y
    cos=np.clip(dot/(na*nb),-1.,1.)
    return dict(reference_l2=na,candidate_l2=nb,signed_dot=dot,difference_l2=np.linalg.norm(delta),
                difference_max_abs=max(abs(delta)),relative_difference_l2=np.linalg.norm(delta)/na,
                candidate_reference_norm_ratio=nb/na,cosine=cos,
                reference_nonzero=np.count_nonzero(x),candidate_nonzero=np.count_nonzero(y),
                signed_norm_change=nb-na,angle_degrees=math.degrees(math.acos(cos)),
                signed_coordinate_min=min(delta),signed_coordinate_max=max(delta),directional_r1=x@direction,
                directional_gaussian=y@direction,directional_difference=delta@direction)


def check_case(case,pin,direction,arrays):
    shape=case["full_raw_student_shape"]
    assert shape==[4,128,384] and case["full_raw_teacher_shape"]==[4,128,768]
    assert case["inactive_positions"]==508 and list(pin["relative_pair_order"])==list(map(list,review.EDGES))
    # Hash of the binary64 direction can vary by one ulp with the BLAS norm. Its projections are checked below.
    angles={k:np.array(v) for k,v in case["per_role_signed_angles_radians"].items()}
    rho=max(np.max(abs(d)) for d in angles.values())
    assert rho==case["max_abs_wire_angle"] and rho<math.pi
    rr=case["precision"]["independent_fp64"]
    calc,role_values,bounds={},{},{}
    for role,d in angles.items():
        assert (d[0]==d[2]).all()
        r,g=[values(d,m) for m in ("r1","gaussian")]
        for m,v in (("r1",r),("gaussian",g)):
            assert_close(v,rr[role+"_scores"][m])
        q=(d**4).sum(axis=1)/96
        c=1/math.cos(rho/2)**4
        lo,hi=-g*np.expm1(-q),-g*np.expm1(-c*q)
        assert np.all((lo-2e-14<=g-r)&(g-r<=hi+2e-14))
        dr,dg=[gradients(d,m) for m in ("r1","gaussian")]
        v=r[:,None]*c*abs(d)**3/24+abs(d)*hi[:,None]/2
        assert np.all(abs(dr-dg)<=v+2e-14)
        role_values[role]=dict(max_angle=float(np.max(abs(d))),score_gap=max(g-r),
                               max_score_bound=max(hi),max_derivative_gap=np.max(abs(dr-dg)))
        bounds[role]=(hi,v)
        calc[role]=(r,g)
    grps={"weighted_huber":[],"signed_score":[]}
    losses=[]
    for m,method in enumerate(("r1","gaussian")):
        res=calc["student"][m]-calc["teacher"][m]
        assert_close(res,rr[method+"_residuals"])
        loss=.025*np.mean(res**2)/2
        assert_close(loss,rr[method+"_weighted_huber"])
        losses.append(loss)
        for kind,cot in (("weighted_huber",.025/4*res),("signed_score",np.linspace(-.7,.9,4))):
            grps[kind].append(vjp_full(angles["student"],method,cot,pin["positions_row0"]))
    out={}
    for kind,g in grps.items():
        a=stats(*g,direction)
        stored=rr[kind+"_full_student_input_vjp"]
        for k in stored:
            assert_close(a[k],stored[k],2e-10 if k=="angle_degrees" else 3e-15,2e-8)
        out[kind]=dict(relative_error=a["relative_difference_l2"],cosine=a["cosine"],
                       abs_difference=a["difference_l2"],directional_difference=a["directional_difference"])
    # Absolute sign/multiplicity-aware bound on every raw coordinate for the actual joint teacher/student radius.
    us,vs=bounds["student"]
    ut,_=bounds["teacher"]
    residual=calc["student"][0]-calc["teacher"][0]
    m=np.maximum(us,ut)[:,None]*abs(gradients(angles["student"],"gaussian"))+abs(residual)[:,None]*vs
    b=np.zeros((4,4))
    for (i,j),v in zip(review.EDGES,m):
        b[i]+=v
        b[j]+=v
    raw_bound=.025/4*b@review.adapter(384).T
    a,b=grps["weighted_huber"]
    assert np.all(abs(a[0,pin["positions_row0"]]-b[0,pin["positions_row0"]])<=raw_bound+2e-16)
    in_domain=rho<=.5
    passed=max(x["score_gap"] for x in role_values.values())<=.002 and out["weighted_huber"]["relative_error"]<=.05 and out["weighted_huber"]["cosine"]>=.995
    assert in_domain==case["within_prespecified_small_angle_domain"] and passed==case["prespecified_descriptive_closeness"]
    desc=case["fit_only_hidden_and_full_vjps"]
    assert arrays[desc["file"]]=={k:desc[k] for k in ("bytes","sha256")}
    return dict(roles=role_values,within_domain=bool(in_domain),pass_joint=bool(passed),vjp=out,weighted_huber_change=losses[1]-losses[0],
                weighted_huber_gradient_upper_bound=np.linalg.norm(raw_bound),inactive_coordinates=(512-4)*384)


def timing(cases):
    blocks=[]
    for i,c in cases.items():
        r=c["benchmark"]["repetitions_ns"]
        x,y=[np.array(r[k])/1e6 for k in ("r1","gaussian")]
        assert len(x)==len(y)==21
        for k in r:
            assert np.median(r[k])==c["benchmark"]["median_ns"][k]
        blocks.append((x,y))
    x,y=[np.stack(v) for v in zip(*blocks)]
    ratios=x/y
    case_ratios=np.median(ratios,axis=1)
    # Exact empirical cluster-resample distribution for six cases. Conditional descriptive sensitivity.
    res=np.array(list(itertools.product(range(len(cases)),repeat=len(cases))))
    bootstrap=np.exp(np.log(case_ratios[res]).mean(1))
    return dict(cases=list(cases),pooled_median_ms=[np.median(x),np.median(y)],case_median_ms=np.c_[np.median(x,axis=1),np.median(y,axis=1)].tolist(),
                paired_ratio_case_medians=case_ratios.tolist(),paired_ratio_median=np.median(ratios),
                gaussian_faster_count=int((ratios>1).sum()),paired_ratio_5_95=np.quantile(ratios,[.05,.95]).tolist(),
                median_ratio_exact_first=np.median(ratios[:,::2]),median_ratio_gaussian_first=np.median(ratios[:,1::2]),
                geometric_mean_case_median_ratio=np.exp(np.log(case_ratios).mean()),
                descriptive_case_resample_2p5_97p5=np.quantile(bootstrap,[.025,.975]).tolist())


def main(canonical):
    source=item("run.json")
    e=item("enrollment.json")
    array_files=item("LOCAL-ARRAYS.json")["array_files"]
    reg=json.loads(account.blob(account.NATIVE,"configs/experiments/base002_registration.json"))
    assert account.digest(reg)==e["registration_sha256"]
    freeze=account.blob(C,P+"FREEZE.md")
    freeze_ref=subprocess.check_output(["git","rev-parse","c2edd37"],cwd=account.REPO,text=True).strip()
    assert freeze==account.blob(freeze_ref,P+"FREEZE.md") and account.sha(freeze)==e["freeze_sha256"]
    for field,name in ((source["measure_source_sha256"],"measure.py"),(source["enrollment_sha256"],"enrollment.json"),
                       (e["enrollment_script_sha256"],"enroll.py")):
        assert account.sha(account.blob(C,P+name))==field
    for path,h in source["fit_source_sha256"].items():
        assert account.sha(account.blob(e["design_commit"],path.replace("\\","/")))==h
    assert (source["device"],source["torch_threads"],source["torch_interop_threads"],source["affinity"])==("cpu",1,1,[8])
    assert source["optimizer_updates"]==source["gpu_allocations"]==source["protected_or_utility_rows_opened"]==0
    assert not source["torch_cuda_initialized"]
    assert source["fit_student_tensor_sha256_verified"]==e["student_initialized_tensor_sha256_required"]
    assert source["fit_teacher_weight_sha256_verified"]==e["teacher_weight_sha256_required"]
    selection=enroll(canonical,reg,e)
    direction=((37*np.arange(4*128*384)+19)%101-50).astype(np.float64)
    direction/=math.sqrt(sum(int(x*x) for x in direction))
    verified,cases={},{}
    for pin,sig in zip(e["batches"],source["cases"],strict=True):
        n=pin["actual_zero_based"]
        raw=account.blob(C,P+sig["file"])
        assert sig["index"]==n and account.sha(raw)==sig["sha256"]
        cases[n]=json.loads(raw)
        verified[n]=check_case(cases[n],pin,direction,array_files)
    return dict(source_commit=C,freeze_commit=freeze_ref,enrollment=selection,cases=verified,timing=timing(cases),
                full_peer_npz_declared_bytes=sum(v["bytes"] for v in array_files.values()),inputs_sha256=dict(account.SOURCES))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("canonical",type=Path)
    parsed=ap.parse_args()
    review.psutil.Process().cpu_affinity([1])
    print(json.dumps(main(parsed.canonical),indent=2,sort_keys=True,allow_nan=False))
