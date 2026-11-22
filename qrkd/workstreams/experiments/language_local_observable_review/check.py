"""Authenticate retained fit-only rows and reproduce HS1 without an analytic Pauli route."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

for variable in ("RAYON_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np
import torch
from dense_oracle import ALL_EDGES, EPS, NATIVE_EDGES, SIGNED, dense_states, gate, local_scores, marginals, ranks, readout, spearman, train_loss

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PEER="handoff/language-minilm-v1/peer/"
ROW_ROOT=PEER+"fit-only-alternative/"
CACHE_REF="a69940bce95e3c8dee7cd549c56710431d875689"
ENROLL_REF="746cf41b54680c4d3b9e82bd2f9d8afdcd6f1d7d"
DIST_REF="7791c2ebb13f0f79b9eb40a3251bfbd1186be6f4"
KEEP=(10,34,52,73,94,115)
ASSETS={
 "archive":(CACHE_REF,ROW_ROOT+"selected-native-rows/selected-native-rows.npz",
            "2508b367a478009d7be0ff1302f01f5805b217e11bbe61116055fcfb849fa460"),
 "manifest":(CACHE_REF,ROW_ROOT+"selected-native-rows/manifest.json",
             "48a3c7578114daaf8e2a57fb7f6993d7758a458b06aef6c2b79195d6235e4e3b"),
 "enrollment":(ENROLL_REF,ROW_ROOT+"enrollment.json",
               "5028b4590708cc6837ba56f523588f68b55eb0117cd6fcc9a79c07a64cc07091"),
 "teacher_distances":(DIST_REF,PEER+"w2-pred-geom-pre/result.json",
                      "6a7b6358827a8df4fba1bf8b50ed29ee08ec3417989e5213c8201b10ce134406"),
}


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(spec):
    ref,path,digest=spec
    data=subprocess.check_output(["git","--no-optional-locks","-C",str(ROOT),"show",f"{ref}:{path}"])
    need(sha(data)==digest,"Pinned fit feature/distance artifact differs.")
    return data


def byte_data(x):
    return np.ascontiguousarray(x).tobytes()


def fit_inputs():
    packet=blob(ASSETS["archive"])
    manifest=json.loads(blob(ASSETS["manifest"]))
    enrollment=json.loads(blob(ASSETS["enrollment"]))
    outputs=json.loads(blob(ASSETS["teacher_distances"]))
    entries=enrollment["batches"]
    cached=manifest["members"]
    geometry=outputs["distance_rows"]
    need(enrollment["student_seed"]==104729 and tuple(e["actual_zero_based"] for e in entries)==KEEP
         and tuple(g["batch_index"] for g in geometry)==KEEP and outputs["full_vocab_temperature"]==2
         and tuple(map(tuple,outputs["edge_order"]))==ALL_EDGES,"Unexpected positions or distribution network.")
    need(outputs["teacher"]["checkpoint_sha256"]==enrollment["teacher_weight_sha256_required"]
         and outputs["cache"]["archive_sha256"]==sha(packet) and outputs["cache"]["enrollment_sha256"]==ASSETS["enrollment"][2]
         and manifest["archive_bytes"]==len(packet) and manifest["archive_sha256"]==sha(packet)
         and manifest["enrollment_sha256"]==ASSETS["enrollment"][2] and len(cached)==12,"Source archive ledger differs.")
    result=[]
    old_ranks=outputs["rank_statistics"]["all_unique_edges"]["correlations"]
    with zipfile.ZipFile(io.BytesIO(packet)) as storage:
        need(len(storage.namelist())==12 and set(storage.namelist())=={r["member"] for r in cached},
             "Missing or duplicate retained rows.")
        for index,e,out,old in zip(KEEP,entries,geometry,old_ranks,strict=True):
            window=e["full_B4"][0]
            sample=f'{window["epoch"]}/{window["document_id"]}/{window["start"]}-{window["end"]}'
            identity=out["identity"]
            positions=e["positions_row0"]
            keys=e["keys"]
            need(tuple(map(tuple,e["relative_pair_order"]))==NATIVE_EDGES and identity["keys"]==keys
                 and identity["physical_row"]==0 and identity["positions"]==positions and identity["sample"]==sample
                 and identity["original_ids_attention_owned_sha256"]==e["ids_attention_owned_sha256"]
                 and all(k["document_id"]==window["document_id"] and k["sample_id"]==sample
                         and k["offset"]==window["start"]+position and window["first_owned"]<=k["offset"]+1<window["end"]
                         for k,position in zip(keys,positions,strict=True)),"Masked native causal fit predictors differ.")
            role={}
            for which,width in (("student",384),("teacher",768)):
                m=next(x for x in cached if x["batch_index"]==index and x["role"]==which)
                payload=storage.read(m["member"])
                arr=np.load(io.BytesIO(payload),allow_pickle=False)
                need((len(payload),sha(payload))==(m["member_bytes"],m["member_sha256"])
                     and arr.shape==(4,width) and arr.dtype==np.dtype("<f4")
                     and (arr.nbytes,sha(byte_data(arr)))==(m["selected_raw_bytes"],m["selected_raw_sha256"]),
                     "Fit array bytes, dtype or dimensions differ.")
                for j,p in enumerate(m["row_map"]):
                    need((p["selected_row_index"],p["source_physical_window_index"],p["source_token_position"],p["source_key"])
                          ==(j,0,positions[j],keys[j])
                          and sha(byte_data(arr[j]))==p["row_raw_sha256"],"The raw hidden row is misaligned.")
                role[which]=arr
            need(identity["hidden_sha256"]==sha(byte_data(role["teacher"])) and
                 all(0<=x<=math.log(2) and math.isfinite(x) for x in out["js_nats"]) and len(out["js_nats"])==6,
                 "Archived teacher distances or hidden binding are invalid.")
            result.append((index,role,out,old))
    return result,outputs["rank_statistics"]["all_unique_edges"]["summary"]["row_l2_r1"]["mean_rho"]


def numerical_case(s,t):
    s=s.detach().clone().requires_grad_(True)
    t=t.detach().clone().requires_grad_(True)
    loss,student,target=train_loss(s,t)
    weighted,teacher_grad=torch.autograd.grad(loss,(s,t),retain_graph=True,allow_unused=True)
    signed=torch.as_tensor(SIGNED,dtype=s.dtype)
    (vjp,)=torch.autograd.grad(student@signed,(s,))
    need(teacher_grad is None and not target.requires_grad and torch.isfinite(weighted).all() and torch.isfinite(vjp).all(),
         "Teacher was not detached or student raw gradient values are invalid.")
    tv=lambda v:v.detach().numpy().copy()
    return {"student_training_scores":tv(student),"teacher_training_scores":tv(target),"weighted_huber":float(loss.detach()),
            "weighted_student_derivative":tv(weighted),"signed_student_vjp":tv(vjp),
            "weighted_student_derivative_l2":float(weighted.norm()),"teacher_derivative_absent":True}


def perturbation(s,t,grad,vjp):
    flat=torch.arange(s.numel(),dtype=s.dtype)
    direction=torch.sin(flat*.137).reshape_as(s)
    direction=direction/direction.norm()
    h=5e-5
    objective=lambda x:torch.stack((train_loss(x,t)[0],
                                  readout(x,NATIVE_EDGES,"hs1")@torch.as_tensor(SIGNED,dtype=s.dtype)))
    numerical=(objective(s+h*direction)-objective(s-h*direction))/(2*h)
    dot=torch.stack(((torch.from_numpy(grad)*direction).sum(),(torch.from_numpy(vjp)*direction).sum()))
    error=float((numerical-dot).abs().max())
    need(error<1e-10,"Finite-difference raw directional derivative does not match dense autograd.")
    return error


def degeneracies():
    angles=torch.zeros(2,4,dtype=torch.float64)
    angles[1,0]=math.pi/2
    coupled=dense_states(angles)
    plain=dense_states(angles,with_cnots=False)
    ghz=(coupled[1,0].square()+coupled[1,15].square()).item()
    own=((0,0),(1,1),(0,1))
    c=local_scores(marginals(coupled),own).tolist()
    unc=local_scores(marginals(plain),own).tolist()
    need(abs(ghz-1)<1e-15 and abs(c[1]-.5)<1e-15 and abs(unc[1]-1)<1e-15,
         "Wire ordering, pure/mixed single-wire trace or self-score differs.")
    original=torch.zeros((3,32),dtype=torch.float64)
    original[1,:]=torch.linspace(-.45,.8,32,dtype=torch.float64)
    original[2,:]=original[1]
    repeat=readout(original,((0,1),(0,2),(1,1),(1,2)),"hs1")
    need(repeat[0]==repeat[1] and repeat[2]==repeat[3] and torch.isfinite(repeat).all(),
         "Equal features, zero pooled row, or repeated scalar score failed.")

    def metric(a):
        x=original.clone()
        x[0,0]=a*EPS
        return readout(x,((0,1),),"hs1")[0]
    records={}
    h=1e-5
    for a in (0.,.4,1.,1.6):
        x=torch.tensor(a,dtype=torch.float64,requires_grad=True)
        at=metric(x)
        (deriv,)=torch.autograd.grad(at,x)
        left=float((at-metric(x.detach()-h)).detach())/h
        right=float((metric(x.detach()+h)-at).detach())/h
        if a!=1:
            need(abs((left+right)/2-float(deriv))<3e-9,"Off-clamp epsilon-scaled finite difference failed.")
        else:
            need(abs(right-float(deriv))<1e-10 and abs(left-right)>1e-4,
                 "Equality branch or one-sided kink detection failed.")
        records[str(a)]={"score":float(at.detach()),"scaled_derivative":float(deriv),
                         "one_sided_left":left,"one_sided_right":right}
    return {"ghz_all_zero_and_all_one_probability":ghz,"cnot_state_self_cross_scores":c,
            "no_cnot_state_self_cross_scores":unc,"equal_and_zero_row_scores":repeat.tolist(),
            "epsilon_scaled_radial_checks":records}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--cpu",type=int)
    args=p.parse_args()
    from importlib.metadata import version
    import psutil
    proc=psutil.Process()
    if args.cpu is not None:
        need(args.cpu in proc.cpu_affinity(),"The requested CPU is outside allowed affinity.")
        proc.cpu_affinity([args.cpu])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.perf_counter()
    fit,global_ref=fit_inputs()
    summaries=[]
    arrays={}
    for index,raw,out,old in fit:
        s,t=[torch.from_numpy(raw[k]).double() for k in ("student","teacher")]
        correlations={}
        distances={}
        for route in ("hs1","fidelity","uncoupled_hs1"):
            distances[route]=(1-readout(t,ALL_EDGES,route)).tolist()
            correlations[route]=spearman(distances[route],out["js_nats"])
        need(max(abs(a-b) for a,b in zip(distances["fidelity"],out["dissimilarities"]["row_l2_r1"],strict=True))<1e-12
             and abs(correlations["fidelity"]-old["rank_spearman"]["row_l2_r1"])<1e-12,
             "Independent global dense fidelity did not reproduce the signed predecessor.")
        alt=(1-readout(t,ALL_EDGES,"uncoupled_fidelity")).tolist()
        cancels=max(abs(a-b) for a,b in zip(distances["fidelity"],alt,strict=True))
        need(cancels<1e-12,"The entire common CNOT chain did not cancel in global fidelity.")
        row={"batch_index":index,"fit_keys":out["identity"]["keys"],"rho":correlations,"teacher_offdiag":distances,
             "teacher_rank_vectors":{r:ranks(d) for r,d in distances.items()},"js_ranks":ranks(out["js_nats"]),
             "teacher_diag_hs1":readout(t,tuple((j,j) for j in range(4)),"hs1").tolist(),
             "teacher_diag_uncoupled_hs1":readout(t,tuple((j,j) for j in range(4)),"uncoupled_hs1").tolist(),
             "global_cnot_cancellation_max_abs":cancels,"precision":{}}
        for name,A,B in (("float64",s,t),("float32",s.float(),t.float())):
            values=numerical_case(A,B)
            metrics={}
            for key,value in values.items():
                if isinstance(value,np.ndarray):
                    arrays[f"{index:03d}__{name}__{key}"]=value
                    metrics[key]={"shape":list(value.shape),"sha256":sha(byte_data(value))}
                else:
                    metrics[key]=value
            for route in ("hs1","fidelity","uncoupled_hs1"):
                key=f"{index:03d}__{name}__teacher_all__{route}"
                vals=readout(B,ALL_EDGES,route).detach().numpy()
                arrays[key]=vals
                metrics[f"teacher_all_{route}"]=vals.tolist()
            if name=="float64":
                metrics["raw_directional_central_difference_max_abs_error"]=perturbation(
                    s,t,values["weighted_student_derivative"],values["signed_student_vjp"])
            row["precision"][name]=metrics
        row["weighted_student_derivative_l2"]=row["precision"]["float64"]["weighted_student_derivative_l2"]
        summaries.append(row)
    outcome=gate(summaries)
    need(abs(outcome["mean"]["fidelity"]-global_ref)<1e-12 and not torch.cuda.is_initialized(),
         "The signed global comparator or CPU-only scope changed.")
    results={"source_sha256":{f:sha((HERE/f).read_bytes()) for f in ("dense_oracle.py","check.py")},
             "fit_and_teacher_sources":ASSETS,"conditional_gate":outcome,"windows":summaries,
             "degeneracies":degeneracies(),"native_occurrences":NATIVE_EDGES,"signed_cotangent":SIGNED,
             "resource":{"torch":torch.__version__,"numpy":np.__version__,"affinity":proc.cpu_affinity(),
                         "threads":torch.get_num_threads(),"wall_s":time.perf_counter()-start,
                         "cuda_initialized":False,"checkpoint_loads":0,"model_forwards":0,"fit_updates":0,
                         "development_scores":0}}
    args.output.mkdir(exist_ok=False,parents=True)
    payload=args.output/"dense-feature-oracle.npz"
    np.savez_compressed(payload,**arrays)
    results["oracle_numeric_archive_sha256"]=sha(payload.read_bytes())
    (args.output/"result.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(json.dumps({"status":"complete","gate":outcome,"result_sha256":sha((args.output/"result.json").read_bytes())}))


if __name__=="__main__":
    main()
