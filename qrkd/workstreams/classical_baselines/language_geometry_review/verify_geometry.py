"""Independent two-subspace SVD and rank replay on sealed native fit hidden rows."""
import argparse
from collections import Counter
import hashlib
import io
from itertools import combinations
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
PRIVATE_COMMIT="a69940bce95e3c8dee7cd549c56710431d875689"
ORIGINAL="cd65a8142044b34c9e5f7306b55d773ee4da0140"
PANEL="handoff/language-minilm-v1/peer/fit-only-alternative/selected-native-rows/"
PAIR_TAPES={"native":("01","12","01","23"),"all_six":("01","02","03","12","13","23")}
BATCHES=(10,34,52,73,94,115)
WIDTH={"student":384,"teacher":768}


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)


def blob(ref):
    return git("show",ref)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def check(a,b,atol=3e-13,rtol=2e-12):
    np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)


def retrieve():
    content=blob(f"{PRIVATE_COMMIT}:{PANEL}manifest.json")
    manifest=json.loads(content)
    selected=blob(f"{PRIVATE_COMMIT}:{PANEL}{manifest['archive_file']}")
    assert len(selected)==manifest["archive_bytes"]==113518
    assert sha(selected)==manifest["archive_sha256"]=="2508b367a478009d7be0ff1302f01f5805b217e11bbe61116055fcfb849fa460"
    roster=blob(manifest["enrollment_git_ref"])
    registry=blob(manifest["source_registry_git_ref"])
    assert (sha(roster),sha(registry))==(manifest["enrollment_sha256"],manifest["source_registry_sha256"])
    enroll={r["actual_zero_based"]:r for r in json.loads(roster)["batches"]}
    assert set(enroll)==set(BATCHES)
    upstream=json.loads(registry)["array_files"]
    arrays,hashes,keys={},{},{}
    with ZipFile(io.BytesIO(selected)) as archive:
        for obj in manifest["members"]:
            role,batch=obj["role"],obj["batch_index"]
            identity=f"{batch}/{role}"
            meta=enroll[batch]
            assert tuple("".join(map(str,p)) for p in meta["relative_pair_order"])==PAIR_TAPES["native"]
            origin=upstream[obj["source_npz"]]
            assert origin["sha256"]==obj["source_npz_sha256"] and origin["bytes"]==obj["source_npz_bytes"]
            data=archive.read(obj["member"])
            assert len(data)==obj["member_bytes"] and sha(data)==obj["member_sha256"]
            raw=np.load(io.BytesIO(data),allow_pickle=False)
            assert raw.shape==(4,WIDTH[role]) and raw.dtype.str=="<f4" and np.isfinite(raw).all()
            assert raw.nbytes==obj["selected_raw_bytes"] and sha(raw.tobytes(order="C"))==obj["selected_raw_sha256"]
            for i,row in enumerate(obj["row_map"]):
                assert row["selected_row_index"]==i and row["source_physical_window_index"]==0
                assert row["source_key"]==meta["keys"][i] and row["source_token_position"]==meta["positions_row0"][i]
                assert sha(raw[i].tobytes())==row["row_raw_sha256"]
                assert row["source_key"]["document_id"].startswith("wikitext2:train:")
            arrays[identity]=raw.astype(np.float64)
            hashes[identity]=obj["selected_raw_sha256"]
            keys[identity]=meta["keys"]
    assert len(arrays)==len(hashes)==len(keys)==12 and sum(a.shape[0] for a in arrays.values())==48
    return arrays,hashes,keys,{"manifest":sha(content),"selected_npz":sha(selected),"enrollment":sha(roster),"registry":sha(registry)}


def subspaces(d):
    width=d//32
    bin_average=np.kron(np.eye(32),np.ones((1,width))/width)
    # Map the consecutive bin means onto four wire sums in physical order.
    combine=np.concatenate([np.eye(4)]*8,axis=1)/math.sqrt(32)
    native=combine@bin_average
    s32,v32=np.linalg.svd(bin_average,full_matrices=False)[1:]
    s4,v4=np.linalg.svd(native,full_matrices=False)[1:]
    check(s32,1/math.sqrt(width))
    check(s4,math.sqrt(8/d))
    check(v4@v32.T@v32,v4)
    check(v32@v32.T,np.eye(32))
    check(v4@v4.T,np.eye(4))
    constant=np.ones(d)/math.sqrt(d)
    check(v4.T@(v4@constant),constant)
    centered=v4.T@v4-np.outer(constant,constant)
    centered_trace=float(np.trace(centered))
    check(centered@centered,centered)
    check(centered_trace,3.)
    return native,v32,v4,constant,{
        "dimension":d,"bin_rank":len(s32),"wire_rank":len(s4),
        "bin_nullity":d-32,"wire_nullity":d-4,"centered_wire_rank":int(round(centered_trace)),
        "wire_singular_values":s4.tolist(),
        "isotropic_unit_direction_expectation":float(np.trace(v4@v4.T)/d),
        "centered_isotropic_expectation":centered_trace/(d-1),
    }


def pair(x,y,proj):
    a,basis32,basis4,mean_axis,_=proj
    delta=x-y
    raw=float(delta@delta)
    h32,h4,theta=basis32@delta,basis4@delta,a@delta
    bin_sq,wire_sq,ang_sq=(float(z@z) for z in (h32,h4,theta))
    common=float(mean_axis@delta)**2
    check(wire_sq,ang_sq*x.size/8)
    bin_lost=np.linalg.norm(delta-basis32.T@h32)**2
    wire_lost=np.linalg.norm(basis32.T@h32-basis4.T@h4)**2
    check(raw,bin_lost+wire_lost+wire_sq)
    # log1p/expm1 computes the nonlinear gate distance without subtracting two near-unit numbers.
    log_k=float(np.log1p(-np.sin(theta/2)**2).sum())
    distance=-math.expm1(log_k)
    assert raw>0 and ang_sq>0 and 0<=4*distance/ang_sq<=1+2e-12
    return {"raw_sq":raw,"bin_sq":bin_sq,"wire_sq":wire_sq,"common_sq":common,
            "angle_sq":ang_sq,"r1":math.exp(log_k),"r1_distance":distance,
            "wire_share":wire_sq/raw,"bin_share":bin_sq/raw,"wire_of_bin":wire_sq/bin_sq,
            "mean_of_wire":common/wire_sq,"max_abs_wire_gap":float(np.max(abs(theta))),
            "angle_norm":math.sqrt(ang_sq),"gate_fraction":4*distance/ang_sq,
            "raw_cosine_distance":.5*np.linalg.norm(x/np.linalg.norm(x)-y/np.linalg.norm(y))**2}


def relation_sign(a,b):
    floor=64*np.finfo(float).eps*max(1,abs(a),abs(b))
    if abs(a-b)<=floor:
        return 0
    return -1 if a<b else 1


def ranks(values):
    return [1+sum(relation_sign(w,v)<0 for w in values)
             +.5*(sum(relation_sign(w,v)==0 for w in values)-1) for v in values]


def ordering(rows):
    seq1,seq2=([r[k] for r in rows] for k in ("raw_cosine_distance","r1_distance"))
    a,b=ranks(seq1),ranks(seq2)
    count=Counter({k:0 for k in ("concordant","discordant","raw_only_ties","r1_only_ties","both_ties")})
    for i,j in combinations(range(len(rows)),2):
        x,y=relation_sign(seq1[i],seq1[j]),relation_sign(seq2[i],seq2[j])
        outcome=("both_ties" if x==y==0 else "raw_only_ties" if x==0 else
                 "r1_only_ties" if y==0 else "concordant" if x==y else "discordant")
        count[outcome]+=1
    return {"raw_ranks":a,"r1_ranks":b,"counts":dict(count),"spearman":float(np.corrcoef(a,b)[0,1])}


def summary(rows):
    s={k:math.fsum(r[k] for r in rows) for k in ("raw_sq","bin_sq","wire_sq","angle_sq","r1_distance","common_sq")}
    ws=[r["wire_share"] for r in rows]
    return {"n":len(rows),"energy_sums":s,"wire_share":s["wire_sq"]/s["raw_sq"],"bin_share":s["bin_sq"]/s["raw_sq"],
            "within_bin_loss_share":1-s["bin_sq"]/s["raw_sq"],
            "bin_to_wire_loss_share":(s["bin_sq"]-s["wire_sq"])/s["raw_sq"],
            "gate_fraction":4*s["r1_distance"]/s["angle_sq"],"mean_of_wire":s["common_sq"]/s["wire_sq"],
            "wire_share_min_med_max":[min(ws),statistics.median(ws),max(ws)]}


def replay():
    array,hashes,keys,inputs=retrieve()
    measured_bytes=blob(f"{ORIGINAL}:workstreams/tensor_networks/language_r1_geometry/geometry.json")
    original=json.loads(measured_bytes)
    assert original["archived_raw_rows"]==48 and original["distinct_model_forwards"]==original["scores_or_optimizer_steps"]==0
    output={}
    max_pair_abs={}
    full_checks=0
    for role,d in WIDTH.items():
        proj=subspaces(d)
        output[role]={"projector":proj[-1],"panels":{}}
        for panel,tape in PAIR_TAPES.items():
            record={"windows":{}}
            for key in ("raw","unit_rows"):
                matched=[]
                order_counts=Counter()
                for batch in BATCHES:
                    identity=f"{batch}/{role}"
                    holder=original["pairs"][identity]
                    assert holder["source_keys"]==keys[identity]
                    rows=array[identity]
                    check(np.linalg.norm(rows,axis=1),holder["raw_row_norms"])
                    if key=="unit_rows":
                        rows=rows/np.linalg.norm(rows,axis=1)[:,None]
                    data=[]
                    for label in tape:
                        i,j=map(int,label)
                        obs=pair(rows[i],rows[j],proj)
                        expected=holder[key][label]
                        for metric,val in obs.items():
                            check(val,expected[metric])
                            max_pair_abs[metric]=max(max_pair_abs.get(metric,0),abs(val-expected[metric]))
                        full_checks+=1
                        data.append(obs)
                    matched.extend(data)
                    if key=="raw":
                        ranks_now=ordering(data)
                        old=original["batch_summaries"][identity][panel]["rank"]
                        for field in ("raw_ranks","r1_ranks","counts"):
                            assert ranks_now[field]==old[field]
                        check(ranks_now["spearman"],old["spearman"])
                        order_counts.update(ranks_now["counts"])
                        record["windows"][str(batch)]=ranks_now
                ans=summary(matched)
                prior=original["summaries"][role][panel][key]
                for metric in ("n","bin_share","wire_share","gate_fraction","mean_of_wire"):
                    check(ans[metric],prior[metric])
                for metric,s in ans["energy_sums"].items():
                    check(s,prior["energy_sums"][metric])
                check(ans["wire_share_min_med_max"],prior["distribution"]["wire_share"])
                record[key]=ans
                if key=="raw":
                    record["total_rank_counts"]=dict(order_counts)
            output[role]["panels"][panel]=record
    assert full_checks==240
    return {"target_commit":ORIGINAL,"producer_evidence_sha256":sha(measured_bytes),
            "input_hashes":inputs,"48_row_arrays":hashes,"checked_repeated_pair_records":full_checks,
            "student_and_teacher":output,"max_abs_pair_errors":max_pair_abs,
            "num_model_forwards":0,"optimizer_updates":0,"development_scores":0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    value=replay()
    with a.output.open("xb") as f:
        f.write((json.dumps(value,allow_nan=False,indent=2)+"\n").encode())
    print("passed independent retrospective SVD geometry and all pair ranks")


if __name__=="__main__":
    main()
