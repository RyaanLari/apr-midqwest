"""Independent audit of held-fit geometry with exported PCA and retained raw held rows."""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
import sys

from verify_geometry import ROOT, WIDTH, blob, check, retrieve, sha, subspaces
import numpy as np

sys.path.insert(0,str(ROOT/"workstreams"/"classical_baselines"/"language_complexity_review"))
from check import state

RESULT="840cdd06b9487b0f13e0594416811694e55de41d"
RELEASE="011887a4c0f85d443497fd0c7471b59cc5ae3c8b"
DESIGN="3ee695c6b75d35c6fa087d17a176a62b5987017e"
SOURCE="746cf41b54680c4d3b9e82bd2f9d8afdcd6f1d7d"
PEER="handoff/language-minilm-v1/peer/"
PCA=PEER+"w2-pca-r1-probe-v1/"
FIT_SOURCE=PEER+"fit-only-alternative/"
FIT=(10,52,94)
HELD=(34,73,115)
PAIRS=((0,1),(1,2),(0,1),(2,3))
SIGNED=np.linspace(-.7,.9,4)


def json_blob(rev,path):
    return json.loads(blob(f"{rev}:{path}"))


def custody():
    close=json_blob(RESULT,PCA+"COMPLETE.json")
    assert close["release_commit"]==RELEASE
    assert close["status"]=="complete" and close["basis_fit_batches"]==list(FIT) and close["held_fitting_batches"]==list(HELD)
    hashes={}
    for file,expected in close["payload"].items():
        b=blob(f"{RESULT}:{PCA}{file}")
        assert sha(b)==expected["sha256"] and len(b)==expected["bytes"]
        hashes[file]=sha(b)
    cust=blob(f"{RESULT}:{close['custody']['path']}")
    assert sha(cust)==close["custody"]["sha256"] and len(cust)==close["custody"]["bytes"]
    c=json.loads(cust)
    assert c["owner_native"]==close["native_worker"]
    assert c["basis_fit_batch_ids"]==list(FIT) and c["held_fitting_batch_ids"]==list(HELD)
    receipt=json_blob(RESULT,PCA+"EXECUTION.json")
    assert receipt["custody_sha256"]==sha(cust) and receipt["launch_commit"]==RELEASE
    candidate=blob(f"{RELEASE}:handoff/language-minilm-v1/pca-probe/probe.py")
    assert sha(candidate)==receipt["runner_sha256"]
    assert receipt["exit_code"]==0 and not receipt["timed_out"] and receipt["outer_wall_s"]<=receipt["bound_s"]
    assert receipt["logical_cpu"]==8 and receipt["model_forwards"]==receipt["optimizer_updates"]==0
    assert not receipt["gpu_initialized"]
    prior=json_blob(RESULT,PCA+"geometry.json")
    assert prior["protocol"]==DESIGN and prior["runner_sha256"]==sha(candidate)
    assert prior["source"]["source_commit"]==SOURCE and prior["model_forwards"]==prior["optimizer_updates"]==0
    for f,h in prior["source"]["source_sha256"].items():
        assert sha(blob(f"{SOURCE}:{FIT_SOURCE}{f}"))==h
    reg=json_blob(SOURCE,FIT_SOURCE+"LOCAL-ARRAYS.json")["array_files"]
    for n,e in prior["checked_archives"].items():
        assert e["file"].startswith(f"fit-{int(n):03d}-")
        assert all(e[k]==reg[e["file"]][k] for k in ("bytes","sha256"))
    assert set(prior["checked_archives"])=={str(x) for x in (*FIT,*HELD)}
    e=json_blob(SOURCE,FIT_SOURCE+"enrollment.json")
    assert e["fit_lane"]=="train" and e["student_seed"]==prior["source"]["student_seed"]==104729
    assert e["fit_tape_sha256"]==prior["source"]["fit_tape_sha256"]
    assert prior["source"]["initialized_student"]==e["student_initialized_tensor_sha256_required"]
    assert prior["source"]["pretrained_teacher"]==e["teacher_weight_sha256_required"]
    return close,prior,{r["actual_zero_based"]:r for r in e["batches"]}, {
        "files":hashes,"remote_custody_sha256":sha(cust),"remote_probe_sha256":sha(candidate),
        "archive_references_verified":len(prior["checked_archives"]),
        "basis_fit_archives_available_locally":False,
        "outer_cpu_wall_s":receipt["outer_wall_s"],"geometry_wall_s":receipt["native_probe_wall_s"],
        "observed_tree_peak_bytes":receipt["sampled_max_tree_rss_bytes"],
    }


def window_owners(batch):
    keys=[]
    for slot,w in enumerate(batch["full_B4"]):
        assert w["epoch"]==0 and w["document_id"].startswith("wikitext2:train:")
        for predictor in range(w["first_owned"]-1,w["end"]-1):
            keys.append((slot,predictor-w["start"],w["document_id"],predictor))
    assert len(keys)==batch["full_owned_count"]
    return keys


def fit_split(enrolled,prior):
    ordered=[]
    seen=set()
    duplicates=[]
    for b in FIT:
        for slot,loc,doc,pos in window_owners(enrolled[b]):
            key=doc,pos
            if key in seen:
                duplicates.append([b,slot,loc,doc,pos])
            else:
                ordered.append(key)
                seen.add(key)
    basis_articles={doc for doc,_ in seen}
    assert len(seen)==prior["fitting"]["unique_owned_keys"]==749 and prior["fitting"]["duplicate_occurrences"]==duplicates==[]
    assert sha(json.dumps(ordered,separators=(",",":"),sort_keys=True).encode())==prior["fitting"]["ordered_fit_key_sha256"]
    assert sorted(basis_articles)==prior["fitting"]["articles"]
    assert prior["fit_ids"]==list(FIT) and prior["held_ids"]==list(HELD) and set(FIT).isdisjoint(HELD)
    held={}
    for b in HELD:
        batch=enrolled[b]
        list_held=window_owners(batch)
        assert len(set((doc,off) for _,_,doc,off in list_held))==len(list_held)
        overlap=[[slot,loc,doc,off] for slot,loc,doc,off in list_held if (doc,off) in seen]
        articles={w["document_id"] for w in batch["full_B4"]}
        anchors=[(k["document_id"],k["offset"]) for k in batch["keys"]]
        skip=[i for i,k in enumerate(anchors) if k in seen]
        skip_edges=[i for i,(x,y) in enumerate(PAIRS) if x in skip or y in skip]
        record={"all_B4_overlapping_occurrences":overlap,"excluded_anchor_indexes":skip,
                "excluded_edge_occurrences":skip_edges,"scored_edge_occurrences":[i for i in range(4) if i not in skip_edges],
                "held_articles":sorted(articles),"fitting_article_overlap":sorted(articles&basis_articles)}
        assert record==prior["held"][str(b)]["identity"]
        assert not overlap and not articles&basis_articles and not skip
        held[str(b)]={"fit_metadata_keys":len(list_held),**record}
    return {"basis_fit_predictor_keys":len(seen),"fit_articles":sorted(basis_articles),
            "held":held,"disjoint_article_and_predictor_ids":True}


def basis_receipt(prior,raw):
    source=blob(f"{RESULT}:{PCA}frozen-bases.npz")
    assert sha(source)==prior["fitting"]["basis_file_sha256"] and len(source)==prior["fitting"]["basis_file_bytes"]
    models,result={},{}
    with np.load(BytesIO(source),allow_pickle=False) as inp:
        assert set(inp.files)=={f"{role}_{item}" for role in WIDTH for item in ("mean","basis")}
        for role,d in WIDTH.items():
            mean,basis=(inp[f"{role}_{kind}"] for kind in ("mean","basis"))
            assert mean.shape==(d,) and basis.shape==(d,4)
            assert mean.dtype.str==basis.dtype.str=="<f8"
            assert np.isfinite(mean).all() and np.isfinite(basis).all()
            role_fit=prior["fitting"]["role_fits"][role]
            for k,a in (("mean",mean),("basis",basis)):
                assert sha(a.astype("<f8").tobytes(order="C"))==role_fit[f"{k}_sha256"]
            signs=basis[np.argmax(abs(basis),axis=0),np.arange(4)]
            assert np.all(signs>0)
            check(basis.T@basis,np.eye(4))
            sv=role_fit["top_five_singular_values"]
            assert len(sv)==5 and min(sv)>0 and np.all(np.diff(sv)<0)
            check((np.array(sv[:-1])-sv[1:])/sv[0],role_fit["top_four_adjacent_gaps_relative_to_s1"])
            assert sv[3]>sv[0]*max(role_fit["rows"],d)*np.finfo(np.float64).eps
            # A verified necessary check on the accessible selected subset, not a refit.
            local=np.concatenate([raw[f"{b}/{role}"] for b in FIT])-mean
            partial=float(np.linalg.norm(local@basis)**2)
            reported=math.fsum(x*x for x in sv[:4])
            assert partial<=reported and 0<role_fit["top_four_energy_fraction"]<=1
            models[role]=(mean,basis)
            result[role]={"orthogonality_max_abs":float(np.max(abs(basis.T@basis-np.eye(4)))),
                          "first_four_signs_positive":True,"nonzero_distinct_top5_reported":True,
                          "fit_partial_rows":len(local),"fit_partial_projected_energy":partial,
                          "fit_full_top4_energy_reported":reported,
                          "top4_gap_to_5_over_first":(sv[3]-sv[4])/sv[0],
                          "basis_fit_mean_and_SVD_recomputed":False}
    return models,result


def score_dense(a,b):
    return (state(a.reshape(1,4))@state(b.reshape(1,4)))**2


def role_geometry(x,mean,v):
    deltas=np.array([x[i]-x[j] for i,j in PAIRS])
    scale=math.sqrt(8/x.shape[1])
    angles=(x-mean)@v*scale
    vec=(deltas@v)*scale
    check(vec,np.array([angles[i]-angles[j] for i,j in PAIRS]))
    # SVD obtains an independent orthoprojector for raw energy; keep the frozen
    # original four axes for the non-rotationally-invariant trigonometric kernel.
    qe=np.linalg.svd(v,full_matrices=False)[0]
    raw_energy=np.linalg.norm(deltas,axis=1)**2
    projected=np.linalg.norm(deltas@qe,axis=1)**2
    scores=np.array([score_dense(angles[i],angles[j]) for i,j in PAIRS])
    factors=np.cos(vec/2)**2
    trig=factors.prod(axis=1)
    jac = np.empty((len(PAIRS),4))
    for edge,(i,j) in enumerate(PAIRS):
        for q in range(4):
            plus=angles[i].astype(complex)
            plus[q]+=1e-25j
            jac[edge,q]=score_dense(plus,angles[j]).imag/1e-25
    explicit=np.stack([-.5*np.sin(vec[:,q])*np.prod(factors[:,np.arange(4)!=q],axis=1)
                       for q in range(4)],axis=1)
    err=max(float(np.max(abs(scores-trig))),float(np.max(abs(jac-explicit))))
    assert err<1e-10
    def pullback(weights):
        pull=np.zeros((len(x),4))
        for edge,(i,j) in enumerate(PAIRS):
            val=weights[edge]*jac[edge]
            pull[i]+=val
            pull[j]-=val
        return pull@v.T*scale
    return {"scores":scores,"projected_pair_energy":projected,"raw_pair_energy":raw_energy,
            "wire_differences":vec,"coordinates":vec.size,"max_abs_wire_angle":float(np.max(np.abs(vec))),
            "score_min":float(np.min(trig)),"score_max":float(np.max(trig)),
            "principal_wrap_coordinates":int(np.count_nonzero(abs(vec)>math.pi)),
            "low_tail":int(np.count_nonzero(trig<.01)),"high_tail":int(np.count_nonzero(trig>.99)),
            "energy_retained":math.fsum(projected)/math.fsum(raw_energy),
            "dense_complex_grad_v_trig_max_abs":err,"pullback":pullback}


def compare_geometry(roles,prior):
    err=0.
    for role,row in roles.items():
        expected=prior["roles"][role]
        for k,v in row.items():
            if k in ("pullback","dense_complex_grad_v_trig_max_abs"):
                continue
            check(v,expected[k],atol=1e-10,rtol=1e-11)
    r=roles["student"]["scores"]-roles["teacher"]["scores"]
    check(r,prior["student_minus_teacher"])
    clipped=np.clip(r,-1,1)
    actual_huber=float(np.mean(.5*clipped**2+abs(r)-abs(clipped)))
    check(actual_huber,prior["huber"])
    rms=float(np.linalg.norm(r)/math.sqrt(len(r)))
    check(rms,prior["residual_rms"])
    groups={}
    for k,w in (("signed_score",SIGNED),("huber",clipped/len(PAIRS))):
        g=roles["student"]["pullback"](w)
        norm=float(np.linalg.norm(g))
        row_norm=np.linalg.norm(g,axis=1)
        indices=np.indices(g.shape)
        direction=((indices[0]*g.shape[1]+indices[1])*37+19)%101-50
        dot=float(np.dot(g.ravel(),direction.ravel()/np.linalg.norm(direction)))
        local=prior["raw_gradients"][k]
        for v,old in ((norm,local["l2"]),(row_norm,local["row_l2"]),(dot,local["signed_fixed_direction"])):
            check(v,old,atol=1e-12,rtol=1e-11)
            err=max(err,float(np.max(abs(np.array(v)-old))))
        groups[k]={"l2":norm,"row_l2":row_norm.tolist(),"signed_fixed_direction":dot}
    return {"residual_rms":rms,"huber":actual_huber,"raw_gradient_moments":groups,
            "max_producer_raw_gradient_moment_error":err}


def replay():
    raw,_,keys,raw_sources=retrieve()
    close,prior,enrolled,source=custody()
    assert source["basis_fit_archives_available_locally"] is False
    roster=fit_split(enrolled,prior)
    bases,fitting=basis_receipt(prior,raw)
    output={}
    energy={k:0 for k in WIDTH}
    tails={k:[0,0] for k in WIDTH}
    wraps={k:0 for k in WIDTH}
    max_angle={k:0. for k in WIDTH}
    response=0
    for b in HELD:
        row=prior["held"][str(b)]
        native,pca={},{}
        for role,d in WIDTH.items():
            x=raw[f"{b}/{role}"]
            assert keys[f"{b}/{role}"]==enrolled[b]["keys"]
            a,*_=subspaces(d)
            v=(a/math.sqrt(8/d)).T
            native[role]=role_geometry(x,np.zeros(d),v)
            pca[role]=role_geometry(x,*bases[role])
            growth=pca[role]["energy_retained"]/native[role]["energy_retained"]
            assert bool(growth>=2)==row["energy_pass"][role]
            energy[role]+=int(growth>=2)
            tails[role][0]+=pca[role]["low_tail"]+pca[role]["high_tail"]
            tails[role][1]+=len(PAIRS)
            wraps[role]+=pca[role]["principal_wrap_coordinates"]
            max_angle[role]=max(max_angle[role],pca[role]["max_abs_wire_angle"])
        comparisons={}
        for method,cells in (("native",native),("pca",pca)):
            scores = compare_geometry(cells,row[method])
            comparisons[method]={**scores,"roles":{k:{
                name:q[name] for name in ("energy_retained","principal_wrap_coordinates","max_abs_wire_angle",
                                           "low_tail","high_tail","score_min","score_max","dense_complex_grad_v_trig_max_abs")}
                                for k,q in cells.items()}}
        ok=(comparisons["pca"]["residual_rms"]>=.02 and
            comparisons["pca"]["raw_gradient_moments"]["huber"]["l2"]>=1e-6)
        assert ok==row["response_pass"]
        response+=ok
        full={}
        for role in WIDTH:
            x=raw[f"{b}/{role}"]
            x=x/np.linalg.norm(x,axis=1)[:,None]
            full[role]=np.array([x[i]@x[j] for i,j in PAIRS])
            check(full[role],row["full_cosine"][role])
        c=np.abs(full["student"]-full["teacher"])
        check(float(np.mean(np.where(c<=1,.5*c*c,c-.5))),row["full_cosine"]["huber"])
        output[str(b)]=comparisons
    d={"energy":energy,"response":response,"near_saturated":tails,"parity":True}
    assert d==prior["gate_components"]==close["engineering_criteria"]
    advance=all(n>=2 for n in energy.values()) and response>=2 and all(2*k<=n and n>0 for k,n in tails.values())
    assert advance==prior["advance"]==close["advance"] and not close["gpu_training_authorized"]
    return {"remote_commit":RESULT,"release_commit":RELEASE,"protocol_commit":DESIGN,"source":source,
            "independent_held_raw":raw_sources,"custody_split":roster,"fitting_basis_checks":fitting,
            "held_calculation":output,"recomputed_criteria":d,"geometry_gate_pass":advance,
            "principal_wrap_counts":wraps,"max_abs_projected_pair_angle":max_angle,
            "model_forwards":0,"optimizer_updates":0,"evaluation_scores":0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    out=replay()
    with a.output.open("xb") as f:
        f.write((json.dumps(out,allow_nan=False,indent=2)+"\n").encode())
    print("passed independent held raw PCA review",out["recomputed_criteria"])


if __name__=="__main__":
    main()
