"""Independently reduce the original four warm parameter Grams and every teacher assignment."""
import argparse
import hashlib
import json
import math
import statistics
import numpy as np
import psutil
from check import aggregates, expand, HIST, PRIOR, raw


def near(x,y,rel=3e-11,absolute=2e-13):
    if x is None or y is None:return x is None and y is None
    return math.isclose(x,y,rel_tol=rel,abs_tol=absolute)


def hfile(ref,path):
    buf=raw(ref,path)
    return json.loads(buf),hashlib.sha256(buf).hexdigest()


def check_field(ref,path,compact):
    origin,prior_hash=hfile(HIST,PRIOR)
    g,gh=hfile(ref,path+"/gram.json")
    p,ph=hfile(ref,path+"/permutation.json") if compact is None else hfile(ref,compact)
    assert g["original_warm_result_sha256"]==prior_hash and g["tape_sha256"]=="d3666a4083754a5853cc4c02b3e1084e487b4187022b7a1b1a7ec24f0fa2ca24"
    assert g["model_updates"]==g["development_scores"]==0 and not g["cuda_initialized"] and g["affinity"]==[0]
    assert g["teacher_tensor_sha256"]=="60cf43970898870a23f76aaf30123b578c8deb012f8ba74cab5848eabdb080f2"
    grads=[];ss=[];tt=[];bounds=[];hashes={};articles=[]
    for row,prior in zip(g["anchors"],origin["anchors"],strict=True):
        idx=prior["anchor_index"]
        assert row["anchor_step"]==idx+1 and row["batch_sha256"]==prior["batch_sha256"]
        assert row["owned"]==prior["owned_B4"] and row["positions"]==[63,84,105,126]
        assert row["edge_multiplicity"]==[2,1,1] and row["pair_indices"]==prior["first_window_pairs"]
        assert row["first_B1"]==prior["first_window_keys"][0]["document_id"]
        articles.append(row["first_B1"])
        data,sha=hfile(ref,path+f"/anchor-{idx+1}.json")
        assert data==row;hashes[str(idx+1)]=sha
        h=np.asarray(row["gram"],float);s=np.asarray(row["student"]);t=np.asarray(row["teacher"])
        assert h.shape==(4,4) and np.array_equal(h,h.T) and np.isfinite(h).all() and h[0,0]>0
        assert s.shape==t.shape==(3,) and all(0<=x<=1 for x in (*s,*t))
        eig=np.linalg.eigvalsh(h)
        assert eig.min()>=-1e-10*max(1.,eig.max())
        ex=np.array(expand(h))
        assert np.array_equal(ex@np.array([0,1,0,-1,0]),np.zeros(5))
        # Mean unweighted Huber from the original aligned fit and repeated occurrences.
        hub=math.fsum((s[k]-t[k])**2 for k in (0,1,0,2))/8
        assert near(hub,prior["raw_R1_Huber"],rel=1e-5,absolute=2e-7)
        grads.append(h.tolist());ss.append(s.tolist());tt.append(t.tolist());bounds.append(eig.tolist())
    rows,stats=aggregates(grads,ss,tt)
    assert [r["fixed"] for r in p["permutations"]]==[r["n_fixed"] for r in rows]
    assert p["undefined_scores"]==sum(x["score"] is None for x in rows)
    assert p["permutation_count"]==len(rows)==24 and p["full_derangements"]==9
    aligned=rows[0]["anchors"]
    deltas=[]
    for expected,prior in zip(aligned,origin["anchors"],strict=True):
        hist=prior["full"]
        diffs=[abs(expected["norm"]/hist["relation_lambda4_l2"]-1),abs(expected["base_norm"]/hist["ordinary_l2"]-1),
               abs(expected["cosine"]-hist["signed_cosine"])]
        assert max(diffs[:2])<=1e-4 and diffs[2]<=3e-6
        deltas.append(diffs)
    for ours,peer in zip(rows,p["permutations"],strict=True):
        assert ours["permutation"]==tuple(peer["assign"]) and near(ours["score"],peer["mean_cosine"])
        assert sorted(tuple(tt[j]) for j in ours["permutation"])==sorted(tuple(x) for x in tt)
        for idx,(a,b) in enumerate(zip(ours["anchors"],peer["anchors"],strict=True)):
            for key,alias in (("norm","relation_l2"),("base_norm","ordinary_l2"),("dot","dot"),("cosine","cosine"),("ratio","ratio_to_ordinary")):
                assert near(a[key],b[alias]),(idx,key)
            assert near(a["norm"]/aligned[idx]["norm"],b["ratio_to_aligned_norm"])
    assert p.get("identity_rank_interval")==stats["rank"]
    rs=[]
    if stats["rank"] is not None:
        assert near(p["identity_mean_cosine"],stats["identity"])
        assert near(p["identity_minus_derangement_mean"],stats["delta"])
        for name,alias in (("min","derangement_min"),("max","derangement_max"),("median","derangement_median"),("mean","derangement_mean")):
            assert near(p["derangements_score"][name],stats[alias])
        for i in range(4):
            subset=[r["anchors"][i]["norm"]/aligned[i]["norm"] for r in rows if r["n_fixed"]==0]
            desc=dict(min=min(subset),max=max(subset),mean=statistics.mean(subset),median=statistics.median(subset))
            assert all(near(v,p["derangements_norm_ratio_to_identity"][i][k]) for k,v in desc.items())
            rs.append(desc)
    return dict(commit=ref,original_sha256={"gram":gh,"permutation":ph,"prior":prior_hash,"per_anchor":hashes},
                articles=articles,eigenvalues=bounds,aligned=aligned,
                absolute_aligned_replay_errors_each_R_relative_B_relative_cos_absolute=deltas,
                real=stats,ratios_derangement_to_aligned=rs,
                scores_by_assignment=[dict(assignment=r["permutation"],fixed=r["n_fixed"],mean=r["score"]) for r in rows],
                prior_metric_is_known=True,scalar_constructor_uses_full_parameter_Gram=True,local_model_loads=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit",required=True);parser.add_argument("--path",required=True)
    parser.add_argument("--permutation-path")
    args=parser.parse_args()
    psutil.Process().cpu_affinity([1])
    print(json.dumps(check_field(args.commit,args.path,args.permutation_path),indent=2,sort_keys=True,allow_nan=False))
