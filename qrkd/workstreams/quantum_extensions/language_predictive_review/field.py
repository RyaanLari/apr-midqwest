"""Independent rank/null reconstruction from the returned 36 JS values and cached original FP32 teacher rows."""
import argparse
import hashlib
import json
import math
from pathlib import PurePosixPath
import statistics

import numpy as np
import psutil
from check import (BATCH, EDGES, M, P, VIEWS, corr, features, hidden, independent_counts, module, rank, raw, samples)


def close(x,y,tol=1e-12):
    if x is None or y is None:return x is None and y is None
    return math.isclose(x,y,abs_tol=tol,rel_tol=0.)


def summarize(row,obs,support,two=False):
    if None in obs:
        assert (row.get("mean_rho_difference") if two else row.get("mean_rho")) is None
        return dict(mean=None)
    observed=math.fsum(obs)
    mean=observed/len(obs)
    assert close(mean,row["mean_rho_difference" if two else "mean_rho"])
    assert row["support_counts"]==list(map(len,support))
    assert row["two_sided"]==two
    c,n=independent_counts(support,observed,two)
    assert (c,n)==(row["tail_count"],row["total_endpoint_permutations"])
    mu=statistics.mean([statistics.mean(block) for block in support])
    sd=math.sqrt(math.fsum(statistics.pvariance(block) for block in support))/len(obs)
    assert close(c/n,row["permutation_tail_fraction"]) and close(mu,row["null_mean_rho"]) and close(sd,row["null_sd_mean_rho"])
    return dict(mean=mean,tail_count=c,denominator=n,tail_fraction=c/n,support_count=list(map(len,support)),null_sd=sd)


def review(ref,path):
    payload=raw(ref,path)
    got=json.loads(payload)
    assert got["head_calls"]==6 and got["logits_raw_bytes"]==24*50257*4
    assert all(not got[k] for k in ("cuda_initialized","teacher_transformer_forwards","student_model_loads",
                                     "optimizer_updates","next_token_labels_opened","development_scores"))
    assert got["batch_indices"]==list(BATCH) and got["edge_order"]==list(map(list,EDGES))
    assert got["full_vocab_temperature"]==2. and got["natural_logarithms"]
    assert got["teacher"]["head_tensor_key"] in ("wte.weight","transformer.wte.weight") and got["teacher"]["head_tensor_shape"]==[50257,768]
    assert got["teacher"]["checkpoint_sha256"]=="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
    assert got["resource"]["cpu"]==[8] and got["resource"]["math_threads"]==1
    xs,ids=features()
    hidden_distances={b:hidden(x.astype(float).tolist()) for b,x in xs.items()}
    js={}
    for b,r in zip(BATCH,got["distance_rows"],strict=True):
        assert r["batch_index"]==b and r["identity"]["hidden_sha256"]==ids[b]["data"]
        assert r["identity"]["positions"]==ids[b]["positions"] and r["identity"]["physical_row"]==0
        assert all(k["document_id"]==ids[b]["article"] for k in r["identity"]["keys"])
        j=r["js_nats"]
        assert len(j)==6 and all(math.isfinite(v) and 0<=v<=math.log(2) for v in j)
        for k in M:assert all(close(v,w) for v,w in zip(hidden_distances[b][k],r["dissimilarities"][k],strict=True))
        js[b]=j
        if b==10:
            assert r["parity"]["max_abs_probability_js"]<=1e-12
            for k in M[:2]:
                assert r["parity"][k]["dense_fidelity_error"]<=1e-12
                assert r["parity"][k]["native_operation_order_fp32_error"]<=3e-6
    res={}
    for name,view in VIEWS.items():
        details=got["rank_statistics"][name]
        assert details["edge_occurrences"]==[list(EDGES[i]) for i in view]
        assert details["unique_edges"]==[list(EDGES[i]) for i in dict.fromkeys(view)]
        supports={k:[] for k in (*M,"diff")};scores={k:[] for k in (*M,"diff")};direct=[];window_corr={}
        for b,record in zip(BATCH,details["correlations"],strict=True):
            assert b==record["batch_index"]
            refs=hidden_distances[b]
            ej=rank([js[b][idx] for idx in view])
            assert list(ej)==[2*v for v in record["js_ranks"]]
            perms={}
            ranks={}
            for m in M:
                rv=rank([refs[m][idx] for idx in view])
                assert list(rv)==[2*v for v in record["rank_vectors"][m]]
                rho=corr(rv,ej)
                assert close(rho,record["rank_spearman"][m])
                ranks[m]=rv
                scores[m].append(rho)
                per=samples(refs[m],js[b],view)
                assert len(per)==24 and close(rho,per[0])
                perms[m]=per
                supports[m].append([x for x in per if x is not None])
            direct.append(corr(ranks[M[0]],ranks[M[1]]))
            assert close(direct[-1],record["row_l2_vs_native_spearman"])
            pair=[(q,r) for q,r in zip(perms[M[1]],perms[M[0]],strict=True) if q is not None and r is not None]
            supports["diff"].append([a-z for a,z in pair])
            scores["diff"].append(None if scores[M[0]][-1] is None or scores[M[1]][-1] is None else scores[M[1]][-1]-scores[M[0]][-1])
            window_corr[b]={k:scores[k][-1] for k in M}
        direct_mean=None if None in direct else math.fsum(direct)/6
        assert close(direct_mean,details["mean_row_l2_vs_native_spearman"])
        sums={m:summarize(details["summary"][m],scores[m],supports[m]) for m in M}
        sums["paired_row_l2_minus_native"]=summarize(details["summary"]["paired_row_l2_minus_native"],scores["diff"],supports["diff"],True)
        res[name]=dict(per_window=window_corr,mean_r1_to_row_l2=direct_mean,tests=sums)
    return dict(source=ref+":"+path,sha256=hashlib.sha256(payload).hexdigest(),js_range=[min(map(min,js.values())),max(map(max,js.values()))],
                teacher=got["teacher"],resource=got["resource"],time_s=got["time_s"],
                logits_archive_sha256=got["logits_archive_sha256"],views=res)


def supplemental():
    geometry,_=module("geometry")
    # Small vocabulary head, output row 1: 2*.25 + (-3)*.5 + 4*(-.75) = -4.
    h=np.array([2.,-3.,4.],np.float32)
    weight=np.array([[1.,-.5,.25],[.25,.5,-.75]],np.float32)
    assert (h@weight.T).tolist()==[4.5,-4.]
    # Some permutations restrict the JS values to a single tie group on the training edges.
    js=np.array([1.,1.,0.,0.,1.,0.]);g=np.arange(6.)
    dist={M[0]:g,M[1]:g[::-1],M[2]:g}
    out=geometry.measure([(0,dist,js)])["native_duplicate_occurrences"]
    allowed=[s for s in samples(g,js,VIEWS["native_duplicate_occurrences"]) if s is not None]
    assert 0<len(allowed)<24 and out["summary"][M[0]]["support_counts"]==[len(allowed)]
    paired=[a-b for a,b in zip(samples(g[::-1],js,VIEWS["native_duplicate_occurrences"]),samples(g,js,VIEWS["native_duplicate_occurrences"])) if a is not None and b is not None]
    d=out["summary"]["paired_row_l2_minus_native"]
    assert independent_counts([paired],d["mean_rho_difference"],True)==(d["tail_count"],d["total_endpoint_permutations"])
    return dict(synthetic_vocab_row_one=-4.,synthetic_filtered_endpoint_permutations=len(allowed),possible=24)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit");parser.add_argument("--path")
    args=parser.parse_args()
    psutil.Process().cpu_affinity([1])
    value=supplemental()
    if args.commit:value.update(review(args.commit,args.path))
    print(json.dumps(value,sort_keys=True,indent=2,allow_nan=False))
