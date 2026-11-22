"""Audit a compact peer return without opening weights or teacher-logit arrays."""
import argparse
from itertools import permutations, product
import json
import math
from pathlib import Path

from probe import BATCHES, PROTOCOL, NATIVE, EDGES, CHECKPOINT_SHA, CFG_SHA, load_selected


def ordinal(values):
    bins=[]
    for i,v in sorted(enumerate(values),key=lambda a:a[1]):
        if bins and v-bins[-1][0][1]<=1e-12:
            bins[-1].append((i,v))
        else:
            bins.append([(i,v)])
    rank=[0.]*len(values)
    start=0
    for group in bins:
        end=start+len(group)
        for i,_ in group:
            rank[i]=(start+end+1)/2
        start=end
    return rank


def rank_rho(r,s):
    if r is None or s is None:
        return None
    mid=(len(r)+1)/2
    xx=math.fsum((u-mid)**2 for u in r)
    yy=math.fsum((v-mid)**2 for v in s)
    d=math.fsum((u-v)**2 for u,v in zip(r,s,strict=True))
    return (xx+yy-d)/(2*math.sqrt(xx*yy)) if min(xx,yy)>0 else None


def near(a,b):
    if a is None or b is None:
        assert a is b
    else:
        assert math.isclose(a,b,rel_tol=0,abs_tol=1e-12)


def test_view(observed,rows,layout):
    from bisect import bisect_left,bisect_right

    methods=("native_r1","row_l2_r1","hidden_cosine")
    assert tuple(map(tuple,observed["edge_occurrences"]))==layout
    assert tuple(map(tuple,observed["unique_edges"]))==tuple(dict.fromkeys(layout))
    views={m:[] for m in (*methods,"paired_row_l2_minus_native")}
    direct_list=[]
    permutations_by_window={m:[] for m in views}
    edge_lookup={tuple(edge):k for k,edge in enumerate(EDGES)}
    def selected(values,perm):
        return [values[edge_lookup[tuple(sorted((perm[i],perm[j])))]] for i,j in layout]
    identity=(0,1,2,3)
    for v,row in zip(observed["correlations"],rows,strict=True):
        assert v["batch_index"]==row["batch_index"]
        output=row["js_nats"]
        ordered=ordinal(selected(output,identity))
        assert ordered==v["js_ranks"]
        ranks={}
        for m in methods:
            d=row["dissimilarities"][m]
            ranks[m]=None if d is None else ordinal(selected(d,identity))
            assert ranks[m]==v["rank_vectors"][m]
            val=rank_rho(ranks[m],ordered)
            near(val,v["rank_spearman"][m])
            views[m].append(val)
        direct=rank_rho(ranks["native_r1"],ranks["row_l2_r1"])
        near(direct,v["row_l2_vs_native_spearman"])
        direct_list.append(direct)
        diff=(None if any(views[m][-1] is None for m in methods[:2])
              else views["row_l2_r1"][-1]-views["native_r1"][-1])
        views["paired_row_l2_minus_native"].append(diff)
        each={m:[] for m in views}
        for p in permutations(identity):
            out=ordinal(selected(output,p))
            scores=[rank_rho(ranks[m],out) for m in methods]
            for m,val in zip(methods,scores,strict=True):
                if val is not None:
                    each[m].append(val)
            if scores[0] is not None and scores[1] is not None:
                each["paired_row_l2_minus_native"].append(scores[1]-scores[0])
        for m,vv in each.items():
            permutations_by_window[m].append(vv)
    near(observed["mean_row_l2_vs_native_spearman"],
         None if any(v is None for v in direct_list) else math.fsum(direct_list)/len(rows))
    for name,values in views.items():
        stat=observed["summary"][name]
        paired=name=="paired_row_l2_minus_native"
        mean_key="mean_rho_difference" if paired else "mean_rho"
        if any(v is None for v in values):
            assert stat[mean_key] is None
            continue
        null=permutations_by_window[name]
        if layout==EDGES:
            assert all(len(v)==24 for v in null)
        assert stat["support_counts"]==list(map(len,null)) and stat["two_sided"]==paired
        t=math.fsum(values)
        near(stat[mean_key],t/len(values))
        subset=len(null)//2
        left=[math.fsum(x) for x in product(*null[:subset])]
        right=sorted(math.fsum(x) for x in product(*null[subset:]))
        size=len(left)*len(right)
        if paired and abs(t)<1e-12:
            tail=size
        elif paired:
            edge=abs(t)-1e-12
            tail=sum(bisect_right(right,-edge-x)+len(right)-bisect_left(right,edge-x) for x in left)
        else:
            tail=sum(len(right)-bisect_left(right,t-1e-12-x) for x in left)
        assert stat["tail_count"]==tail and stat["total_endpoint_permutations"]==size
        near(stat["permutation_tail_fraction"],tail/size)


def verify(repo,result):
    assert result["protocol"]==PROTOCOL and tuple(result["batch_indices"])==BATCHES
    assert result["full_vocab_temperature"]==2 and result["natural_logarithms"]
    assert tuple(map(tuple,result["edge_order"]))==EDGES
    assert result["teacher"]["checkpoint_sha256"]==CHECKPOINT_SHA and result["teacher"]["config_sha256"]==CFG_SHA
    assert result["teacher"]["head_tensor_shape"]==[50257,768] and result["teacher"]["head_dtype"]=="torch.float32"
    assert result["head_calls"]==6 and result["logits_raw_bytes"]==4824672
    assert not result["cuda_initialized"] and result["resource"]["math_threads"]==1
    assert all(result[k]==0 for k in ("teacher_transformer_forwards","student_model_loads","optimizer_updates",
                                       "next_token_labels_opened","development_scores"))
    assert len(result["logits_archive_sha256"])==64
    windows,ids=load_selected(repo)
    assert result["cache"]==ids
    from geometry import hidden_distances
    for (b,h,identity),row in zip(windows,result["distance_rows"],strict=True):
        assert row["batch_index"]==b and row["identity"]==identity and len(row["teacher_logits_sha256"])==64
        assert len(row["js_nats"])==6 and all(math.isfinite(v) and 0<=v<=math.log(2) for v in row["js_nats"])
        other,_=hidden_distances(h)
        for name,dist in other.items():
            if dist is None:
                assert row["dissimilarities"][name] is None
            else:
                for a,v in zip(dist,row["dissimilarities"][name],strict=True):
                    near(a,v)
        if b==BATCHES[0]:
            assert row["parity"]["max_abs_probability_js"]<=1e-12
            for name in ("native_r1","row_l2_r1"):
                assert row["parity"][name]["dense_fidelity_error"]<=1e-12
                assert row["parity"][name]["native_operation_order_fp32_error"]<=3e-6
    field=result["rank_statistics"]
    test_view(field["all_unique_edges"],result["distance_rows"],EDGES)
    test_view(field["native_duplicate_occurrences"],result["distance_rows"],NATIVE)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--result",type=Path,required=True)
    args=p.parse_args()
    verify(args.repo,json.loads(args.result.read_bytes()))
    print("Compact custody, operator distances, rankings and exact null counts rechecked. JS values are in peer custody.")


if __name__=="__main__":
    main()
