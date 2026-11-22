"""Replay the 209837 train-only tape and count the paired exposure change."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import unicodedata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "language_efficiency_cost"))
import account
from tokenizers import Tokenizer

WITNESS = "7dd2a886b49a86a84fb9e85192890e6cdd91c1a7"
GPU = "b37aacd48f5e233efd6f5584a00905dde00c9776"
GRAPH = ((0, 1), (1, 2), (0, 1), (2, 3))


def read_inputs(canonical):
    witness = json.loads(account.blob(WITNESS, "workstreams/experiments/language_utility/analysis/training-witness.json"))
    reg = json.loads(account.blob(account.NATIVE, "configs/experiments/base002_registration.json"))
    for name in ("comparative_language_train", "language_training", "features", "baselines", "comparative_relations"):
        account.blob(account.NATIVE, f"src/qrkd/{name}.py")
    fixture = canonical/"artifacts"
    tokenizer = Tokenizer.from_str(account.checked(fixture/"spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json",
                                                  witness["tokenizer_sha256"]).decode())
    data = account.checked(fixture/"proto001-wikitext-articles-v2/wikitext2.train.jsonl", witness["fit_payload_sha256"])
    docs = {}
    for line in data.splitlines():
        d = json.loads(line)
        assert d["split"] == "train" and d["document_id"] not in docs
        text = unicodedata.normalize("NFC", d["text"].replace("\r\n","\n").replace("\r","\n"))
        docs[d["document_id"]] = tokenizer.encode(text, add_special_tokens=False).ids
    assert len(docs) == 256 and witness["approved_seed"] == 209837
    tape = account.plan(docs, reg, witness["approved_seed"])
    assert account.digest(tape) == witness["native_tape_sha256"] and len(tape) == 127
    return tape, docs, witness


def graph_size(anchors):
    return [e for e in GRAPH if e[1] < len(anchors)]


def census(tape, docs, witness):
    records, seen, base_owned = [], set(), set()
    native_relations, all_relations = [], []
    for step,(batch,signature) in enumerate(zip(tape, witness["steps"],strict=True),1):
        valid = sum(w["end"] - w["first_owned"] for w in batch)
        assert len(batch) == 4 and valid == signature["owned_targets"]
        assert account.digest(batch) == signature["batch_sha256"] and signature["step"] == step
        identities = []
        for slot,w in enumerate(batch):
            doc = w["document_id"]
            first, start, end = w["first_owned"], w["start"], w["end"]
            identity = account.relation([w],docs)
            anchors = [key["offset"] for key in identity["keys"]]
            edges = graph_size(anchors)
            assert list(map(list,edges)) == identity["pairs"] and len(set(anchors))==len(anchors)
            identity["triples"] = [list(t) for t in ((0,1,2),(1,2,3)) if t[2]<len(anchors)]
            rhash = account.digest(identity)
            if slot==0:
                assert rhash==signature["relation_sha256"] and len(edges)==signature["pair_occurrences"]
                native_relations.append(rhash)
            identities.append(rhash)
            # Use owned target [first,end), hence predictor [first-1,end-1). Exclude duplicated left context.
            owned = {(doc,i) for i in range(first-1,end-1)}
            assert not (base_owned & owned)
            base_owned.update(owned)
            assert all((doc,i) in owned and i+1<end and start<=i for i in anchors)
            assert all(i != j and anchors[i] < anchors[j] for i,j in edges)
            corners = {(doc,anchors[idx]) for edge in edges for idx in edge}
            assert not (seen & corners)
            seen.update(corners)
            assert all(k["document_id"]==doc and k["token_id"]==docs[doc][k["offset"]] for k in identity["keys"])
            records.append(dict(step=step,slot=slot,article=doc,article_token_length=len(docs[doc]),start=start,end=end,
                                first_target=first,anchors=anchors,pairs=len(edges),relation_sha256=rhash))
        all_relations.append(identities)
    assert account.digest(native_relations)==witness["ordered_relation_digest_list_sha256"]
    assert len(base_owned)==witness["total_owned_fit_targets"]
    return records,account.digest(all_relations)


def summarize(rows):
    a,temporal,offsets,quartiles,lengths,distances,degrees,mask,local_owned = (Counter() for _ in range(9))
    windows=eligible=owned=anchors=pairs=distinct=0
    role_predictions,role_edges=set(),set()
    for r in rows:
        doc,start,end,first,arlen,ps=(r[k] for k in ("article","start","end","first_target","article_token_length","anchors"))
        edge=graph_size(ps)
        endpoints=Counter(i for e in edge for i in e)
        windows+=1
        eligible+=bool(edge)
        owned+=end-first
        anchors+=len(ps)
        pairs+=len(edge)
        distinct+=len(set(edge))
        mask["context_positions"]+=end-start
        mask["masked_predictors"]+=(end-start-1)-(end-first)
        mask["owned_predictors"]+=end-first
        mask["right_padding"]+=128-(end-start)
        mask["final_no_target"]+=1
        lengths[end-first]+=1
        for b in range(first-1,end-1):
            quartiles["base:"+str(min(3,4*b//(arlen-1)))]+=1
            local_owned[b-start]+=1
        for index,n in endpoints.items():
            pos=ps[index]
            assert (doc,pos) not in role_predictions
            role_predictions.add((doc,pos))
            degrees[n]+=1
            offsets["unique:"+str(pos-start)]+=1
            offsets["incidence:"+str(pos-start)]+=n
            quartiles["unique:"+str(min(3,4*pos//(arlen-1)))]+=1
            quartiles["incidence:"+str(min(3,4*pos//(arlen-1)))]+=n
        for i,j in edge:
            distances[ps[j]-ps[i]]+=1
            role_edges.add((doc,ps[i],ps[j]))
        a[doc]+=len(edge)
        temporal["initial_windows"]+=first==1
        temporal["initial_with_pairs"]+=bool(edge) and first==1
        temporal["last_in_article_windows"]+=end==arlen
        temporal["last_in_article_with_pairs"]+=bool(edge) and end==arlen
    assert distinct==len(role_edges) and sum(degrees.values())==len(role_predictions)
    return dict(windows=windows,eligible=eligible,owned=owned,selected_anchors=anchors,unique_predictor_rows=len(role_predictions),
                pair_occurrences=pairs,unique_pairs=distinct,repeated_pair_occurrences=pairs-distinct,
                articles_with_edges=sum(n>0 for n in a.values()),article_pair_occurrences=a,edge_degree_histogram=degrees,
                article_quartiles=quartiles,window_offsets=offsets,owned_context_offset_histogram=local_owned,
                pair_distance_histogram=distances,train_window_owned_size_histogram=lengths,mask=mask,article_boundary=temporal)


def tv(a,b):
    return sum(abs(a[k]/a.total()-b[k]/b.total()) for k in set(a)|set(b))/2


def differences(native,full,rows):
    def select(c,prefix):
        return Counter({k.split(":")[1]:n for k,n in c.items() if k.startswith(prefix+":")})
    def prob_bounds(c):
        x=sorted(c.values())
        return [x[0],statistics.median(x),x[-1]]
    article_edge_native=native["article_pair_occurrences"]
    article_edge_all=full["article_pair_occurrences"]
    articles={}
    for doc in sorted(article_edge_all):
        a=[r for r in rows if r["article"]==doc]
        b=[r for r in a if r["slot"]==0]
        articles[doc]=dict(base_windows=len(a),base_owned=sum(r["end"]-r["first_target"] for r in a),
                           native_windows=len(b),native_pairs=article_edge_native[doc],all_pairs=article_edge_all[doc])
    assert not (set(article_edge_native)-set(article_edge_all))
    share=Counter({d:article_edge_native[d]/n for d,n in article_edge_all.items() if n})
    return dict(article_table=articles,article_pair_share_native_over_all_range_median_range=prob_bounds(share),
                total_variation_native_vs_all=dict(article_by_edge=tv(article_edge_native,article_edge_all),
                    article_quartile_by_unique_anchor=tv(select(native["article_quartiles"],"unique"),
                                                         select(full["article_quartiles"],"unique")),
                    local_predictor_offset_by_unique_anchor=tv(select(native["window_offsets"],"unique"),
                                                               select(full["window_offsets"],"unique"))))


def check_mean():
    # A scalar parameter t controls distinct synthetic Huber residuals r_j=t*x_j within (-1,1).
    from fractions import Fraction as F
    from itertools import chain
    groups=[(),(F(1,8),F(1,8)),(F(1,4),F(2,4),F(1,4)),(F(1,2),F(1,4),F(1,2),F(1,8))]
    n=sum(map(len,groups))
    def value_grad(xs):
        m=sum(v*v for v in xs)/len(xs)
        return m/2,m
    pooled=value_grad(tuple(chain.from_iterable(groups)))
    by_group=[value_grad(g) if g else (0,0) for g in groups]
    weighted=tuple(sum(F(len(g),n)*k[j] for g,k in zip(groups,by_group)) for j in range(2))
    uniform=tuple(sum(k[j] for g,k in zip(groups,by_group) if g)/3 for j in range(2))
    ht=tuple(sum(4*F(len(g),n)*k[j] for g,k in zip(groups,by_group))/4 for j in range(2))
    assert pooled==weighted==ht and pooled!=uniform
    assert [len(graph_size(tuple(range(z)))) for z in range(5)]==[0,0,2,3,4]
    return dict(counts=[len(g) for g in groups],pooled_value_gradient=list(map(str,pooled)),
                naive_mean_of_eligible_row_means=list(map(str,uniform)),uniform_one_row_ht_expectation=list(map(str,ht)))


def calculation(canonical):
    tape,docs,witness=read_inputs(canonical)
    rows,all_digest=census(tape,docs,witness)
    slots=[summarize([r for r in rows if r["slot"]==i]) for i in range(4)]
    full=summarize(rows)
    exposure=differences(slots[0],full,rows)
    hist=Counter(sum(r["pairs"] for r in rows if r["step"]==s) for s in range(1,128))
    gpu=json.loads(account.blob(GPU,"workstreams/reviewer/language_efficiency/gpu_report.json"))
    panels={x["panel"]:x["wall_candidate_ms"] for x in gpu["micro"] if x["candidate"]=="trig_r1"}
    s4=panels["published_first_row_4_pairs"]
    extra=full["eligible"]-slots[0]["eligible"]
    wire=4
    plus_pairs=full["pair_occurrences"]-slots[0]["pair_occurrences"]
    plus_rows=full["unique_predictor_rows"]-slots[0]["unique_predictor_rows"]
    cost=dict(additional_eligible_microbatches=extra,extra_pairs_per_role=plus_pairs,
              extra_projected_raw_rows_per_role=plus_rows,
              two_role_extra_source_scalar_reads=plus_rows*(384+768),two_role_extra_cos_factors_no_reuse=2*wire*plus_pairs,
              two_role_extra_cos_factors_within_window_reuse=2*wire*(full["unique_pairs"]-slots[0]["unique_pairs"]),
              student_VJP_only_measured_ms=panels,standalone_student_only_ms_per_extra_B1_scenario=extra*s4,
              full_native_R1_measured_s=gpu["whole_steps"]["trig_r1"]["wall_s"],measured_full_step_fixture_owned=319,
              factorized_variant_full_step_measurements=0)
    return rows,dict(seed=witness["approved_seed"],native_tape_sha256=witness["native_tape_sha256"],
                     native_relation_digest=witness["ordered_relation_digest_list_sha256"],all_row_relation_digest=all_digest,
                     native=slots[0],all_rows=full,per_physical_slot=slots,all_row_step_pair_count_histogram=hist,
                     exposure=exposure,cost=cost,loss_normalization_fixture=check_mean(),source_sha256=account.SOURCES,
                     model_calls=0,dev_access=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    rows,result=calculation(args.canonical)
    ledger=b"".join((json.dumps(row,separators=(",",":"),sort_keys=True)+"\n").encode() for row in rows)
    result["window_ledger_sha256"]=account.sha(ledger)
    (args.out/"windows.jsonl").write_bytes(ledger)
    (args.out/"counts.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",
                                         encoding="utf-8",newline="\n")
