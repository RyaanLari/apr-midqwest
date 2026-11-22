"""Independently reconstruct all master seeds, within-pair RNGs, arm orders and fixed tape."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

SUFFIX=":workstreams/tensor_networks/language_small_effect_roster/"
ROSTER="139f918c2803b6510c646f822b76e91fe64e1165"+SUFFIX
REG="3b90f2a:research/protocols/W2-SMALL-R1-P8-registration.json"
def git(ref):return subprocess.check_output(["git","show",ref])
def h(x):return hashlib.sha256(x).hexdigest()
def jhash(x):return h(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8"))

def replay(canonical):
    raw=git(ROSTER+"roster.json"); prior=git(ROSTER+"prior_seeds.json")
    r=json.loads(raw); blocked=json.loads(prior);g=json.loads(git(REG))
    deny=blocked["positive_31bit_denylist"]
    assert len(deny)==len(set(deny))==500 and {209837,209849,104729,104759}.issubset(deny)
    assert jhash(deny)==blocked["denylist_sha256"]==r["denylist_sha256"]
    assert h(raw)=="a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0"
    data={k:v for k,v in r.items() if k!="roster_sha256"}
    assert jhash(data)==r["roster_sha256"]=="fa50b06b4be86bf9bf4c20eed977b28d04570f109c01a4e82e8ecc1a2786cc18"
    assert g["id"]==r["study_id"] and g["fixed_inputs"]["fixed_tape_seed"]==r["fixed_data_seed"]==209837
    used=set(deny);substreams=set();stages={}
    for stage,count in (("pilot",8),("confirmation",72)):
        first=[]
        assert len(r[stage])==count
        for idx,x in enumerate(r[stage],1):
            pre="W2-SMALL-R1-P8\nv1\n"
            retry=0
            while True:
                bits=h((pre+f"master\n{stage}\n{idx}\n{retry}").encode())
                master=int(bits[:8],16)&0x7fffffff
                if master and master not in used:break
                retry+=1
            used.add(master)
            block=(idx+1)//2;bit=int(h((pre+f"arm-order\n{stage}\n{block}").encode())[:2],16)%2
            order=["ordinary_kd","row_l2_sparse_r1"]
            if (idx%2)==bit:order.reverse()
            expected={"stage":stage,"index":idx,"master_seed":master,"retry":retry,"arm_order":order}
            for label in ("initialization","dropout"):
                u=int(jhash(["BASE-002-D1",master,label,0])[:16],16)
                assert u not in substreams; substreams.add(u);expected[label+"_seed"]=u
            assert x==expected
            first.append(order[0])
        assert all(first[i]!=first[i+1] for i in range(0,count,2))
        stages[stage]={"n":count,"ordinary_first":first.count("ordinary_kd"),"L2_first":first.count("row_l2_sparse_r1"),
                       "perfect_counterbalance_every_even_prefix":True,"seeds":[x["master_seed"] for x in r[stage]]}
    assert len(substreams)==160 and len(used-set(deny))==80
    # Re-tokenize only the signed original 256 fitting articles; all cohort scores remain inaccessible.
    other=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(other/"language_coverage"))
    from audit import fit_reference
    groups,sem=fit_reference(canonical)
    assert len(groups)==127 and sum(w["owned_targets"] for g0 in groups for w in g0)==32976
    sparse_occurrences=sum(len(g0[0]["pairs"]) for g0 in groups)
    assert sparse_occurrences==507
    firsts=[w for g0 in groups for w in g0]; assert len(firsts)==508
    owners={(w["window_epoch"],w["document_id"],pos) for w in firsts for pos in range(w["first_owned"],w["window_end"])}
    assert len(owners)==32976
    return {"roster_ref":ROSTER+"roster.json","roster_file_sha256":h(raw),"roster_object_sha256":r["roster_sha256"],"denylist_file_sha256":h(prior),
            "all_prior_masters_custodied":len(deny),"distinct_uint64_substreams_reconstructed":len(substreams),"stages":stages,
            "fit_only_tokens_resolved":len(owners),"fitting_logical_B4s":len(groups),"first_B1_ordered_edges_per_candidate_fit":sparse_occurrences,
            "all_window_semantic_digest":sem,"outcome_access":False}

if __name__=="__main__":
    Path(sys.argv[2]).write_bytes((json.dumps(replay(Path(sys.argv[1])),indent=2)+"\n").encode())
