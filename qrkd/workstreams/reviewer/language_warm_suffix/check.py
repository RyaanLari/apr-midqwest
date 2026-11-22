"""Independent warm checkpoint, continuation tape and paired article arithmetic."""
from decimal import Decimal,localcontext
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import unicodedata

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"language_coverage"))
from audit import anchors,EDGE,group4,digest,contrast,CUSTODY,SENSITIVITY
from tokenizers import Tokenizer

PACK="7af63038322769c6aa2980b8f25debd28cc03484:handoff/language-minilm-v1/peer/w2-warm-r1-pre/"
REG="03e3d246145dbdf5ef33ee3b87bba7ab2506f6b8:research/protocols/W2-WARM-R1-SUFFIX-registration.json"

def blob(ref):
    return subprocess.check_output(["git","show",ref])

def info(ref):
    return json.loads(blob(ref))

def tape(root):
    reg=info(REG)["model_and_tokens"]
    corpus=(root/"artifacts/proto001-wikitext-articles-v2/wikitext2.train.jsonl").read_bytes()
    tokenizer=(root/"artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json")
    assert hashlib.sha256(corpus).hexdigest()=="07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
    assert hashlib.sha256(tokenizer.read_bytes()).hexdigest()=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    tok=Tokenizer.from_file(str(tokenizer))
    articles={k["document_id"]:k for k in map(json.loads,corpus.splitlines())}
    assert len(articles)==256 and all(k["split"]=="train" for k in articles.values())
    order=sorted(articles)
    random.Random(int(digest(["BASE-002-D1",209837,"batch-order",0])[:16],16)).shuffle(order)
    plan=[];semantic=[]
    for key in order:
        text=unicodedata.normalize("NFC",articles[key]["text"].replace("\r\n","\n").replace("\r","\n"))
        tokens=tok.encode(text,add_special_tokens=False).ids
        first=1
        while first<len(tokens):
            end=min(len(tokens),128 if first==1 else first+64);start=max(0,end-128)
            plan.append(dict(document_id=key,epoch=0,start=start,end=end,first_owned=first,input_token_ids_sha256=digest(tokens[start:end])))
            keys=anchors(key,tokens,start,end,first)
            semantic.append({"owned_targets":end-first,"keys":keys,"pairs":[list(e) for e in EDGE if max(e)<len(keys)]})
            first=end
            if len(plan)==1016: break
        if len(plan)==1016: break
    batches,labels=group4(plan),group4(semantic)
    assert len(batches)==254 and digest(batches)==reg["complete_tape_digest"] and digest(batches[:127])==reg["prefix_digest"] and digest(batches[127:])==reg["suffix_digest"]
    return batches[127:],labels[127:]

def check(root):
    reg=info(REG)
    assert hashlib.sha256(blob(REG)).hexdigest()=="5196c7ebc8f28ad048207473933c0956721387f0712fe2a02dde90bb60a3391a"
    cp=info(PACK+"native/checkpoint-identity.json");r=info(PACK+"native/result.json");s=info(PACK+"native/tape.json")
    assert (cp["archive_sha256"],cp["archive_bytes"],cp["student_tensor_sha256"])==tuple(reg["model_and_tokens"][k] for k in ("plain_prefix_checkpoint_sha256","plain_prefix_checkpoint_bytes","plain_prefix_model_sha256"))
    assert cp["archive_sha256"]==r["source_checkpoint_sha256_after"] and cp["seed"]==209837 and cp["step"]==127 and cp["owned"]==32976 and cp["step_counter_range"]==[127,127]
    assert cp["state_slot_count"]==cp["unique_parameter_tensors"]==76 and cp["unique_parameter_elements"]==30339456
    assert cp["optimizer_settings"]=={"lr":5e-5,"betas":[.9,.999],"eps":1e-8,"weight_decay":.01}
    assert cp["historical_AMP_scaler"]=={"scale":65536.,"backoff_factor":.5,"growth_factor":2.,"growth_interval":2000,"_growth_tracker":127}
    assert not cp["cuda_initialized"] and cp["cuda_rng_digest_only"] and r["real_optimizer_steps"]==r["development_scores"]==0
    b,g=tape(root)
    ratios=[];angles=[]
    for i,a in enumerate(r["anchors"]):
        assert info(PACK+f"native/anchor-{128+i}.json")==a and a["scientific_step"]==128+i and a["frozen_model_step"]==127
        assert a["batch_sha256"]==s["batch_sha256"][i]==digest(b[i])
        assert [v["owned_targets"] for v in g[i]]==a["owned_B1"] and a["first_window_keys"]==g[i][0]["keys"] and a["first_window_pairs"]==g[i][0]["pairs"]
        assert math.isclose(a["ordinary_loss"],(a["CE_sum"]+a["T2_scaled_KL_sum"])/(2*a["owned_B4"]),rel_tol=1e-12)
        u,v=[math.sqrt(math.fsum(l[k]**2 for l in a["layers"].values())) for k in ("ordinary_l2","relation_lambda4_l2")]
        dot=math.fsum(l["dot"] for l in a["layers"].values())
        assert all(math.isclose(a["full"][k],x,rel_tol=1e-10,abs_tol=1e-12) for k,x in (("ordinary_l2",u),("relation_lambda4_l2",v),("dot",dot),("signed_cosine",dot/(u*v))))
        ratios.append(v/u);angles.append(dot/(u*v))
    assert math.isclose(statistics.median(ratios),reg["basis"]["probe_median_weighted_norm_ratio"],rel_tol=1e-12) and sum(x>0 for x in angles)==4
    n=sum(k["owned_targets"] for group in g for k in group)
    paircount=sum(len(group[0]["pairs"]) for group in g)
    assert len(g)==127 and n==32779
    return {"registered_plan":REG,"prior_probe":PACK,"checkpoint":cp["archive_sha256"],"archive_bytes":cp["archive_bytes"],
            "cpu_restoration_claim":cp["rng_to_restore"],"saved_rng":cp["saved_RNG"],"frozen_prefix_counters":127,
            "suffix_roster_sha256":digest(b),"suffix_updates":len(g),"suffix_windows":4*len(g),"owned_suffix_per_arm":n,
            "sparse_occurrences_on_r1_suffix":paircount,"per_batch_sparse_counts":{str(k):sum(len(x[0]["pairs"])==k for x in g) for k in sorted({len(x[0]["pairs"]) for x in g})},
            "first_four_layer_reconstructed_ratios":ratios,"first_four_signed_cosines":angles,"median":statistics.median(ratios),"new_model_evaluations":0}

def outcome(kd,r1):
    pop=info(CUSTODY);s=info(SENSITIVITY)["ordered_sensitivity_ids"]
    from compare_endpoint import totals
    def verified(value):
        assert value["step"]==254
        # Shared scorer validates step-127 packets on its original study, use
        # only its article sufficient-statistic checks after validating global step.
        return totals(dict(value,step=127),pop)
    base,new=verified(kd),verified(r1)
    owners={r["document_id"]:r["owned_targets"] for r in pop["cases"]}
    assert len(owners)==28 and sum(owners[k] for k in s)==115741 and len(s)==26
    res={}
    for key,ids in [("primary",list(owners)),("span_sensitivity",s)]:
        row=contrast(ids,owners,new,base,True)
        row["leave_one_out_by_article"]={k:math.fsum(new[j]-base[j] for j in ids if j!=k)/(row["owned"]-owners[k]) for k in ids}
        res[key]=row
    with localcontext() as ctx:
        ctx.prec=100
        values=[Decimal.from_float(new[k])-Decimal.from_float(base[k]) for k in owners]
        total=sum(values)
        res["meets_registered_condition"]=total<=Decimal("-.02")*sum(owners.values()) and all(total-v<0 for v in values)
    return res

if __name__=="__main__":
    Path(sys.argv[2]).write_bytes((json.dumps(check(Path(sys.argv[1])),indent=2,allow_nan=False)+"\n").encode())
