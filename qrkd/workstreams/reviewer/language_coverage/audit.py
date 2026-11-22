"""Independent coverage and outcome reader using fit tokens and returned article sufficient statistics."""
from collections import Counter
from decimal import Decimal, localcontext
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import unicodedata
import zipfile

from tokenizers import Tokenizer

OTHER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OTHER / "language_minilm"))
from compare_endpoint import CUSTODY, SENSITIVITY, UTILITY, BASE_PATH, contrast, digest, totals
from native_journals import ARCHIVE, TAPE

RELEASE = "4c7661b48edc4e386a1eb4380337adbfc47b6063:handoff/language-pair-coverage-v1/"
MINI = "60247d2890fbd111804587aaef48964ec46e4a77:handoff/language-minilm-v1/peer/recovery/trials/causal_minilm/endpoint-0127.json"
ARM = "covered_trig_r1"
EDGE = [(0,1),(1,2),(0,1),(2,3)]


def git(spec):
    return subprocess.check_output(["git", "show", spec])


def group4(rows):
    return [rows[i:i+4] for i in range(0,len(rows),4)]


def anchors(article, tokens, start, end, first):
    n = end - first
    p0 = first-1
    if n < 4:
        select = range(p0,end-1)
    else:
        width=end-start
        candidates=[start+1,start+width//3,start+(2*width)//3,end-2]
        select=candidates if min(candidates)>=p0 and len(set(candidates))==4 else [
            p0+j*(n-1)//3 for j in range(4)]
    return [{"sample_id":f"0/{article}/{start}-{end}", "document_id":article, "offset":j,
             "token_id":tokens[j]} for j in select]


def fit_reference(root):
    source=(root/"artifacts/proto001-wikitext-articles-v2/wikitext2.train.jsonl").read_bytes()
    tf=root/"artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json"
    assert sha256(source).hexdigest()=="07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
    assert sha256(tf.read_bytes()).hexdigest()=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    tok=Tokenizer.from_file(str(tf))
    docs={x["document_id"]:x for x in map(json.loads,source.splitlines())}
    keys=sorted(docs)
    assert len(keys)==256 and all(d["split"]=="train" for d in docs.values())
    random.Random(int(digest(["BASE-002-D1",209837,"batch-order",0])[:16],16)).shuffle(keys)
    windows=[]
    plan=[]
    for key in keys:
        text=unicodedata.normalize("NFC",docs[key]["text"].replace("\r\n","\n").replace("\r","\n"))
        ids=tok.encode(text,add_special_tokens=False).ids
        first=1
        while first<len(ids) and len(windows)<508:
            end=min(128 if first==1 else first+64, len(ids))
            start=max(0,end-128)
            semantic=anchors(key,ids,start,end,first)
            pairs=[list(p) for p in EDGE if max(p)<len(semantic)]
            windows.append({"document_id":key,"window_epoch":0,"window_start":start,"window_end":end,
                            "first_owned":first,"owned_targets":end-first,"keys":semantic,"pairs":pairs})
            plan.append({"document_id":key,"epoch":0,"start":start,"end":end,"first_owned":first,
                         "input_token_ids_sha256":digest(ids[start:end])})
            first=end
        if len(windows)==508:
            break
    assert digest(group4(plan))==TAPE
    groups=group4(windows)
    identity=digest([[digest({"keys":x["keys"],"pairs":x["pairs"],"triples":[list(t) for t in ((0,1,2),(1,2,3)) if max(t)<len(x["keys"])]})
                      for x in batch] for batch in groups])
    assert identity=="e5f115bfaaaef3ff2c19e6e3b2677aeb27b4b9a9fa358859c10bec7987b3a36b"
    return groups,identity


def fit_check(history,groups):
    with zipfile.ZipFile(io.BytesIO(git(ARCHIVE))) as old:
        sparse=list(map(json.loads,old.read("W2-LU1-R1/candidate_trig_r1/optimizer-steps.jsonl").splitlines()))
    assert len(history)==len(groups)==len(sparse)==127
    counts=Counter()
    errors=[]
    rowsum=0
    raws=[]
    step=[]
    oldstep=[]
    measured_outer=[]
    peaks=Counter()
    for i,(entry,batch,prior) in enumerate(zip(history,groups,sparse,strict=True),1):
        v = entry["values"]
        rel=v["relation"]
        totals_here=sum(len(x["pairs"]) for x in batch)
        n=sum(x["owned_targets"] for x in batch)
        rowsum+=n
        assert entry["step"]==entry["charged_global_attempt"]==prior["step"]==i
        assert entry["owned_so_far"]==prior["owned_so_far"]==rowsum
        assert rel["native_family"]=="trig_r1" and rel["coefficient"]==4 and rel["total_occurrences"]==totals_here
        assert v["valid_targets"]==n and v["optimizer_applied"] is True and v["scale_after"]>=v["scale_before"]>0
        sums=[]
        for j,(record,expect) in enumerate(zip(rel["rows"],batch,strict=True)):
            assert all(record[k]==a for k,a in expect.items()) and record["physical_row"]==j
            m=len(expect["pairs"])
            assert record["occurrence_count"]==m and record["logical_occurrence_count"]==totals_here
            assert record["occurrence_weight"]==m/totals_here
            loss=record["raw_mean_huber"]
            assert math.isfinite(loss) and 0<=loss<=.500001
            sums.append(m*loss)
            counts["windows"]+=1
            counts["occurrences"]+=m
            counts["repeated_occurrences"]+=m-len(set(map(tuple,expect["pairs"])))
        assert prior["values"]["relation"]["keys"]==batch[0]["keys"]
        assert prior["values"]["relation"]["pairs"]==batch[0]["pairs"]
        if i==1:
            assert [v[t] for t in ("task_ce_sum","kd_sum")]==[3482.75341796875,2587.0029296875]
            assert rel["rows"][0]["raw_mean_huber"]==prior["values"]["relation"]["raw_losses"]["relation"]
        pooled=math.fsum(sums)/totals_here
        assert math.isclose(pooled,rel["raw_pooled_mean_huber"],abs_tol=1e-14) and pooled>0
        assert math.isclose(pooled*4,rel["weighted_pooled_huber"],abs_tol=1e-14)
        errors.append(abs((.5*v["task_ce_sum"]+.5*v["kd_sum"])/n+4*pooled-v["objective"]))
        raws.append(pooled)
        step.append(v["synchronized_complete_step_wall_s"])
        oldstep.append(prior["wall_s"])
        measured_outer.append(entry["wall_s"])
        for k in ("allocated","reserved"):
            mem=v["gpu_memory"]
            assert mem["peak_bytes"][k]-mem["baseline_bytes"][k]==mem["peak_delta_bytes"][k]>=0
            peaks[k]=max(peaks[k],mem["peak_bytes"][k])
        counts["sparse_occurrences"]+=len(batch[0]["pairs"])
    assert max(errors)<1e-6 and rowsum==32976 and min(step)>0
    assert counts=={"windows":508,"occurrences":2030,"repeated_occurrences":508,"sparse_occurrences":507}
    return {"counts":dict(counts),"fit_owned":rowsum,"applied":len(history),"positive_pooled_losses":sum(x>0 for x in raws),
            "max_objective_error":max(errors),"pooled_huber_range":[min(raws),max(raws)],
            "peak_gpu_memory_bytes":dict(peaks),"complete_step_wall_sum_s":math.fsum(step),
            "expanded_outer_update_wall_sum_s":math.fsum(measured_outer),"sparse_outer_update_wall_sum_s":math.fsum(oldstep),"complete_step_wall_median_s":statistics.median(step),
            "sparse_outer_update_wall_median_s":statistics.median(oldstep),
            "paired_outer_update_wall_median_difference_s":statistics.median(x-y for x,y in zip(measured_outer,oldstep)),
            "initial_shared_student":{"sparse_raw_huber":sparse[0]["values"]["relation"]["raw_losses"]["relation"],
                                      "expanded_pooled_raw_huber":raws[0]}}


def comparisons(endpoint):
    custody=json.loads(git(CUSTODY))
    exclude=json.loads(git(SENSITIVITY))
    count={a["document_id"]:a["owned_targets"] for a in custody["cases"]}
    full=list(count)
    span=exclude["ordered_sensitivity_ids"]
    assert len(full)==28 and len(span)==26 and sum(count[i] for i in span)==115741
    actual=totals(endpoint,custody)
    controls={a:json.loads(git(f"{UTILITY}:{BASE_PATH}/{a}/endpoint-0127.json"))
              for a in ("ordinary_kd","candidate_trig_r1","registered_trig_r1")}
    controls["sparse_minilm"]=json.loads(git(MINI))
    out={}
    for arm, control in controls.items():
        old=totals(control,custody)
        sub={}
        for key,ids in [("primary",full),("span_sensitivity",span)]:
            effect=contrast(ids,count,actual,old,key=="primary")
            diffs={i:actual[i]-old[i] for i in ids}
            effect["leave_one_out_by_article"]={i:math.fsum(diffs[j] for j in ids if j!=i)/(effect["owned"]-count[i]) for i in ids}
            lo=effect["leave_one_out_by_article"].values()
            assert max(abs(x-y) for x,y in zip([min(lo),max(lo)],effect["leave_one_article_out_range"]))<1e-13
            sub[key]=effect
        out[arm]=sub
    # Use the input article total floats as exact values for the inclusive 0.02 boundary.
    with localcontext() as ctx:
        ctx.prec=100
        old=totals(controls["ordinary_kd"],custody)
        ds=[Decimal.from_float(actual[k])-Decimal.from_float(old[k]) for k in full]
        s=sum(ds)
        gain=s <= -Decimal(".02")*sum(count.values())
        favorable=all(s-d<0 for d in ds)
    return {"expanded_mean_nll":math.fsum(actual.values())/sum(count.values()),"expanded_ppl":endpoint["perplexity"],
            "differences_expanded_minus_control":out,"next_topology_matched_minilm_trigger":{
                "gain_at_least_point_02_vs_kd":gain,"every_leave_one_out_negative_vs_kd":favorable,
                "eligible":bool(gain and favorable)}}
