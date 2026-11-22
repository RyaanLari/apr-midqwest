"""Audit the immutable full paired table and original neutral controls without the producer reducer."""
from collections import Counter,defaultdict
import hashlib,json,math,statistics,subprocess,sys
from pathlib import Path
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[3]
FINAL="85186887004b798750954582753504515f6075f9"


def blob(path):
    return subprocess.check_output(["git","show",f"{FINAL}:{path}"],cwd=ROOT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def calc(vals):
    avg=statistics.mean(vals)
    delta=t.ppf(.975,len(vals)-1)*statistics.stdev(vals)/math.sqrt(len(vals))
    return {"mean":avg,"ci95":[avg-delta,avg+delta]}


def close(a,b):
    assert abs(a-b)<2e-11*max(1.,abs(a),abs(b)),(a,b)


CI_ERRORS=[]


def checkseries(vals,product):
    assert len(vals)==product["n"] and len(vals)==len(product["values"])
    for x,y in zip(vals,product["values"]): close(x,y)
    actual=calc(vals)
    close(actual["mean"],product["mean"])
    for x,y in zip(actual["ci95"],product["ci95"]):
        CI_ERRORS.append(abs(x-y))
        assert abs(x-y)<2e-8*max(1.,abs(x),abs(y)),(x,y)


def audit(canon):
    directory=canon/"artifacts/apx002-p1-20261122"
    upstream=json.loads(blob("research/evidence/APX-002-P1.json"))
    path="workstreams/tensor_networks/apx002/"
    for name,expected in upstream["tracked_sha256"].items():
        assert sha(blob(path+name))==expected
    files=json.loads(blob(path+"raw_inventory.json"))["files"]
    assert len(files)==151
    for filename,e in files.items():
        item=(directory/filename).read_bytes()
        assert sha(item)==e["sha256"] and len(item)==e["bytes"]
    q=json.loads(blob("configs/experiments/apx002_p1.json"))
    aggregate=json.loads(blob(path+"summary.json"))["cells"]
    domains={}
    counts=Counter()
    seen_groups={}
    bank=canon/"artifacts/BANK-001-B1-WIKITEXT-20261122-R2"
    for partition in ("fit","validation"):
        docs=read(bank/(partition+".prefixes.json"))
        seen_groups[partition]={doc["source_group"] for doc in docs}
        assert len(docs)==len(seen_groups[partition])==24 and all(len(doc["prefix"])==24 for doc in docs)
    assert seen_groups["fit"].isdisjoint(seen_groups["validation"])
    vinput=read(next(directory.glob("vision.process*.json")))["inputs"]
    sel=read(Path(vinput["inputs"]["selected_path"]))
    assert set(sel["train"]).isdisjoint(sel["dev"]) and (len(sel["train"]),len(sel["dev"]))==(8192,2048)
    for domain in ("vision","language"):
        seeds=q[domain+"_seeds"]
        arms=q["full_arms"]+(q["short_arms"] if domain=="vision" else [])
        rows={}
        for seed in seeds:
            tape=read(directory/f"{domain}.{seed}.tape.json")
            if domain=="vision":
                used=[i for step in tape["steps"] for i in step["ids"]]
                assert len(used)==len(set(used))==2048 and set(used)<=set(sel["train"])
            else:
                used=[i for batch in tape["fit_doc_indices"] for i in batch]
                assert len(used)==len(set(used))==16 and 0<=min(used)<=max(used)<24
            init=set()
            for depth in q["kernels"]:
                for arm in arms:
                    u=read(directory/f"{domain}.{seed}.{depth}.{arm}.json")
                    assert (u["seed"],u["arm"],u["kernel"],u["domain"])==(seed,arm,depth,domain)
                    assert u["commit"]==upstream["execution_commit"] and u["tape_hash"]==tape["hash"] and u["status"]=="complete"
                    n=q[domain+"_steps"] if arm in q["full_arms"] else q["short_steps"]
                    assert n==u["intended_steps"]==u["completed_steps"]==len(u["updates"])
                    init.add(u["init"])
                    for i,z in enumerate(u["updates"],1):
                        assert i==z["step"] and z["pairs"]==(32 if domain=="vision" else 16)
                        if domain=="language": close(z["base_loss"],z["ce"])
                        if domain=="vision":
                            assert abs(z["base_loss"]-.5*(z["ce"]+z["kd"]))<1e-6
                        close(z["objective"],z["base_loss"]+.025*z["relation_loss"])
                    for d in u["dev"].values():
                        if domain=="vision":
                            assert d["examples"]==2048 and d["development_ids_sha256"]==vinput["inputs"]["id_hashes"]["dev"]
                            close(d["correct"]/d["examples"],d["accuracy"])
                        else:
                            assert d["tokens"]==552
                            close(d["nll_sum"]/d["tokens"],d["nll"])
                            close(math.exp(d["nll"]),d["ppl"])
                    counts["arm_records"]+=1
                    counts["actual_updates"]+=n
                    rows[seed,depth,arm]=u
                dense,cap=[rows[seed,depth,a] for a in ("dense","cap2")]
                assert dense["last_fingerprint"]==cap["last_fingerprint"]
                for step,rec in dense["milestones"].items():
                    assert rec["fingerprint"]==cap["milestones"][step]["fingerprint"]
                    assert cap["milestones"][step]["comparisons"]["adam_update"]["l2_difference"]==0
                counts["matched_final_cap2"]+=1
            assert len(init)==1
        for depth in q["kernels"]:
            for arm in arms:
                key=f"{domain}.{depth}.{arm}"
                report=aggregate[key]
                n=q[domain+"_steps"] if arm in q["full_arms"] else q["short_steps"]
                metric="accuracy" if domain=="vision" else "nll"
                samples=[rows[seed,depth,arm] for seed in seeds]
                ds=[rows[seed,depth,"dense"] for seed in seeds]
                scores=[s["dev"][str(n)][metric] for s in samples]
                delta=[v-d["dev"][str(n)][metric] for v,d in zip(scores,ds)]
                checkseries(scores,report["final_quality"])
                checkseries(delta,report["quality_delta"])
                initial=[s["milestones"]["1"]["comparisons"] for s in samples]
                for name in ("student_pairs","teacher_pairs","native_relation_vjp","objective_gradient","adam_update","native_vjp_cosine"):
                    cmp="native_relation_vjp" if name=="native_vjp_cosine" else name
                    field="cosine" if name=="native_vjp_cosine" else "max_abs" if name.endswith("pairs") else "relative"
                    checkseries([r[cmp][field] for r in initial],report["initial_native_and_update"][name])
                for threshold,nums in report["quality_tolerances"].items():
                    assert nums==[sum(abs(v)<=float(threshold) for v in delta),len(delta)]
                ratio=[sum(z["wall"] for z in s["updates"])/sum(z["wall"] for z in d["updates"][:n]) for s,d in zip(samples,ds)]
                checkseries(ratio,report["step_cost"]["paired_wall_ratio_vs_dense"])
                domains[key]={"n":len(delta),"paired_effects":delta,"conditional_ci":calc(delta),
                              "first_adam_relative_mean":statistics.mean(r["adam_update"]["relative"] for r in initial)}
    neutral=[]
    for r in json.loads(blob(path+"matched_kd.json")):
        folder=Path(r["role_raw_path"])
        evidence=read(folder/"receipt.json")
        setup=read(folder/"setup.json")
        assert sha((folder/"student.latest.pt").read_bytes())==evidence["checkpoint_sha256"]==r["checkpoint_sha256"]
        assert sha((folder/"receipt.json").read_bytes())==r["receipt_sha256"] and sha((folder/"setup.json").read_bytes())==r["setup_sha256"]
        assert evidence["trial"]["relation_coefficient"]==0 and evidence["steps"]==128
        assert evidence["teacher_sha256"]==vinput["teacher_tensor"] and evidence["trial"]["temperature"]==2 and evidence["trial"]["beta"]==.5
        deltas={}
        for d in ("f2","p1"):
            for a in ("dense","cap1","cap2"):
                x=read(directory/f"vision.{r['seed']}.{d}.{a}.json")
                assert x["init"]==setup["setup"]["initialization_sha256"] and x["tape_hash"]==setup["paired_schedule"]["hash"]
                assert x["dev"]["128"]["development_ids_sha256"]==evidence["development"]["development_ids_sha256"]
                deltas[d+"."+a]=x["dev"]["128"]["correct"]-evidence["development"]["correct"]
        assert deltas==r["effect_examples"]
        neutral.append({"seed":r["seed"],"ordinary_kd_correct":evidence["development"]["correct"],"relative_correct":deltas})
    return {"source":FINAL,"verified_tracked_files":len(upstream["tracked_sha256"]),"verified_raw_files":len(files),
            "recomputed_tables":domains,"largest_cross_scipy_interval_endpoint_difference":max(CI_ERRORS),"counters":dict(counts),"verified_neutral_kd":neutral,"official_model_calls":0}


if __name__=="__main__":
    with Path(sys.argv[2]).open("x",encoding="utf8",newline="\n") as h:
        json.dump(audit(Path(sys.argv[1])),h,indent=2,allow_nan=False)
        h.write("\n")
