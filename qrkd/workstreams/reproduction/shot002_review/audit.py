"""Authenticate complete producer archives and rederive per-update costs and every paired endpoint contrast."""
import argparse
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

import torch
from scipy.special import stdtrit

SEEDS=[104729,104759,104761,104773,104779,104789,104801,104803]
DOSES={"mnist":[64,1024,16384,65536,262144],"wikitext":[64,1024,4096,16384,65536]}

def read(p): return json.loads(p.read_bytes())
def sha(p):
    with p.open("rb") as stream: return hashlib.file_digest(stream,"sha256").hexdigest()
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def state_hash(sd):
    h=hashlib.sha256()
    for k,v in sorted(sd.items()):
        a=v.detach().contiguous().numpy()
        h.update(f"{k};{a.dtype.str};{a.shape}\n".encode());h.update(a.tobytes())
    return h.hexdigest()
def check(v,what):
    if not v: raise ValueError(str(what))

def intervals(values,family,margin):
    n=len(values);m=statistics.mean(values);sd=statistics.stdev(values)
    delta=float(stdtrit(n-1,1-.05/(2*family)))*sd/math.sqrt(n)
    lo,hi=m-delta,m+delta
    return dict(effects=values,mean=m,sd=sd,ci=[lo,hi],family=family,
      interpretation="equivalent" if lo> -margin and hi<margin else "noninferior" if lo> -margin else "unresolved-or-inferior")

def tape_info(root,domain,seed,lane):
    pri=read(root/f"schedule--primary--{seed}.json")
    if domain=="mnist":
        steps=pri["steps"]
        check(pri["hash"]==digest(steps),"vision tape hash")
        if lane=="cache":
            here=read(root/f"schedule--cache--{seed}.json")
            check(here["hash"]==digest([pri["hash"],4,128]),"cache ledger")
            steps=[v for v in steps[:32] for _ in range(4)]
        else: here=pri
        pairs=[[(4*i+k,4*j+k) for i,j in s["tuples"]["quantum"] for k in range(4)] for s in steps]
        check(all(len(s["ids"])==16 and len(set(s["ids"]))==16 for s in steps),"genuine image rows")
        check(all(len(p)==32 for p in pairs),"pair occurrence count")
    else:
        check(pri["hash"]==digest({k:v for k,v in pri.items() if k!="hash"}),"language tape hash")
        check(len(pri["fit_doc_indices"])==8 and all(len(r)==2 for r in pri["fit_doc_indices"]),"fit rows")
        here=pri; pairs=[[(i,i+8) for i in range(8)]+[(i+8,i) for i in range(8)]]*8
    rows=[(len({v for pair in p for v in pair}),any(i==j for i,j in p)) for p in pairs]
    return here["hash"],rows

def expected_arms(domain,lane):
    if lane=="cache": return ["exact","cold_cache_tape","target_cache","both_stale"]
    return ["exact","anchor"]+[f"{law}_{q}" for q in DOSES[domain] for law in ("physical","gaussian")]

def numbers(dev,domain):
    if domain=="mnist":
        check(dev["examples"]==2048 and dev["accuracy"]==dev["correct"]/2048,"vision denominator")
        return dev["correct"]/2048
    check(dev["tokens"]==552 and abs(dev["nll"]-dev["nll_sum"]/552)<1e-12,"language denominator")
    return -dev["nll_sum"]/552

def review(root,domain,local):
    manifest=read(root/"manifest.json")
    check(manifest["status"]=="complete" and manifest["physical_shots"]==0,"unfinished panel")
    pin="635839e80876ccd276033a3e0acfc60fd5562b3f"
    exposed=list(manifest["sources"])+["configs/experiments/shot002_t1.json","research/protocols/SHOT-002-T1.md"]
    tracked=subprocess.run(["git","diff","--quiet",pin,manifest["code"],"--",*exposed],check=False)
    check(tracked.returncode==0,"source tree differs from frozen scientific implementation")
    for path in exposed:
        blob=subprocess.check_output(["git","show",f"{pin}:{path}"]); expected=manifest["sources"].get(path)
        expected=expected or manifest["config_sha256" if path.endswith(".json") else "protocol_sha256"]
        disk=(root.parents[1]/path).read_bytes()
        check(hashlib.sha256(disk).hexdigest()==expected and disk.replace(b"\r\n",b"\n")==blob,
              ["runtime source bytes differ from normalized frozen blob",path])
    files=manifest["artifact_sha256"]
    for k,h in files.items(): check(sha(root/k)==h,["payload",k])
    rows={};train_steps=0
    for lane,seeds in ([("primary",SEEDS),("cache",SEEDS[:4])] if domain=="mnist" else [("primary",SEEDS[:3])]):
        for seed in seeds:
            tape,pairs=tape_info(root,domain,seed,lane)
            ref=torch.load(root/f"reference--{lane}--{seed}.pt",weights_only=True,map_location="cpu")
            check(tape==ref["tape"],"reference tape")
            for arm in expected_arms(domain,lane):
                d=root/f"{lane}--{seed}--{arm}";r=read(d/"receipt.json")
                check(r["tape"]==tape and r["initial"]==ref["initial"] and r["status"]=="complete","paired identities")
                n=len(pairs);check(r["steps"]==r["completed_step"]==n,"dose")
                cp=torch.load(d/"latest.pt",map_location="cpu",weights_only=True,mmap=True)
                check(cp["step"]==n and len(cp["history"])==n and state_hash(cp["model"])==r["end_model_sha256"],"final model")
                check({int(v["step"]) for v in cp["optimizer"]["state"].values()}=={n},"actual optimizer dose")
                check(r["checkpoint_sha256"]==files[f"{d.name}/latest.pt"],"archive receipt")
                logs=[json.loads(line) for f in sorted(d.glob("updates-*.jsonl")) for line in f.read_bytes().splitlines()]
                # Resumed crashed attempts may include duplicates; require exact archived record per committed update.
                check(all(row in logs for row in cp["history"]),"history/log disagreement")
                cs=ct=0
                for i,(h,(nr,twin)) in enumerate(zip(cp["history"],pairs)):
                    check(h["step"]==i+1 and h["optimizer_applied"],"missing optimizer application")
                    check(abs(h["loss"]-(h["base_loss"]+.025*h["relation_loss"]))<2e-6,"objective")
                    s,t=(0,0) if arm in ("anchor","exact") else (3*nr*(10+int(twin)),3*nr*(1+int(twin)))
                    if lane=="cache" and i%4:
                        if arm in ("target_cache","both_stale"): t=0
                        if arm=="both_stale": s=0
                    check((s,t)==(h.get("student_settings",0),h.get("teacher_settings",0)),"per-step charge")
                    cs+=s;ct+=t
                q=r["q"] or 0; equivalent=(cs+ct)*q; gaussian=arm.startswith("gaussian")
                check(r["modeled_shots"]==(0 if gaussian else equivalent) and
                     r["gaussian_equivalent_shots"]==(equivalent if gaussian else 0),"dose accounting")
                check(r["student_settings"]==cs and r["teacher_settings"]==ct and r["physical_shots"]==0,"settings totals")
                if lane=="cache":
                    check((r["target_hits"],r["stale_hits"])==(96*(arm=="target_cache"),96*(arm=="both_stale")),"cache hit count")
                    if arm=="both_stale":check(r["maximum_stale_angle_drift"]>0,"missing stale state")
                row=dict(development=r["development"],value=numbers(r["development"],domain),
                         shots=r["modeled_shots"],gaussian_eq=r["gaussian_equivalent_shots"],student_settings=cs,
                         teacher_settings=ct,first=r["first_update"],maximum_angle_drift=r["maximum_stale_angle_drift"],
                         initial=r["initial"],final=r["end_model_sha256"],tape=tape)
                rows[lane,seed,arm]=row;train_steps+=n
                replica=local/f"{domain}-{arm}.json"
                if lane=="primary" and seed==104759 and replica.is_file():
                    rr=read(replica)
                    for k in ("initial","end_model_sha256","development","tape"):
                        check(rr[k]==r[k],["independent replay",arm,k])
                    for a,b in zip(rr["history"],cp["history"]):
                        check(a==[b["base_loss"],b["relation_loss"],b["loss"],b.get("student_settings",0),b.get("teacher_settings",0)],
                              ["independent step",arm,b["step"]])
                    law=arm.split("_")[0]; first=torch.load(local/f"{domain}-{law}-first.pt",weights_only=True)
                    native_keys={"parameter":"gradient","native":"native_gradient","update":"update"}
                    if arm=="exact":check(all(torch.equal(first[k],ref[v]) for k,v in native_keys.items()),"exact first-step vectors")
                    else:
                        checkmap={"parameter":"parameter","native":"native_feature","update":"optimizer_update"}
                        for k,v in native_keys.items():
                            delta=(first[k].double()-ref[v].double()).abs().max().item()
                            check(abs(delta-r["first_update"][checkmap[k]]["max_abs"])<1e-12,"first update comparison")
    check(len(rows)==len(manifest["trials"]),"extra trial")
    comparisons=[]
    def contrast(lane,arm,ref,seeds,family):
        ds=[rows[lane,s,arm]["value"]-rows[lane,s,ref]["value"] for s in seeds]
        margin=.01 if domain=="mnist" else .02
        comparisons.append(dict(lane=lane,arm=arm,ref=ref,nominal=intervals(ds,1,margin),
                                simultaneous=intervals(ds,family,margin) if family>1 else None))
    seeds=SEEDS if domain=="mnist" else SEEDS[:3]
    contrast("primary","exact","anchor",seeds,1)
    for q in DOSES[domain]:
        p=f"physical_{q}";g=f"gaussian_{q}"
        contrast("primary",p,"exact",seeds,5);contrast("primary",g,"exact",seeds,1)
        contrast("primary",p,g,seeds,1);contrast("primary",p,"anchor",seeds,1)
    if domain=="mnist":
        for a,b in (("cold_cache_tape","exact"),("target_cache","exact"),("both_stale","exact"),
                    ("target_cache","cold_cache_tape"),("both_stale","cold_cache_tape"),("both_stale","target_cache")):
            contrast("cache",a,b,SEEDS[:4],1)
    return {"domain":domain,"runtime_commit":manifest["code"],"producer_manifest_sha256":sha(root/"manifest.json"),"files_hashed":len(files),
            "fits":len(rows),"updates":train_steps,"contrasts":comparisons,
            "rows":[{"lane":k[0],"seed":k[1],"arm":k[2],**v} for k,v in rows.items()]}

if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("--producer",type=Path,required=True)
    arg.add_argument("--domain",choices=DOSES,required=True);arg.add_argument("--local",type=Path,required=True)
    a=arg.parse_args();torch.set_num_threads(1)
    report=review(a.producer,a.domain,a.local)
    dest=a.local/(a.domain+"-audit.json")
    dest.write_bytes((json.dumps(report,sort_keys=True,separators=(",",":"))+"\n").encode())
    print(report["fits"],report["updates"],sha(dest))
