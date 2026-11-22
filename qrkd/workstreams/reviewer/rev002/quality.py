"""Seal the complete REV-002 training panel before scoring, then read held-back quality once."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
from scipy.special import stdtrit
import torch
import torch.nn.functional as F
from train import CFG, EN, HERE, Study, build_vision_model, git, h, load, model_digest, packed, read, runtime, save

def physical_seal(raw):
    payload={}
    setup=read(raw/"setup.json")
    payload["setup.json"]=h((raw/"setup.json").read_bytes())
    total=0;failures=[];inits={}
    for seed in CFG["seeds"]:
        for arm in CFG["arms"]:
            folder=raw/f"{seed}-{arm}"
            rec=read(folder/"result.json")
            assert (seed,arm)==(rec["seed"],rec["arm"]) and rec["source"]==setup["run"]["commit"]
            assert rec["tape"]==EN["schedules"][str(seed)] and rec["init"]==inits.setdefault(seed,rec["init"])
            if rec["status"]=="unavailable_cutoff":
                assert rec["failure"] and arm=="R2-cap1";failures.append([seed,arm,rec["failure"]])
            else:
                assert rec["status"]=="complete" and set(rec["states"])==set(map(str,CFG["checkpoints"])) and len(rec["updates"])==CFG["updates"]
            total+=len(rec["updates"])
            for f,dig in {**rec["files"],"result.json":h((folder/"result.json").read_bytes())}.items():
                assert h((folder/f).read_bytes())==dig
                payload[(folder/f).relative_to(raw).as_posix()]=dig
    return {"sources":setup["run"],"fits":len(CFG["seeds"])*len(CFG["arms"]),"updates":total,"failures":failures,"files":payload,"quality_unread":True}

def full_scores(work,raw):
    ids=EN["physical_ids"]["quality"]; labels=work.y(ids,"quality");results=[]
    for seed in CFG["seeds"]:
        for arm in CFG["arms"]:
            folder=raw/f"{seed}-{arm}";rec=read(folder/"result.json")
            for step in (32,64):
                if str(step) not in rec["states"]:continue
                model=build_vision_model("mnist","student").eval()
                path=folder/f"step{step}.pt";assert h(path.read_bytes())==rec["files"][path.name]
                model.load_state_dict(load(path));assert model_digest(model)==rec["states"][str(step)]
                for view in ("clean","shifted"):
                    clock=__import__("time").perf_counter();pred=[];nll=[]
                    with torch.inference_mode():
                        for offset in range(0,len(ids),64):
                            x=work.x(ids[offset:offset+64],view=="shifted");z=model(x)
                            loss=F.cross_entropy(z.double(),labels[offset:offset+64],reduction="none");nll.extend(loss.tolist());pred.extend(z.argmax(1).tolist())
                    correct=sum(a==b for a,b in zip(pred,labels.tolist()))
                    results.append({"seed":seed,"arm":arm,"step":step,"view":view,"count":len(ids),"correct":correct,"prediction":pred,"ce":nll,"mean_ce":statistics.mean(nll),"wall":__import__("time").perf_counter()-clock})
    return results

def infer(delta,edge):
    n=len(delta)
    if n!=6:return {"actual_n":n,"paired":delta,"decision":"incomplete"}
    center=statistics.mean(delta);se=statistics.stdev(delta)/math.sqrt(n)
    out={"n":n,"paired":delta,"mean":center}
    for name,tail in [("simultaneous_95",.05/8),("simultaneous_tost",.05/4)]:
        width=stdtrit(5,1-tail)*se
        lo,hi=center-width,center+width
        def snap(v):
            for e in (-edge,edge):
                if abs(v-e)<=16*math.ulp(max(1.,abs(v))):return e
            return v
        a,b=snap(lo),snap(hi)
        out[name]=[float(lo),float(hi)]
        out[name+"_decision"]="equivalent" if a>-edge and b<edge else "higher" if a>edge else "lower" if b< -edge else "unresolved"
    return out
def analyze(rows):
    ix={(r["seed"],r["arm"],r["step"],r["view"]):r for r in rows};out={}
    for candidate,ref in (("R2-cap1","R2-exact"),("R2-cap2","R2-exact"),("YZ3-NY16","YZ3-exact"),("YZ3-ONLINE16","YZ3-exact")):
        seeds=[s for s in CFG["seeds"] if (s,candidate,64,"shifted") in ix and (s,ref,64,"shifted") in ix]
        pairs=[(ix[s,candidate,64,"shifted"],ix[s,ref,64,"shifted"]) for s in seeds]
        out[candidate]={"reference":ref,"accuracy":infer([(x["correct"]-y["correct"])/256 for x,y in pairs],.01),"ce":infer([x["mean_ce"]-y["mean_ce"] for x,y in pairs],.03)}
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["seal","score"]);p.add_argument("canonical",type=Path);p.add_argument("raw",type=Path)
    args=p.parse_args();run=runtime();check=physical_seal(args.raw);where=HERE/"training_seal.json"
    if args.phase=="seal":
        assert not (args.raw/"quality.json").exists()
        save(where,check)
        print("Training files sealed",len(check["files"]),check["fits"],check["updates"]);return
    tracked=git("show","HEAD:workstreams/reviewer/rev002/training_seal.json")
    assert read(where)==check and tracked==where.read_bytes()
    assert not (args.raw/"quality.json").exists(), "Scoring already exists"
    rows=full_scores(Study(args.canonical),args.raw)
    save(args.raw/"quality.json",{"run":run,"seal_sha256":h(tracked),"physical_ids_sha256":h(packed(EN["physical_ids"]["quality"])),"rows":rows})
    save(args.raw/"inference.json",analyze(rows));print("model-view endpoints",len(rows))
if __name__=="__main__":main()
