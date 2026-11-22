"""Seal the complete endpoint panel before any discovery predictions, then score the frozen panel."""
from pathlib import Path
import statistics
import time

from core import D,S,build_vision_model,file_sha,model_digest,read,require,save,torch
from engine import job_id,load_checkpoint


def seal_endpoints(root,jobs,study):
    require(jobs and len({(j["arm"],j["seed"]) for j in jobs})==len(jobs),"Incomplete or duplicate job specification")
    out=[]
    paired={}
    for job in jobs:
        folder=root/"jobs"/job_id(job["seed"],job["arm"])
        receipt=read(folder/"endpoint.json")
        inputs=receipt["input_contract"]
        require(inputs["job"]==job and inputs["source"]==study["source"] and inputs["native_object"]==study["native"]
                and inputs["configuration"]==D.digest(D.CFG) and inputs["bandwidth"]==study["bandwidth"]
                and receipt["identity"]==D.digest(inputs),"Endpoint outside study contract")
        cp=folder/"checkpoint.pt"
        require(file_sha(cp)==receipt["checkpoint"],"Endpoint file digest mismatch")
        snap=load_checkpoint(cp)
        require(snap["identity"]==receipt["identity"] and snap["step"]==len(snap["trace"])==receipt["steps"]==job["steps"],
                "Incomplete endpoint")
        model=build_vision_model("mnist","student")
        model.load_state_dict(snap["model"])
        require(model_digest(model)==receipt["final"] and receipt["shape"]==1725,"Endpoint model differs")
        pair=(receipt["initial"],receipt["trace_tape"],job["ordered_batches_sha256"])
        require(paired.setdefault(job["seed"],pair)==pair,"Unpaired initialization or endpoints")
        out.append({"job":job,"receipt_sha256":file_sha(folder/"endpoint.json"),"checkpoint":receipt["checkpoint"],
                    "final":receipt["final"],"initial":receipt["initial"],"source":receipt["identity"],
                    "update_s":receipt["trace_fit_seconds"],"segments":receipt["segments"],"checkpoint_bytes":cp.stat().st_size,
                    "rss_peak_bytes":receipt["rss_peak_bytes"]})
    seal={"study":D.digest(study),"queue":D.digest(jobs),"expected":len(jobs),"checkpoints":out}
    save(root/"all-models.json",seal)
    return seal


@torch.no_grad()
def predictions(root,seal,ids,images,labels):
    require(read(root/"all-models.json")==seal and len(images)==len(labels)==len(ids)==len(set(ids)),
            "Unsealed model panel or repeated score identities")
    pred={}
    correct={}
    wall={}
    for item in seal["checkpoints"]:
        job=item["job"]
        seed,arm=str(job["seed"]),job["arm"]
        folder=root/"jobs"/job_id(job["seed"],arm)
        cp=folder/"checkpoint.pt"
        require(file_sha(cp)==item["checkpoint"],"Checkpoint changed after sealing")
        m=build_vision_model("mnist","student").eval()
        m.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)["model"])
        require(model_digest(m)==item["final"],"Model digest changed")
        started=time.perf_counter()
        hits=torch.cat([m(x).argmax(1) for x in images.split(64)])
        pred.setdefault(arm,{})[seed]=hits.tolist()
        correct.setdefault(arm,{})[seed]=(hits==labels).tolist()
        wall.setdefault(arm,{})[seed]=time.perf_counter()-started
    panel={"models_sha256":file_sha(root/"all-models.json"),"ordered_row_indices":ids,"predicted_classes":pred,"correct":correct}
    save(root/"predictions.json",panel)
    # Timing is separate so a completed prediction panel can be recovered after a crash.
    if not (root/"prediction-costs.json").exists():
        save(root/"prediction-costs.json",wall)
    seal2={"models_sha256":panel["models_sha256"],"predictions_sha256":file_sha(root/"predictions.json"),
           "ordered_rows_sha256":D.digest(ids),"count":len(ids),"jobs":len(seal["checkpoints"])}
    save(root/"prediction-seal.json",seal2)
    return panel


def summarize_bounds(child,parent,denominator,m):
    result=D.bounds(child,parent,denominator,m)
    lo,hi=result["snapped"]
    d=D.CFG["delta_accuracy"]
    if lo>d: decision="material_gain"
    elif hi<-d: decision="material_harm"
    elif lo>=-d and hi<=d: decision="practical_equivalence"
    elif hi<d: decision="excludes_material_benefit"
    else: decision="unresolved"
    diffs=[(a-b)/denominator for a,b in zip(child,parent)]
    return {**result,"paired_effects":diffs,"paired_sd":statistics.stdev(diffs),"decision":decision}


def statistics_for(panel,contrasts,seeds,denominator,*,discovery):
    require(len(panel["ordered_row_indices"])==len(set(panel["ordered_row_indices"]))==denominator,"Bad denominator")
    arms={v for c in contrasts for v in (c["candidate"],*c["comparators"])}
    if discovery: arms=set(D.CFG["arms"])
    require(set(panel["correct"])==arms,"Missing or extra comparison arms")
    by_arm={}
    for a,flags in panel["correct"].items():
        require(set(flags)=={str(s) for s in seeds},"Missing or extra seeds")
        require(all(len(v)==denominator and all(isinstance(x,bool) for x in v) for v in flags.values()),"Bad correctness vector")
        by_arm[a]=[sum(flags[str(s)]) for s in seeds]
    m=sum(len(c["comparators"]) for c in contrasts)
    results=[]
    for c in contrasts:
        for i,ref in enumerate(c["comparators"]):
            row={"contrast":c["id"],"question":c["question"],"candidate":c["candidate"],"reference":ref,
                 **summarize_bounds(by_arm[c["candidate"]],by_arm[ref],denominator,m)}
            if c["question"]=="E02" and i==0:
                row["retains_within_one_point"]=bool(row["snapped"][0]>=-D.CFG["delta_accuracy"])
            results.append(row)
    choice=D.replication_choice({a:dict(zip(seeds,v)) for a,v in by_arm.items()},denominator) if discovery else None
    return {"seeds":seeds,"denominator":denominator,"family_size":m,"hits":by_arm,"rows":results,
            "conditional_replication_choice":choice,
            "corroborated":None if discovery else all(v["decision"]=="material_gain" for v in results)}


def score_discovery(root,mask):
    seal=read(root/"prediction-seal.json")
    require(file_sha(root/"predictions.json")==seal["predictions_sha256"] and file_sha(root/"all-models.json")==seal["models_sha256"],
            "Unsealed or altered predictions")
    panel=read(root/"predictions.json")
    require(panel["ordered_row_indices"]==mask["primary_ids"] and panel["models_sha256"]==seal["models_sha256"],"G2 scoring rows mismatch")
    primary=statistics_for(panel,D.CFG["contrasts"],D.CFG["seeds"],2048,discovery=True)
    primary["prediction_sha256"]=seal["predictions_sha256"]
    timing=read(root/"all-models.json")["checkpoints"]
    costs={}
    for item in timing:
        arm=item["job"]["arm"]
        costs.setdefault(arm,[]).append(item["update_s"])
    for row in primary["rows"]:
        row["mean_student_update_time_ratio"]=statistics.mean(costs[row["candidate"]])/statistics.mean(costs[row["reference"]])
    # Only the complete primary may select a contrast. Persist it before the secondary reduction.
    save(root/"primary.json",primary)
    follow=S.estimates(mask,{"ordered_g2_row_indices":panel["ordered_row_indices"],"correct":panel["correct"]})
    follow["primary_sha256"]=file_sha(root/"primary.json")
    save(root/"sensitivity.json",follow)
    return primary
