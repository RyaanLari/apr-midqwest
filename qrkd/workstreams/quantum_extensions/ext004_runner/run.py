"""Registered EXT-004 discovery and independently controlled CONF-002 USPS episode."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import time
import uuid

import authority
from core import (CANONICAL,CONFIRM_DIR,D,DISCOVERY_DIR,G2,S1,code_id,file_sha,gate,git,lock,mnist_rows,
                  read,require,roster,save,setup,teacher)
from engine import FitData,job_id,train
from panel import predictions,score_discovery,seal_endpoints,statistics_for


def study_record(data,jobs,namespace):
    return {"study":namespace,"queue_sha256":D.digest(jobs),"source":data.source,"native":data.native["object"],
            "bandwidth":data.bandwidth,"config":D.digest(D.CFG),"G2_sha256":G2,"sensitivity_sha256":S1}


def train_registered(root,c,jobs,phase,guard,limit,stop):
    start=time.perf_counter()
    x,y=mnist_rows(c["fit"])
    model=teacher()
    src={"images":"ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
         "labels":"65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5",
         "teacher":D.CFG["teacher_checkpoint"],"G2_sha256":G2,"tap":model.feature_layer}
    data=FitData(root,phase,c["fit"],x,y,model,source=src)
    data_prep=time.perf_counter()-start
    state=study_record(data,jobs,phase)
    save(root/"study.json",state)
    attempt={"phase":phase,"gate":guard,"code":code_id(),"utc":datetime.now(timezone.utc).isoformat(),"pid":os.getpid(),
             "shared_input_teacher_s":data_prep,"native_cache":{"cold":data.cold,"access_s":data.prep_s,"receipt":data.native},
             "jobs":[]}
    name=uuid.uuid4().hex+".json"
    try:
        completed=0
        for job in jobs:
            directory=root/"jobs"/job_id(job["seed"],job["arm"])
            if (directory/"endpoint.json").exists(): continue
            if git("rev-parse","refs/heads/main")!=guard["allocation_commit"]:
                guard=gate(phase)
            started=time.perf_counter()
            attempt["current_job"]=job
            out=train(root,data,job,D.schedule(c,job["seed"]),stop=stop)
            attempt["jobs"].append({"id":directory.name,"end_to_end_s":time.perf_counter()-started,
                                    "steps":out.get("steps",out.get("stopped")),"complete":"final" in out})
            completed+=1
            if stop or (limit and completed>=limit):
                break
        if all((root/"jobs"/job_id(j["seed"],j["arm"])/"endpoint.json").exists() for j in jobs):
            seal_endpoints(root,jobs,state)
        attempt["status"]="complete_invocation"
    except BaseException as e:
        attempt.update(status="failed",error=repr(e))
        raise
    finally:
        attempt["total_s"]=time.perf_counter()-start
        save(root/"attempts"/name,attempt)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["discovery","confirmation"])
    p.add_argument("action",choices=["gate","train","seal","score"])
    p.add_argument("--max-jobs",type=int)
    p.add_argument("--stop-step",type=int)
    p.add_argument("--usps-train-archive",type=Path)
    p.add_argument("--release-evidence",help="Canonical integrated one-use scoring receipt, if supplied at another path")
    a=p.parse_args()
    # Gate precedes source, output creation and any model/optimizer construction.
    g=gate(a.phase)
    if a.action=="gate":
        print(g,flush=True)
        return
    if a.max_jobs is not None: require(a.max_jobs>0 and a.action=="train","Invalid training job limit")
    if a.stop_step is not None: require(a.action=="train" and 1<=a.stop_step<=D.CFG["steps"],"Invalid stop step")
    require((a.usps_train_archive is not None)==(a.phase=="confirmation" and a.action=="score"),"USPS path restricted to its authorized command")
    require(a.release_evidence is None or (a.phase=="confirmation" and a.action=="score"),"Release applies only to USPS scoring")
    setup()
    c,mask,jobs=roster()
    choice=None
    if a.phase=="discovery":
        root=DISCOVERY_DIR
    else:
        choice=authority.selected(g["allocation_commit"])
        jobs=D.queue(c,replication=choice)
        root=CONFIRM_DIR
    root.mkdir(parents=True,exist_ok=True)
    # One active queue writer. Restart resumes the first incomplete registered cell.
    with lock(root):
        if a.action=="train":
            train_registered(root,c,jobs,a.phase,g,a.max_jobs,a.stop_step)
            return
        study=read(root/"study.json")
        require(study["study"]==a.phase and study["G2_sha256"]==G2 and study["queue_sha256"]==D.digest(jobs)
                and study["config"]==D.digest(D.CFG),"Run manifest differs")
        sealed=seal_endpoints(root,jobs,study)
        if a.action=="seal": return
        if a.phase=="discovery":
            if not (root/"prediction-seal.json").exists():
                images,labels=mnist_rows(c["development"])
                predictions(root,sealed,mask["primary_ids"],images,labels)
            score_discovery(root,mask)
        else:
            # No reread after a completed episode; reports use only the retained sealed predictions.
            if not (root/"prediction-seal.json").exists():
                authority.begin_episode(g["allocation_commit"],sealed,c["usps_conditional"],a.usps_train_archive,a.release_evidence or authority.RELEASEPATH)
                ids,images,labels=authority.usps_rows(c["usps_conditional"],a.usps_train_archive)
                predictions(root,sealed,ids,images,labels)
            ps=read(root/"prediction-seal.json")
            require(ps["models_sha256"]==file_sha(root/"all-models.json") and ps["predictions_sha256"]==file_sha(root/"predictions.json"),
                    "USPS episode seal changed")
            cp=read(root/"predictions.json")
            require(cp["ordered_row_indices"]==[i for v in c["usps_conditional"] for i in v["rows"]],
                    "USPS scoring identity order mismatch")
            contrast=next(v for v in D.CFG["contrasts"] if v["id"]==choice)
            out=statistics_for(cp,[contrast],D.CFG["replication_seeds"],2048,discovery=False)
            save(root/"replication.json",{**out,"contrast":choice,"predictions":ps["predictions_sha256"]})


if __name__=="__main__":
    main()
