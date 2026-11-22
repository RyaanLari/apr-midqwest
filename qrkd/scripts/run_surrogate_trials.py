"""Three-stage SUR-002 run. Final development scoring requires a committed training seal."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import psutil
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"workstreams/tensor_networks/sur002"))
from cohorts import CFG, build, objhash, save, schedule, sha, streams
from qrkd import baselines, comparative_vision as cv, surrogate_trial as st
from qrkd.training import model_digest

HERE=ROOT/"workstreams/tensor_networks/sur002"
COND=list(CFG["arms"])
PROCESS=psutil.Process()


def read(path):return json.loads(path.read_bytes())


def identity():
    return {"commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
            "dirty_tracked":subprocess.check_output(["git","status","--porcelain","-uno"],cwd=ROOT,text=True).strip(),
            "pid":PROCESS.pid,"affinity":PROCESS.cpu_affinity(),"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}


def statevector(model,grad=False):
    return torch.cat([(p.grad if grad else p).detach().flatten() for p in model.parameters()])


class Study:
    def __init__(self,canonical,raw,*,training):
        self.raw=raw
        self.cohorts=read(HERE/"cohorts.json")
        if sha(HERE/"cohorts.json")!="3059c9f72dd2848a046def505504b8c9066dbf95a97461d015312a7ac3abd1d4":
            raise ValueError("Unexpected source membership")
        self.reg=read(ROOT/"configs/experiments/base002_registration.json")
        a=canonical/"artifacts"
        self.inputs=cv.official_train_inputs(canonical/"data/vision",a/"proto001-group-ledger-v1/vision")
        self.maps={}
        if not training:
            return
        prep=a/"base002-comparative-teacher-mnist-d1/teacher.pt"
        assert sha(prep)=="1b293bd7464dcf29b25a7fea31b9df0d13670d679e82604c1818b5b1d700934e"
        self.teacher,receipt=cv.load_prepared_teacher(prep,self.inputs,self.reg)
        self.teacher_hash=receipt["model_sha256"]
        prior=a/"SUR-001-D1-20261122"
        assert sha(prior/"manifest.json")==CFG["upstream_manifest"] and sha(prior/"decision.json")==CFG["upstream_decision"]
        manifest=read(prior/"manifest.json")
        source={}
        self.load_seconds={}
        for name in ("STRUCT","DIRECT","NY16","NY8","MLPVG"):
            ts=time.perf_counter()
            self.maps[name]={}
            for role in ("student","teacher"):
                fname={"NY16":"NY-refresh.pt","NY8":"NY-base.pt","MLPVG":"MLP-VG-base.pt"}.get(name)
                path=prior/"fit"/f"mnist-EXT-YZ3-F-v1-{role}"/fname if fname else None
                if path:
                    key=path.relative_to(prior).as_posix()
                    assert sha(path)==manifest["files"][key]["sha256"]
                    source[key]=sha(path)
                self.maps[name][role]=st.frozen_map(name,path)
            self.load_seconds[name]=time.perf_counter()-ts
        if not (raw/"setup.json").exists():
            prefix="mnist/EXT-YZ3-F-v1"
            frontier=read(prior/"frontier.json")[prefix]
            ledger=read(prior/"ledger.json")
            bank=read(a/"BANK-001-B1-MNIST-20261122/manifest.json")
            save(raw/"setup.json",{"identity":identity(),"checkpoint_hash":self.teacher_hash,
               "teacher_training_wall":receipt["active_wall_s"],"bank_capture_wall":bank["elapsed_wall_s"],
               "source_receipts":source,"selected_decision":CFG["upstream_decision"],"map_load_wall":self.load_seconds,
               "frontiers":{n:frontier[k+"/both/fresh"] for n,k in (("NY16","NY-refresh"),("NY8","NY-base"),("MLPVG","MLP-VG-base"))},
               "cost_sensitivity":{n:ledger["standalone_overhead_sensitivity"][prefix][k+"/both/fresh"] for n,k in
                                      (("NY16","NY-refresh"),("NY8","NY-base"),("MLPVG","MLP-VG-base"))},
               "original_oracle_counts_whole_grid":ledger["counts"],"original_role_stages":{
                    role:read(prior/"fit"/f"mnist-EXT-YZ3-F-v1-{role}"/"receipt.json")["stages"] for role in ("student","teacher")}})

    def images(self,ids,shift):
        # Fit probes/refresh have access to images only. Retrieving an image cannot fetch its label.
        v=self.inputs.data.images[torch.tensor(ids)].float()/255
        return st.image_view(v,shift)

    def probe(self,model,step,phase,maps):
        start=time.perf_counter()
        ids=self.cohorts["probes"]
        pairs=torch.tensor(self.cohorts["probe_pairs"])
        views={}
        for tag,shift in (("clean",False),("shifted",True)):
            img=self.images(ids,shift)
            with torch.no_grad():
                _,s=model.forward_features(img)
                _,t=self.teacher.forward_features(img)
            views[tag]=st.evaluate_maps(s,t,pairs,maps)
        return {"step":step,"phase":phase,"views":views,"wall":time.perf_counter()-start}

    def refresh(self,model,tape,step,shifted,save_path):
        start=time.perf_counter()
        entries=tape[step-2:step]
        assert len(entries)==2 and entries[-1]["step"]==step
        ids=[i for row in entries for i in row["ids"][:8]]
        assert len(set(ids))==16 and set(ids).issubset(set(self.cohorts["train"]))
        views=[shifted and entry["step"]>=65 for entry in entries]
        xs=torch.cat([self.images(e["ids"][:8],v) for e,v in zip(entries,views)])
        with torch.no_grad():
            _,s=model.forward_features(xs)
            _,t=self.teacher.forward_features(xs)
        extract=time.perf_counter()-start
        fit=time.perf_counter()
        out={}
        spectra={}
        for role,raw in (("student",s),("teacher",t)):
            out[role],spectra[role]=st.refit_map(raw)
        fit=time.perf_counter()-fit
        upload=time.perf_counter()
        torch.save({n:m.state_dict() for n,m in out.items()},save_path)
        hashval=sha(save_path)
        serialization=time.perf_counter()-upload
        return out,{"checkpoint":step,"source_steps":[e["step"] for e in entries],"ids":ids,"shifted_views":views,
            "student_state":model_digest(model),"teacher_state":self.teacher_hash,"map_sha":hashval,
            "ranks":{k:m.transform.shape[1] for k,m in out.items()},"eigenvalues":spectra,
            "oracle_gram_pair_values":512,"oracle_row_encodings":32,"oracle_vjps":0,
            "feature_wall":extract,"fit_including_oracle_wall":fit,"serialization_wall":serialization,"wall":time.perf_counter()-start}


def trial(work,condition,seed,arm,tape,reference):
    prefix=f"{condition}.{seed}.{arm}"
    result_path=work.raw/(prefix+".json")
    if result_path.exists():
        raise FileExistsError(result_path)
    wall=time.perf_counter()
    model=st.model_for(condition=="wide_switch",streams(seed,"init"))
    optimizer=torch.optim.Adam(model.parameters(),**cv.ADAM)
    initial=model_digest(model)
    rec={"condition":condition,"seed":seed,"arm":arm,"init":initial,"teacher":work.teacher_hash,
         "tape":objhash(tape),"initialization_wall":time.perf_counter()-wall,"updates":[],"probes":[],"refresh":[]}
    assert initial==reference.setdefault("init",initial)
    mapname="NY16" if arm=="ONLINE16" else arm
    maps=work.maps.get(mapname)
    updated=work.maps["NY16"]
    if arm in ("STRUCT","ONLINE16"):
        subset=dict(work.maps) if arm=="STRUCT" else {n:work.maps[n] for n in ("STRUCT","NY16")}
        rec["probes"].append(work.probe(model,0,"initial",{**subset,"ONLINE16":updated}))
    for entry in tape:
        step=entry["step"]
        shifted=condition!="native_clean" and step>=65
        before=statevector(model) if step==1 else None
        ts=time.perf_counter()
        cpu=time.process_time()
        ids=entry["ids"]
        images=work.images(ids,shifted)
        labels=work.inputs.data.labels[torch.tensor(ids)]
        optimizer.zero_grad(set_to_none=True)
        logits,s=model.forward_features(images)
        with torch.no_grad():
            target,t=work.teacher.forward_features(images)
        ce=F.cross_entropy(logits,labels)
        kd=baselines.output_kd(logits,target,temperature=2.)
        task=.5*ce+.5*kd
        t0=time.perf_counter()
        if arm=="KD":
            aux=ce.new_zeros(())
        else:
            aux=st.loss(s,t,torch.tensor(entry["pairs"]),torch.tensor(entry["group_pairs"]),arm,maps,work.reg["losses"])
        relation_forward=time.perf_counter()-t0
        objective=task+(.4 if arm=="COS" else .025)*aux
        objective.backward()
        if not torch.isfinite(objective) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError(f"Nonfinite or disconnected training at {prefix}/{step}")
        gradient=statevector(model,True) if step==1 else None
        optimizer.step()
        elapsed=time.perf_counter()-ts
        rec["updates"].append({"step":step,"shift":shifted,"wall":elapsed,"cpu":time.process_time()-cpu,
            "relation_forward":relation_forward,"ce":ce.item(),"kd":kd.item(),"aux":aux.item(),"objective":objective.item()})
        if step==1:
            delta=statevector(model)-before
            if arm=="STRUCT":
                reference.update(delta=delta,gradient=gradient)
            rec["first_update"]={"actual":st.comparison(delta,reference["delta"]),
                                 "total_objective_gradient":st.comparison(gradient,reference["gradient"])}
        if step in CFG["probe_steps"] and arm in ("STRUCT","ONLINE16"):
            subset=dict(work.maps) if arm=="STRUCT" else {n:work.maps[n] for n in ("STRUCT","NY16")}
            rec["probes"].append(work.probe(model,step,"before_refresh",{**subset,"ONLINE16":updated}))
            if step in CFG["refresh_after"]:
                fname=work.raw/"states"/(prefix+f".refresh{step}.pt")
                updated,receipt=work.refresh(model,tape,step,condition!="native_clean",fname)
                receipt["training_cost"]=arm=="ONLINE16"
                rec["refresh"].append(receipt)
                if arm=="ONLINE16":
                    maps=updated
                rec["probes"].append(work.probe(model,step,"after_refresh",
                       {"STRUCT":work.maps["STRUCT"],"NY16":work.maps["NY16"],"ONLINE16":updated}))
    assert all(p.grad is None for p in work.teacher.parameters())
    state=work.raw/"states"/(prefix+".final.pt")
    torch.save(model.state_dict(),state)
    rec.update(final_state=model_digest(model),checkpoint_sha256=sha(state),peak_rss=getattr(PROCESS.memory_info(),"peak_wset",None))
    save(result_path,rec)
    return {k:rec[k] for k in ("arm","seed","condition","first_update","final_state")}


def make_seal(raw):
    files={}
    for condition,arms in CFG["arms"].items():
        for seed in CFG["seeds"]:
            tape=raw/f"tape.{seed}.json"
            files[tape.relative_to(raw).as_posix()]=sha(tape)
            for arm in arms:
                p=raw/f"{condition}.{seed}.{arm}.json"
                rec=read(p)
                state=raw/"states"/f"{condition}.{seed}.{arm}.final.pt"
                assert len(rec["updates"])==CFG["updates"] and sha(state)==rec["checkpoint_sha256"]
                assert rec["tape"]==objhash(read(tape)) and rec["arm"]==arm
                for f in (p,state):
                    files[f.relative_to(raw).as_posix()]=sha(f)
                for x in rec["refresh"]:
                    cp=raw/"states"/f"{condition}.{seed}.{arm}.refresh{x['checkpoint']}.pt"
                    assert sha(cp)==x["map_sha"]
                    files[cp.relative_to(raw).as_posix()]=sha(cp)
    for p in [raw/"setup.json",*raw.glob("training-process-*.json"),raw/"events.jsonl"]:
        files[p.relative_to(raw).as_posix()]=sha(p)
    return {"cohort_sha256":sha(HERE/"cohorts.json"),"quality_sensitivity_sha256":sha(HERE/"quality_sensitivity.json"),
            "config_sha256":sha(ROOT/"configs/experiments/sur002_t1.json"),
            "files":files,"student_fits":sum(map(len,CFG["arms"].values()))*len(CFG["seeds"]),"heldback_quality_scored":False}


@torch.no_grad()
def score(work,seal):
    if make_seal(work.raw)!=seal:
        raise ValueError("Training artifacts differ from the committed pre-quality seal")
    ids=work.cohorts["quality"]
    result=[]
    for condition,arms in CFG["arms"].items():
        for seed in CFG["seeds"]:
            for arm in arms:
                prefix=f"{condition}.{seed}.{arm}"
                model=st.model_for(condition=="wide_switch",streams(seed,"init"))
                model.load_state_dict(torch.load(work.raw/"states"/(prefix+".final.pt"),weights_only=True))
                assert model_digest(model)==read(work.raw/(prefix+".json"))["final_state"]
                model.eval()
                for view in ("clean","shifted"):
                    correct=0
                    nll=0.
                    prediction=[]
                    correct_by_image=[]
                    ce_by_image=[]
                    ts=time.perf_counter()
                    for i in range(0,len(ids),64):
                        selected=ids[i:i+64]
                        x=work.images(selected,view=="shifted")
                        labels=work.inputs.data.labels[torch.tensor(selected)]
                        logits=model(x)
                        pred=logits.argmax(1)
                        correct+=(pred==labels).sum().item()
                        ce_row=F.cross_entropy(logits,labels,reduction="none").double()
                        correct_by_image.extend((pred==labels).tolist())
                        ce_by_image.extend(ce_row.tolist())
                        nll+=ce_row.sum().item()
                        prediction.extend(pred.tolist())
                    result.append({"condition":condition,"seed":seed,"arm":arm,"view":view,"correct":correct,
                        "count":len(ids),"accuracy":correct/len(ids),"total_ce":nll,"mean_ce":nll/len(ids),
                        "predictions":prediction,"correct_by_image":correct_by_image,"ce_by_image":ce_by_image,"wall":time.perf_counter()-ts})
    save(work.raw/"quality.json",{"seal":sha(HERE/"training_seal.json"),"identity":identity(),"rows":result})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["train","seal","score"])
    p.add_argument("--canonical",type=Path,required=True)
    p.add_argument("--raw",type=Path,required=True)
    args=p.parse_args()
    args.raw.mkdir(parents=True,exist_ok=True)
    (args.raw/"states").mkdir(exist_ok=True)
    PROCESS.cpu_affinity([CFG["compute_cpu"]])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage=="seal":
        seal=make_seal(args.raw)
        save(HERE/"training_seal.json",seal)
        print("sealed",seal["student_fits"],sha(HERE/"training_seal.json"))
        return
    ts=time.perf_counter()
    work=Study(args.canonical,args.raw,training=args.stage=="train")
    if args.stage=="score":
        path=HERE/"training_seal.json"
        gitblob=subprocess.check_output(["git","show","HEAD:workstreams/tensor_networks/sur002/training_seal.json"],cwd=ROOT)
        assert gitblob==path.read_bytes()
        if (args.raw/"quality.json").exists():
            raise FileExistsError("Quality outcome already exists")
        score(work,read(path))
        return
    save(args.raw/f"training-process-{PROCESS.pid}.json",{**identity(),"setup_wall":time.perf_counter()-ts,"torch":str(torch.__version__),
          "threads":torch.get_num_threads(),"interop":torch.get_num_interop_threads(),"frozen_sources":work.load_seconds})
    for index,seed in enumerate(CFG["seeds"]):
        tape=schedule(work.cohorts,seed)
        save(args.raw/f"tape.{seed}.json",tape)
        for condition in COND[index%3:]+COND[:index%3]:
            other=[v for v in CFG["arms"][condition] if v!="STRUCT"]
            random.Random(streams(seed,condition+"/ordering")).shuffle(other)
            ref={}
            for arm in ["STRUCT"]+other:
                record=trial(work,condition,seed,arm,tape,ref)
                with (args.raw/"events.jsonl").open("a",encoding="utf8") as f:
                    f.write(json.dumps({**record,"utc":identity()["utc"]})+"\n")
                gc.collect()
        print("closed seed",seed,flush=True)


if __name__=="__main__":
    main()
