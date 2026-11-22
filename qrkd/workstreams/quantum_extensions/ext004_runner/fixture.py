"""Exercise the runner without fitting registered study jobs or reading validation/USPS images."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys
import time

import authority
import core
from core import (CANONICAL,D,ROOT,S,build_vision_model,file_sha,gate,git,mnist_rows,model_digest,np,
                  read,require,roster,save,setup,sha,teacher,torch)
from engine import FitData,job_id,td,train
from panel import predictions,score_discovery,seal_endpoints,statistics_for
from run import study_record

ARMS=["EXT-YZ3-F-v1","BASE-PORTFOLIO"]
REAL_SEED=70519


def rows_real():
    p=CANONICAL/"artifacts/train-001-t1-mnist-fixed/dataset.json"
    require(file_sha(p)=="ebd772c38367adf7b341b42ccfda32a4ceeca814fd4ce1e1473d457a6c940fa0","Wrong T1 roster")
    ids=read(p)["train"][:36]
    raw=CANONICAL/"data/vision/MNIST/raw/train-images-idx3-ubyte"
    require(file_sha(raw)==core.IMAGES,"Changed training source")
    buf=np.memmap(raw,dtype=np.uint8,mode="r",offset=16,shape=(60000,28,28))
    entries=[{"rows":[i],"group":sha(buf[i].tobytes())} for i in ids]
    g2,_,_=roster()
    blocked={r["rows"][0] for k in ("fit","development") for r in g2[k]}
    require(set(ids).isdisjoint(blocked),"Engineering input overlaps registered discovery")
    return entries,*mnist_rows(entries)


def tape(ids,seed,size):
    import random
    data=list(ids)
    random.Random(seed+710011).shuffle(data)
    return [data[k:k+size] for k in range(0,len(data),size)]


def job(seed,arm,b):
    n=len(b[0])
    return {"seed":seed,"arm":arm,"steps":len(b),"ordered_batches_sha256":D.digest(b),"pairs_per_update":n*(n-1)//2}


def digest_tree(v):
    if isinstance(v,torch.Tensor): return td(v)
    if isinstance(v,dict): return {str(k):digest_tree(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)): return [digest_tree(x) for x in v]
    return v


def real(output,phase):
    root=output/("uninterrupted" if phase=="full" else "interrupted")
    root.mkdir(parents=True,exist_ok=True)
    entries,x,y=rows_real()
    d=FitData(root,"T1 engineering only",entries,x,y,teacher(),source={"IDX":core.IMAGES,"labels":core.LABELS,"teacher":D.CFG["teacher_checkpoint"]})
    bt=tape(d.ids,REAL_SEED,12)
    for i,arm in enumerate(ARMS):
        train(root,d,job(REAL_SEED,arm,bt),bt,stop=(i+1 if phase=="stop" else None),interval=2)
    print("Engineering real training subset",phase,"complete",flush=True)


def compare(output):
    result={}
    for arm in ARMS:
        files=[output/m/"jobs"/job_id(REAL_SEED,arm) for m in ("uninterrupted","interrupted")]
        a,b=[torch.load(path/"checkpoint.pt",weights_only=True,map_location="cpu") for path in files]
        for name in ("identity","initial","context","step","model","optimizer","rng"):
            require(digest_tree(a[name])==digest_tree(b[name]),"Real interruption replay mismatch: "+name)
        ta,tb=([{k:v for k,v in x.items() if k!="update_s"} for x in s["trace"]] for s in (a,b))
        require(ta==tb and a["step"]==3 and len(b["segments"])==2,"Loss, tape or cursor mismatch")
        ea,eb=[read(path/"endpoint.json") for path in files]
        gradient=ta[0]["gradient_sentinel"]
        require(gradient["student_feature_gradient_norm"]>0 and not gradient["teacher_target_requires_grad"]
                and ea["initial"]!=ea["final"]==eb["final"],"Degenerate training fixture")
        result[arm]={"steps":3,"resume_after":b["segments"][1]["start_step"],"initial":ea["initial"],"final":ea["final"],
                     "identical_step_objectives":True,"optimizer":D.digest(digest_tree(a["optimizer"])),
                     "rng":D.digest(digest_tree(a["rng"])),"gradient_sentinel":gradient,
                     "uninterrupted_loop_s":ea["trace_fit_seconds"],"replayed_loop_s":eb["trace_fit_seconds"],
                     "purpose":"36 prior T1 train rows, outside all G2 fit/development. No accuracy scored."}
    save(output/"real-replay.json",result)


def synthetic(output):
    root=output/"synthetic-panel"
    root.mkdir(parents=True,exist_ok=True)
    g=torch.Generator().manual_seed(37407)
    imgs=torch.rand(8,1,28,28,generator=g)
    entries=[{"rows":[i],"group":td(z)} for i,z in enumerate(imgs)]
    y=torch.tensor([0,1,1,4,5,6,7,9])
    torch.manual_seed(12011)
    fake_teacher=build_vision_model("mnist","teacher").eval().requires_grad_(False)
    d=FitData(root,"synthetic-engineering",entries,imgs,y,fake_teacher,source={"kind":"seeded random synthetic tensor"})
    g2,mask,registered=roster()
    jobs=[job(j["seed"],j["arm"],tape(d.ids,j["seed"],8)) for j in registered]
    study=study_record(d,jobs,"synthetic-engineering")
    failed={}
    def expect(name,fn):
        try: fn()
        except (ValueError,FileNotFoundError) as e:
            failed[name]=str(e)
        else: raise AssertionError("Missing refusal: "+name)
    expect("incomplete_panel",lambda:seal_endpoints(root,jobs,study))
    for j in jobs: train(root,d,j,tape(d.ids,j["seed"],8))
    bad=[dict(jobs[0],ordered_batches_sha256="0"*64),*jobs[1:]]
    expect("changed_registered_tape",lambda:seal_endpoints(root,bad,study))
    sealed=seal_endpoints(root,jobs,study)
    fake_x=torch.rand(12,1,28,28,generator=g)
    pred=predictions(root,sealed,list(range(12)),fake_x,torch.arange(12)%10)
    require(set(pred["correct"])==set(D.CFG["arms"]) and len(sealed["checkpoints"])==168,"Incomplete miniature panel")
    # Known-answer, source-ID-aligned flags. These are artificial labels; no real development image is read.
    known=output/"statistical-fixture"
    known.mkdir(exist_ok=True)
    case={"checkpoints":[{"job":j,"update_s":1.25,"segments":[]} for j in registered]}
    save(known/"all-models.json",case)
    alt=list(D.CFG["contrasts"])[0]["candidate"]
    eligible=set(mask["subset_positions"][:48])
    common=[False]*2048
    wins=[i in eligible for i in range(2048)]
    flags={arm:{str(s):wins if arm==alt else common for s in D.CFG["seeds"]} for arm in D.CFG["arms"]}
    nums={"models_sha256":file_sha(known/"all-models.json"),"ordered_row_indices":mask["primary_ids"],"correct":flags}
    save(known/"predictions.json",nums)
    save(known/"prediction-seal.json",{"models_sha256":file_sha(known/"all-models.json"),"predictions_sha256":file_sha(known/"predictions.json")})
    stats=score_discovery(known,mask)
    follow=read(known/"sensitivity.json")
    require(len(stats["rows"])==len(follow["secondary_intervals"])==46 and stats["conditional_replication_choice"]=="axis"
            and follow["secondary_numerators"][alt]==[48]*8 and follow["decision_authority"]=="none","Primary/secondary reduction error")
    rep=D.CFG["contrasts"][0]
    rs=D.CFG["replication_seeds"]
    potential={"ordered_row_indices":list(range(2048)),"correct":{a:{str(s):wins if a==alt else common for s in rs}
               for a in [alt,*rep["comparators"]]}}
    conf=statistics_for(potential,[rep],rs,2048,discovery=False)
    require(conf["corroborated"] and conf["family_size"]==len(rep["comparators"]),"Transfer family mismatch")
    realg={"discovery":None,"confirmation":None}
    for k in realg:
        expect("current_"+k+"_gate",lambda:gate(k))
        realg[k]=failed["current_"+k+"_gate"]
    require(all("BASE-002" in e for e in realg.values()),"A different live condition was encountered")
    staged=core.read_review(git("rev-parse","refs/heads/main"),core.BASE_REVIEW,core.BASEFILE)
    selected=next(v for v in staged["evidence"] if v["path"]==core.BASESELECTION)
    require(sha(core.tracked(core.BASE_REVIEW,core.BASESELECTION))==selected["sha256"],"Independent baseline selection reference failed")
    review=core.read_review(git("rev-parse","refs/heads/main"),core.REVIEW,core.REVIEWFILE)
    expect("independent_transfer_authority_absent",lambda:authority.independent_record(git("rev-parse","refs/heads/main"),authority.RELEASEPATH))
    save(output/"synthetic.json",{"jobs":len(jobs),"arms":len(pred["correct"]),"real_registered_fits":0,"real_scoring":0,
         "primary_comparisons":len(stats["rows"]),"secondary_comparisons":len(follow["secondary_intervals"]),
         "transfer_comparisons":conf["family_size"],"G2_queue":D.digest(registered),"all_models_sha256":file_sha(root/"all-models.json"),
         "synthetic_prediction_seal":file_sha(root/"prediction-seal.json"),"negative_controls":failed,
         "preregistration_review_id":review["review_id"],"adapted_baseline_selection_sha256":selected["sha256"]})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["full","stop","resume","compare","synthetic"])
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    setup()
    if a.phase in ("full","stop","resume"): real(a.output,a.phase)
    elif a.phase=="compare": compare(a.output)
    else: synthetic(a.output)
