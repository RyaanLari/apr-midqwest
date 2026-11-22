"""Independent sealed-cohort, training-archive, label-free prediction, interval and resource audit."""
from replay import *
import math
import statistics
import numpy as np
from scipy.stats import t as student_t

CAN=Path("C:/Users/Ryaan/Desktop/qrkd")
PRODUCER=Path("C:/Users/Ryaan/.codex/worktrees/qrkd-reviewer/qrkd/artifacts/REV-002-R1")
OUT=ROOT/"artifacts/rev002-independent-r1-20261122"
SEAL="e1fb9afb3bcce91bd8a5d881f4232256ef1b396f"
def git(ref,path):
    return subprocess.check_output(["git","show",f"{ref}:{path}"],cwd=ROOT)
def h(b):return hashlib.sha256(b).hexdigest()
def compact(x):return json.dumps(x,separators=(",",":"),sort_keys=True).encode()
def loadpt(p):return torch.load(p,map_location="cpu",weights_only=True)
def lineage(n):
    art=CAN/"artifacts"
    raw=(CAN/"data/vision/MNIST/raw/train-images-idx3-ubyte").read_bytes()
    assert h(raw)==n.EN["data_sha256"] and len(raw)==16+60000*784
    pixels=np.frombuffer(raw,dtype=np.uint8,offset=16).reshape(-1,28,28)
    groups=[h(p.tobytes()) for p in pixels];assert len(set(groups))==60000
    exclusions={}
    for name,path in [("p1","proto001-group-ledger-v1/vision/mnist.selected.json"),("train001","train-001-t1-mnist-fixed/dataset.json")]:
        o=read(art/path);exclusions[name]=set(o["train"])|set(o["dev"])
    bank=set().union(*(v["group_hashes"] for v in read(art/"BANK-001-B1-MNIST-20261122/manifest.json")["cohorts"].values()))
    exclusions["bank"]={i for i in range(60000) if h(f"mnist/train/{i:05d}".encode()) in bank}
    exclusions["ext006"]={x["idx"] for c in read(art/"EXT-006-R1-20261122/capture.json")["cells"].values() for x in c["rows"]}
    old=json.loads(git("4f80e6e","workstreams/tensor_networks/sur002/cohorts.json"))
    exclusions["sur002"]=set(old["train"]+old["probes"]+old["quality"])
    old=json.loads(git("f77bef3","workstreams/quantum_extensions/ext004_preparation/g2/components.json"))
    exclusions["ext004"]={k for lane in ("fit","development") for x in old[lane] for k in x["rows"]}
    used=set().union(*exclusions.values());initial=len(used)
    fit=np.array([int.from_bytes(hashlib.sha256(compact(["qrkd-PROTO001-v1-dev-groups","mnist",g])).digest()[:4],"big")*10000//2**32 < 9000 for g in groups])
    for lane,size in (("fit",512),("probe",32),("quality",256)):
        ids=sorted((i for i in range(60000) if i not in used and fit[i]==(lane!="quality")),key=lambda i:h(compact(["REV-002-R1",lane,groups[i]])))[:size]
        assert ids==n.EN["physical_ids"][lane] and [groups[i] for i in ids]==n.EN["group_digests"][lane];used.update(ids)
    assert len(used)==initial+800
    return pixels,dict(prior_exclusion_union=initial,individual={k:len(v) for k,v in exclusions.items()},new_disjoint=[512,32,256])
def images(pixels,ids,shifted):
    data=pixels[ids].astype("float32")/np.float32(255.)
    if shifted:
        data=np.roll(data,2,axis=2)*np.float32(.7)
        data[:,:,:2]=0
    return torch.from_numpy(data[:,None])
def archive(n):
    blob=git(SEAL,"workstreams/reviewer/rev002/training_seal.json");seal=json.loads(blob)
    assert h(blob)=="cac99bf5bcaccf442e85e742533052311519f183d0b5ce3a29032c44add87099"
    for name,d in seal["files"].items():assert sha(PRODUCER/name)==d
    assert len(seal["files"])==313 and not seal["failures"]
    cfg=n.CFG;recs={};teacher=set();state_count=0;map_count=0;loss_error=0.;gradient_error=0.;capdiff=0.;map_ranks=[]
    setup=read(PRODUCER/"setup.json")
    for role,dig in setup["upstream"].items():assert sha(CAN/f"artifacts/SUR-001-D1-20261122/fit/mnist-EXT-YZ3-F-v1-{role}/NY-refresh.pt")==dig
    assert sha(CAN/"artifacts/base002-comparative-teacher-mnist-d1/teacher.pt")==cfg["teacher"]
    for seed in cfg["seeds"]:
        batch,idx=tape(n.EN,seed);ins=set()
        for arm in cfg["arms"]:
            folder=PRODUCER/f"{seed}-{arm}";r=read(folder/"result.json");recs[seed,arm]=r
            assert r["status"]=="complete" and r["failure"] is None and r["source"]=="171e4a8fd2e7c6bd40e3467f0c698ff04921b260"
            assert r["seed"]==seed and r["arm"]==arm and r["tape"]==n.EN["schedules"][str(seed)] and r["training_examples"]==1024
            assert [u["step"] for u in r["updates"]]==list(range(1,65))
            for u in r["updates"]:
                assert all(math.isfinite(u[k]) for k in ("ce","kd","relation","objective","optimizer_wall"))
            teacher.add(r["teacher"]);ins.add(r["init"]);assert r["init"]==r["states"]["0"]
            model=n.build_vision_model("mnist","student")
            for step in (0,16,32,48,64):
                model.load_state_dict(loadpt(folder/f"step{step}.pt"));assert n.model_digest(model)==r["states"][str(step)]
                state_count+=1
            if seed==SEED and arm in ARMS:
                o=read(OUT/(arm+".json"));assert o["states"]==r["states"] and o["teacher"]==r["teacher"]
                for vals,u in zip(o["updates"],r["updates"]):
                    loss_error=max(loss_error,*[abs(a-u[b]) for a,b in zip(vals,("ce","kd","relation","objective"))])
                f=loadpt(OUT/(arm+"-first.pt"));g=loadpt(folder/"step1_grad_update.pt")
                gradient_error=max(gradient_error,*[(f[k]-g[k]).abs().max().item() for k in ("g","delta")])
            assert [s["step"] for s in r["refits"]]==([16,32,48] if arm=="YZ3-ONLINE16" else [])
            for j,s in enumerate(r["refits"]):
                step=s["step"];ids=batch[step-2][:8]+batch[step-1][:8]
                assert ids==s["ids"] and s["history"]==[step-1,step] and s["views"]==[step>33,step>=33] and s["n_oracle_gram"]==512
                maps=loadpt(folder/f"map{step}.pt");map_count+=1;map_ranks.append(s["ranks"])
                if seed==SEED:
                    m=o["refresh"][j]
                    assert m["ranks"]==s["ranks"] and s["ids"]==m["ids"] and m["views"]==s["views"]
                    for role,mp in maps.items():assert m["tensors"][role]=={k:h(v.numpy().tobytes()) for k,v in mp.items()}
        assert len(ins)==1
        for st in (0,16,32,48,64):
            f=loadpt(PRODUCER/f"{seed}-R2-exact/step{st}.pt");g=loadpt(PRODUCER/f"{seed}-R2-cap2/step{st}.pt")
            capdiff=max(capdiff,*[(f[k]-g[k]).abs().max().item() for k in f])
    assert loss_error<1e-11 and gradient_error==0 and len(teacher)==1
    return recs,dict(files=313,archive_states=state_count,verified_complete_updates=42*64,replay_updates=5*64,replay_max_loss_error=loss_error,replay_max_gradient_and_delta_error=gradient_error,map_snapshots=map_count,replay_maps_by_role=6,online_ranks=sorted({tuple(sorted(m.items())) for m in map_ranks}),cap2_exact_all_model_states_max_absolute=capdiff)
def quality(n,pixels):
    q=PRODUCER/"quality.json";assert sha(q)=="b93bd014b694ed52fc82183428f19b64751f60a84f70fe3ed67d2647807b5f98"
    data=read(q);ids=n.EN["physical_ids"]["quality"];assert data["physical_ids_sha256"]==h(compact(ids))
    assert data["seal_sha256"]=="cac99bf5bcaccf442e85e742533052311519f183d0b5ce3a29032c44add87099"
    labels=None;maxerr=0.;rows={};own=0
    for r in data["rows"]:
        key=(r["seed"],r["arm"],r["step"],r["view"]);assert key not in rows
        model=n.build_vision_model("mnist","student").eval()
        ownfile=OUT/f"{r['arm']}-{r['step']}.pt"
        use= r["seed"]==SEED and r["arm"] in ARMS
        path=ownfile if use else PRODUCER/f"{r['seed']}-{r['arm']}/step{r['step']}.pt"
        own+=int(use);model.load_state_dict(loadpt(path));im=images(pixels,ids,r["view"]=="shifted")
        with torch.no_grad():z=torch.cat([model(x) for x in im.split(64)]).numpy().astype("float64")
        assert np.argmax(z,axis=1).tolist()==r["prediction"]
        ls=np.logaddexp.reduce(z,axis=1)[:,None]-z;ce=np.array(r["ce"])
        # Match each released per-example CE to all classes; no access to a label file.
        valid=np.abs(ls-ce[:,None])<2e-13
        if labels is None:labels=valid
        else:labels &= valid
        assert np.all(np.any(labels,axis=1))
        rows[key]=r;maxerr=max(maxerr,float(np.max(np.min(np.abs(ls-ce[:,None]),axis=1))))
    assert len(rows)==168 and np.all(labels.sum(1)==1)
    y=labels.argmax(1);assert all(int(np.sum(np.asarray(r["prediction"])==y))==r["correct"] and abs(np.mean(r["ce"])-r["mean_ce"])<5e-15 and r["count"]==256 for r in rows.values())
    inf=read(PRODUCER/"inference.json");summary={}
    for arm,ref in [("R2-cap1","R2-exact"),("R2-cap2","R2-exact"),("YZ3-NY16","YZ3-exact"),("YZ3-ONLINE16","YZ3-exact")]:
        s={}
        for metric,column,edge,scale in [("accuracy","correct",.01,256),("ce","mean_ce",.03,1)]:
            diff=np.asarray([(rows[seed,arm,64,"shifted"][column]-rows[seed,ref,64,"shifted"][column])/scale for seed in n.CFG["seeds"]])
            s[metric]={}
            for label,p in [("simultaneous_95",.05/8),("simultaneous_tost",.05/4)]:
                width=float(student_t.isf(p,5)*diff.std(ddof=1)/math.sqrt(6));lo,hi=diff.mean()+np.array([-width,width])
                def snap(x):return next((v for v in (-edge,edge) if abs(x-v)<=16*math.ulp(max(1,abs(x)))),x)
                a,b=snap(lo),snap(hi)
                call="equivalent" if a>-edge and b<edge else "higher" if a>edge else "lower" if b< -edge else "unresolved"
                assert np.max(np.abs(np.array([lo,hi])-inf[arm][metric][label]))<1e-12 and call==inf[arm][metric][label+"_decision"]
                s[metric][label]=[lo,hi,call]
            s[metric]["mean"]=float(diff.mean())
        summary[arm]=s
    return dict(rows=len(rows),own_checkpoint_rows=own,per_image_entries=len(rows)*256,max_ce_abs_error=maxerr,raw_label_accesses=0,common_singleton_labels=len(y),primary=summary)
if __name__=="__main__":
    torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    n=snapshot(OUT);p,line=lineage(n);r,arch=archive(n);qc=quality(n,p)
    save(OUT/"base-audit.json",dict(lineage=line,archive=arch,quality=qc));print(arch,qc["primary"])
