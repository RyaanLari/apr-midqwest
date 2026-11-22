"""Identical model entry points for registered training and train-only engineering fixtures."""
import io
import math
from pathlib import Path
import random
import time

from core import (D,IMAGES,LABELS,build_vision_model,code_id,encoded,file_sha,lock,model_digest,np,object_get,
                  object_put,psutil,put,read,require,save,sha,torch)


def td(x):
    a=x.detach().contiguous().cpu().numpy()
    return D.digest([a.dtype.str,list(a.shape),sha(a.tobytes())])


def cache(folder,context,construct):
    """Resolve a validated cache key. Publish a blob before its immutable receipt."""
    folder.mkdir(parents=True,exist_ok=True)
    digest=D.digest(context)
    p=folder/(digest+".json")
    start=time.perf_counter()
    with lock(folder):
        if p.exists():
            m=read(p)
            require(m["key"]==context and m["key_sha256"]==digest,"Cache manifest mismatch")
            data=object_get(folder,m["object"])
            return data,m,time.perf_counter()-start,False
        data=construct()
        obj=object_put(folder,data)
        m={"key":context,"key_sha256":digest,"object":obj,"bytes":(folder/(obj+".pt")).stat().st_size,
           "cold_s":time.perf_counter()-start}
        save(p,m)
        return data,m,time.perf_counter()-start,True


class FitData:
    def __init__(self,root,namespace,entries,images,labels,teacher,*,source):
        self.root,self.entries,self.images,self.labels=root,entries,images,labels
        self.ids=[r["rows"][0] for r in entries]
        self.index={v:i for i,v in enumerate(self.ids)}
        require(len(self.index)==len(entries)==len(images)==len(labels),"Mismatched fitting row identities")
        require(teacher.training is False and not any(p.requires_grad for p in teacher.parameters()),"Unfrozen teacher")
        self.source={"study":namespace,"source":source,"ordered_groups":D.digest(entries),"images":td(images),"labels":td(labels),
                     "teacher":model_digest(teacher),"tap":"trunk.relu3/NCHW/native 12x4x4/FP32",
                     "input_transform":"fixed uint8 / 255; no augmentation","execution":"CPU deterministic B64 FP32",
                     "torch":str(torch.__version__),"code":D.digest(code_id())}
        def extract():
            logits,raw=[],[]
            with torch.no_grad():
                for x in images.split(64):
                    a,b=teacher.forward_features(x)
                    logits.append(a.detach())
                    raw.append(b.detach())
            return {"logits":torch.cat(logits),"raw":torch.cat(raw)}
        native,self.native,self.prep_s,self.cold=cache(root/"teacher-native",self.source,extract)
        self.raw,self.logits=native["raw"],native["logits"]
        require(self.raw.shape==(len(images),12,4,4) and self.logits.shape==(len(images),10) and
                not self.raw.requires_grad and not self.logits.requires_grad,"Native tensor contract failed")
        self.bandwidth=D.bandwidth_from_fit_teacher(self.raw[:128])


def targets(data,seed,arm,batches):
    schedule=D.digest(batches)
    context={"native":data.native["object"],"native_key":data.native["key_sha256"],"schedule":schedule,
             "kernel":D.CFG["arms"][arm],"registration":arm,"loss_weight":D.CFG["arms"][arm].get("coefficient",D.CFG["relation_coefficient"]),
             "bandwidth":data.bandwidth,"seed":seed,"pairs":"all upper triangular i<j, no diagonal, row order from tape",
             "beta":D.CFG["huber_beta"],"precision":"FP64 maps/complex128 states"}
    context_id=D.digest(context)
    if arm=="KD":
        return None,context_id,{"cold":False,"lookup_or_build_s":0.,"object":None}
    def create():
        out=[]
        for batch in batches:
            idx=[data.index[x] for x in batch]
            keys=[data.entries[i]["group"] for i in idx]
            out.append(D.teacher_block(data.raw[idx],keys,arm,data.bandwidth,context_id).target)
        return torch.stack(out)
    v,m,elapsed,cold=cache(data.root/"teacher-blocks",context,create)
    require(v.shape==(len(batches),len(batches[0]),len(batches[0])) and not v.requires_grad,"Invalid detached target archive")
    return v,context_id,{"cold":cold,"lookup_or_build_s":elapsed,"receipt":m}


def rng_dump():
    rng=np.random.get_state()
    return {"cpu":torch.get_rng_state(),"python":random.getstate(),
            "numpy":[rng[0],rng[1].tolist(),int(rng[2]),int(rng[3]),float(rng[4])]}


def rng_restore(r):
    torch.set_rng_state(r["cpu"])
    random.setstate(r["python"])
    n=r["numpy"]
    np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))


def job_id(seed,arm):
    return f"{seed}-{arm}"


def state_identity(value):
    if isinstance(value,torch.Tensor): return {"tensor":td(value)}
    if isinstance(value,dict): return {str(k):state_identity(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [state_identity(v) for v in value]
    return value


def load_checkpoint(path):
    record=torch.load(path,map_location="cpu",weights_only=True)
    checksum=record.pop("integrity_sha256")
    require(checksum==D.digest(state_identity(record)),"Intermediate checkpoint content changed")
    return record


def checkpoint(path,body):
    # One atomic checkpoint contains the state and its exact completed trace/cursor.
    buf=io.BytesIO()
    torch.save({**body,"integrity_sha256":D.digest(state_identity(body))},buf)
    put(path,buf.getvalue(),replace=True)


def train(root,data,job,batches,*,stop=None,interval=8):
    seed,arm=job["seed"],job["arm"]
    require(D.digest(batches)==job["ordered_batches_sha256"] and len(batches)==job["steps"]
            and all(len(b)==len(set(b))==len(batches[0]) for b in batches),"Job tape mismatch")
    require(all(i in data.index for batch in batches for i in batch),"Unexpected fitting endpoint")
    require(interval>0 and (stop is None or 0<stop<=len(batches)),"Incorrect bounded stop")
    folder=root/"jobs"/job_id(seed,arm)
    folder.mkdir(parents=True,exist_ok=True)
    with lock(folder):
        record_identity={"job":job,"source":data.source,"native_object":data.native["object"],
                         "bandwidth":data.bandwidth,"configuration":D.digest(D.CFG),"optimizer":"Adam defaults, lr=.001, wd=0"}
        identity=D.digest(record_identity)
        path=folder/"checkpoint.pt"
        final=folder/"endpoint.json"
        if final.exists():
            v=read(final)
            require(v["identity"]==identity and file_sha(path)==v["checkpoint"],"Changed final job checkpoint")
            return v
        start=time.perf_counter()
        blocks,context,block_cost=targets(data,seed,arm,batches)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model=build_vision_model("mnist","student").train()
        initial=model_digest(model)
        optim=torch.optim.Adam(model.parameters(),lr=D.CFG["adam_lr"])
        trace=[]
        segments=[]
        if path.exists():
            old=load_checkpoint(path)
            require(old["identity"]==identity and old["initial"]==initial and old["context"]==context and
                    old["step"]==len(old["trace"])<=len(batches),"Checkpoint belongs to another job")
            model.load_state_dict(old["model"])
            optim.load_state_dict(old["optimizer"])
            rng_restore(old["rng"])
            trace,segments=old["trace"],old["segments"]
        begin=len(trace)
        end=len(batches) if stop is None else stop
        require(end>=begin,"Checkpoint is beyond requested stop")
        cost={"start_step":begin,"target_lookup":block_cost,"unit":"seconds","setup_s":time.perf_counter()-start}
        segments.append(cost)
        last_io=0.
        for k in range(begin,end):
            t0=time.perf_counter()
            idx=[data.index[v] for v in batches[k]]
            keys=[data.entries[i]["group"] for i in idx]
            optim.zero_grad(set_to_none=True)
            logits,raw=model.forward_features(data.images[idx])
            fixed=data.logits[idx]
            ce=torch.nn.functional.cross_entropy(logits,data.labels[idx])
            T=D.CFG["T"]
            kd=T**2*torch.nn.functional.kl_div(torch.log_softmax(logits/T,1),torch.softmax(fixed/T,1),reduction="batchmean")
            loss=D.CFG["ce_coefficient"]*ce+D.CFG["kd_coefficient"]*kd
            rel=0.
            sentinel=None
            if blocks is not None:
                block=D.TargetBlock(tuple(keys),context,arm,data.bandwidth,blocks[k])
                val=D.relation(raw,keys,block,arm,data.bandwidth,context)
                if k==0:
                    rg=torch.autograd.grad(val,raw,retain_graph=True)[0]
                    require(torch.isfinite(rg).all().item(),"Nonfinite relation-only gradient")
                    sentinel={"student_feature_gradient_norm":float(rg.norm()),"teacher_target_requires_grad":block.target.requires_grad}
                rel=float(val.detach())
                loss=loss+D.CFG["arms"][arm].get("coefficient",D.CFG["relation_coefficient"])*val
            require(torch.isfinite(loss).item(),"Nonfinite objective")
            loss.backward()
            grads=[p.grad for p in model.parameters()]
            require(all(g is not None and torch.isfinite(g).all().item() for g in grads),"Invalid student gradient")
            norm=math.sqrt(sum(float(g.norm())**2 for g in grads))
            optim.step()
            trace.append({"step":k+1,"endpoints":D.digest(keys),"pairs":job["pairs_per_update"],"ce":float(ce.detach()),
                          "kd":float(kd.detach()),"relation":rel,"objective":float(loss.detach()),"full_gradient_norm":norm,
                          "gradient_sentinel":sentinel,"update_s":time.perf_counter()-t0})
            if (k+1)%interval==0 or k+1==end:
                ts=time.perf_counter()
                cost.update(stop_step=k+1,elapsed_s=ts-start,prior_checkpoint_io_s=last_io)
                checkpoint(path,{"identity":identity,"initial":initial,"context":context,"step":k+1,
                                 "model":model.state_dict(),"optimizer":optim.state_dict(),"rng":rng_dump(),
                                 "trace":trace,"segments":segments})
                last_io+=time.perf_counter()-ts
        if end<len(batches):
            return {"stopped":end,"identity":identity,"checkpoint":file_sha(path)}
        require(path.is_file() and len(trace)==len(batches),"No complete checkpoint")
        endpoint={"identity":identity,"input_contract":record_identity,"initial":initial,"final":model_digest(model),
                  "checkpoint":file_sha(path),"shape":sum(x.numel() for x in model.parameters()),"steps":end,
                  "trace_tape":D.digest([v["endpoints"] for v in trace]),"trace_fit_seconds":sum(v["update_s"] for v in trace),
                  "latest_checkpoint_io_s":last_io,"segments":segments,"rss_peak_bytes":psutil.Process().memory_info().peak_wset}
        save(final,endpoint)
        return endpoint
