"""Read-only review of real feature, checkpoint, split, pair, and purpose provenance."""
import datetime
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import time
import unicodedata
from unittest.mock import patch

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import psutil
psutil.Process().cpu_affinity([2])
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"src"))
from qrkd.feature_bank import TrajectoryBank

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
PURPOSE = {"fit":"fit","validation":"validate","late":"late_score"}


def read(path):
    return json.loads(path.read_bytes())


def digest_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def meta(path):
    return {"sha256":sha(path),"bytes":path.stat().st_size}


def array_sha(array):
    return digest_bytes(np.ascontiguousarray(array).tobytes())


def bind(path,expected):
    actual=sha(path)
    assert actual==expected, (str(path),actual,expected)
    return actual


def verify_receipts(canon):
    files={}
    for p in sorted((ROOT/"research/evidence/retained").glob("BANK-001-B1*.json")):
        r=read(p)
        store=canon/r["canonical_directory"]
        result={u.relative_to(store).as_posix():meta(u) for u in store.rglob("*") if u.is_file()}
        assert result==r["files"]
        files[r["run_id"]]=result
    assert len(files)==3
    return files


def access(bank,language):
    total_rejects=0
    accepted=[]
    matrices={}
    teacher_record={}
    pairs_record={}
    all_ids=set()
    all_groups=set()
    for name,purpose in PURPOSE.items():
        levels=bank.steps[:{"fit":1,"validation":2,"late":3}[name]]
        m=bank.manifest["cohorts"][name]
        assert set(m["students"])=={str(s) for s in levels}
        assert all((bank.root/f"{name}.student_{step:03d}.npz").exists()==(step in levels) for step in bank.steps)
        def forbidden(steps,uses):
            nonlocal total_rejects
            for step,use in itertools.product(steps,uses):
                with patch.object(bank,"_file",side_effect=AssertionError("forbidden call touched a file")):
                    try:
                        bank.load(name,step,purpose=use)
                    except ValueError:
                        total_rejects+=1
                    else:
                        raise AssertionError((name,step,use))
        forbidden(bank.steps,[s for s in list(PURPOSE.values())+["wrong"] if s!=purpose])
        forbidden([step for step in bank.steps if step not in levels]+[-1,bank.steps[-1]+1,True,0.,str(0)], [purpose])
        for s in levels:
            touched=[]
            method=bank._file
            def inspect(path):
                touched.append(path)
                return method(path)
            with patch.object(bank,"_file",side_effect=inspect):
                cell=bank.load(name,s,purpose=purpose)
            expected={m["rows"],m["students"][str(s)],m["teacher"],m["pairs"]}
            assert len(touched)==4 and set(touched)==expected
            keys=cell.keys
            group={row["group_id"] for row in cell.rows}
            if s==0:
                assert not all_ids.intersection(keys) and not all_groups.intersection(group)
                all_ids.update(keys)
                all_groups.update(group)
                matrices[name]=cell
            p=cell.pairs
            n=len(keys)
            assert len(set(keys))==n and (p[:,0]<p[:,1]).all()
            i,j=p.T
            ranks=i*(2*n-i-1)//2+j-i-1
            draw=random.Random(m["pair_seed"]).sample(range(math.comb(n,2)),m["pair_count"])
            assert ranks.tolist()==draw
            endpoints=tuple((keys[a],keys[b]) for a,b in p)
            assert cell.endpoint_pairs()==endpoints and np.array_equal(cell.pair_indices(endpoints),p)
            teacher_digest=array_sha(cell.teacher)
            pair_digest=array_sha(p)
            assert teacher_record.setdefault(name,teacher_digest)==teacher_digest
            assert pairs_record.setdefault(name,pair_digest)==pair_digest
            assert all(not a.flags.writeable for a in (cell.student,cell.teacher,cell.pairs,cell.valid))
            a,t=cell.vectors("token_binmean32_v1" if language else "flatten_chw_C")
            if language:
                for src,v in [(cell.student,a),(cell.teacher,t)]:
                    ref=np.stack([block.mean(1) for block in np.split(src,32,axis=1)],axis=1)
                    assert np.array_equal(ref,v)
            else:
                for src,v in [(cell.student,a),(cell.teacher,t)]:
                    assert np.array_equal(v[:,1*16+2*4+3],src[:,1,2,3])
            accepted.append({"cohort":name,"step":s,"rows":n,"pairs":len(p),"groups":len(group),
                             "student_shape":list(cell.student.shape),"teacher_shape":list(cell.teacher.shape),
                             "pair_bytes_sha256":pair_digest,"teacher_raw_sha256":teacher_digest,
                             "student_raw_sha256":array_sha(cell.student)})
        try:
            matrices[name].pair_indices([(matrices[name].keys[0],"unknown")])
        except ValueError:
            pass
        else:
            raise AssertionError("Foreign endpoint accepted")
    for name,cell in matrices.items():
        alt=next(a for k,a in matrices.items() if k!=name)
        try:
            cell.pair_indices([(cell.keys[0],alt.keys[0])])
        except ValueError:
            pass
        else:
            raise AssertionError("Cross-cohort endpoint accepted")
    assert len(accepted)==6
    return {"access_denied_before_file_open":total_rejects,"admitted":accepted},matrices


def vision(canon,bank,cells):
    idx=canon/"data/vision/MNIST/raw"
    images_path,labels_path=idx/"train-images-idx3-ubyte",idx/"train-labels-idx1-ubyte"
    for path in (images_path,labels_path):
        assert meta(path)==bank.manifest["source_files"]["MNIST/raw/"+path.name]
    with images_path.open("rb") as f:
        assert struct.unpack(">4I",f.read(16))==(2051,60000,28,28)
    with labels_path.open("rb") as f:
        assert struct.unpack(">2I",f.read(8))==(2049,60000)
    images=np.memmap(images_path, mode="r",dtype="u1",offset=16,shape=(60000,28,28))
    labels=np.memmap(labels_path, mode="r",dtype="u1",offset=8)
    train=canon/"artifacts/train-001-t1-mnist-fixed"
    manifest=train/"dataset.json"
    bind(manifest,bank.manifest["source_dataset_manifest_sha256"])
    split=read(manifest)
    blocked=set(split["train"])|set(split["dev"])
    assert len(blocked)==320
    pixel_used={array_sha(images[i]) for i in blocked}
    ids=set(blocked)
    for c in cells.values():
        for row in c.rows:
            i=row["idx"]
            hashed=array_sha(images[i])
            assert row["official_split"]=="train" and row["valid"] is True and row["view"]=="fixed-unit-scale-v1"
            assert hashed==row["pixel_sha256"] and int(labels[i])==row["label"]
            assert i not in ids and hashed not in pixel_used and row["key"]==f"mnist/train/{i:05d}/fixed-unit-scale-v1"
            ids.add(i)
            pixel_used.add(hashed)
    draws=[]
    labels_by_key={r["key"]:r["label"] for r in cells["validation"].rows}
    all_ids=set()
    for seed,decl in zip((127,257,521),read(bank.root/"development_draws.json"),strict=True):
        keys=sorted(labels_by_key)
        random.Random(seed).shuffle(keys)
        keys=keys[:24]
        assert seed==decl["seed"] and keys==decl["ordered_keys"] and not all_ids.intersection(keys)
        all_ids.update(keys)
        agreements=sum(labels_by_key[a]==labels_by_key[b] for a,b in itertools.combinations(keys,2))
        assert 0<agreements<276
        draws.append({"seed":seed,"class_equal":agreements,"class_unequal":276-agreements,
                      "ordered_key_sha256":digest_bytes(json.dumps(keys,separators=(",",":")).encode())})
        assert draws[-1]["ordered_key_sha256"]==decl["ordered_key_sha256"]
    assert len(all_ids)==72
    check={}
    rows=[7,34,79,116]
    selected=[cells["late"].rows[i]["idx"] for i in rows]
    pixel_input=torch.from_numpy(images[selected].astype(np.float32)).unsqueeze(1)/255
    for name,info in bank.manifest["models"].items():
        checkpoint=train/info["checkpoint"]
        hashed=bind(checkpoint, info["checkpoint_sha256"])
        teacher=name=="teacher"
        step=0 if teacher else int(name.split("_")[1])
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)["state" if teacher else "model"]
        with torch.inference_mode():
            z=pixel_input
            for layer in ("conv1","conv2"):
                z=F.conv2d(z,state["trunk."+layer+".weight"],padding=1).relu()
            z=F.adaptive_avg_pool2d(F.max_pool2d(z,2),(4,4))
            z=F.conv2d(z,state["trunk.conv3.weight"]).relu().numpy()
        cell=bank.load("late",step,purpose="late_score")
        expected=(cell.teacher if teacher else cell.student)[rows]
        err=float(np.max(np.abs(expected-z)))
        assert err<=3e-6, (name,err)
        check[name]={"checkpoint_sha256":hashed,"max_abs":err,"stored_bytes_sha256":array_sha(expected),
                     "recomputed_bytes_sha256":array_sha(z)}
    return {"rows_verified":len(ids)-len(blocked),"excluded_train_dev":len(blocked),"d1_validation":draws,
            "reextracted_image_ids":selected,"raw_idx_sha256":{p.name:sha(p) for p in (images_path,labels_path)},"features":check}


def hidden_from_state(get,tokens,layers,heads):
    # The pinned HF GPT-2 Conv1D weights are stored in [input,output] order.
    ids=torch.tensor(tokens)
    x=get("wte.weight")[ids]+get("wpe.weight")[:len(tokens)]
    width=x.shape[1]
    head_width=width//heads
    def norm(x,key):
        return F.layer_norm(x,(width,),get(key+".weight"),get(key+".bias"),1e-5)
    def affine(x,key):
        return torch.addmm(get(key+".bias"),x,get(key+".weight"))
    deny=torch.ones(len(tokens),len(tokens),dtype=torch.bool).triu(1)
    for layer in range(layers):
        k="h."+str(layer)
        mixed=affine(norm(x,k+".ln_1"),k+".attn.c_attn")
        q,key,v=[t.reshape(len(tokens),heads,head_width).transpose(0,1) for t in mixed.chunk(3,-1)]
        scores=(q@key.transpose(-2,-1))/math.sqrt(head_width)
        attention=(scores.masked_fill(deny,-torch.inf).softmax(-1)@v).transpose(0,1).reshape(len(tokens),width)
        x=x+affine(attention,k+".attn.c_proj")
        ff=affine(norm(x,k+".ln_2"),k+".mlp.c_fc")
        activated=(.5*ff)*(1+torch.tanh(math.sqrt(2/math.pi)*(ff+.044715*ff.pow(3))))
        x=x+affine(activated,k+".mlp.c_proj")
    return norm(x,"ln_f").numpy()


def wiki(canon,bank,cells):
    model=canon/"artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model"
    source=canon/"artifacts/spec002-language-sources-20261122T045645Z"
    ident=bank.manifest["source_identity"]
    bind(model.parent/"acquisition.json",ident["acquisition_sha256"])
    bind(source/"manifest.json",ident["manifest_sha256"])
    bind(model/"tokenizer.json",ident["tokenizer_sha256"])
    tokenizer=Tokenizer.from_file(str(model/"tokenizer.json"))
    rows={}
    for name,filename,expect in [("train","wikitext2-train.jsonl",ident["train_sha256"]),
                                 ("validation","wikitext2-dev.jsonl",bank.manifest["prepared_dev_sha256"])]:
        p=source/"prepared"/filename
        bind(p,expect)
        with p.open(encoding="utf-8") as f:
            for line in f:
                row=json.loads(line)
                assert row["split"]==name and row["document_id"] not in rows
                rows[row["document_id"]]=row
    seen,groups,texts=set(),set(),set()
    pools={}
    for name in ("trajectory","fit","validation","late"):
        docs=read(bank.root/(name+".prefixes.json"))
        pools[name]=docs
        for d in docs:
            i=d["document_id"]
            raw=rows[i]
            assert raw["split"]==("train" if name in ("fit","trajectory") else "validation")
            assert raw["source_group"]==d["source_group"] and i not in seen and raw["source_group"] not in groups
            source_text=unicodedata.normalize("NFC",raw["text"].replace("\r\n","\n").replace("\r","\n"))
            hashed=digest_bytes(source_text.encode())
            assert hashed==d["text_sha256"] and hashed not in texts
            toks=tokenizer.encode(source_text,add_special_tokens=False).ids
            assert toks[:24]==d["prefix"] and len(toks)==d["doc_tokens"] and d["attention_mask"]==[True]*24
            seen.add(i); groups.add(raw["source_group"]); texts.add(hashed)
            if name in cells:
                rr=[r for r in cells[name].rows if r["document_id"]==i]
                assert len(rr)==8 and [r["offset"] for r in rr]==[1,3,6,9,12,15,18,21]
                for r in rr:
                    pos=r["offset"]
                    assert (r["window_start"],r["window_end"],r["token_id"],r["next_token_id"])==(0,24,toks[pos],toks[pos+1])
                    assert (r["official_split"],r["group_id"])==(raw["split"],raw["source_group"])
                    assert json.loads(r["key"])==["prefix0-24",i,pos,toks[pos]] and r["valid"] is True
    assert [len(v) for v in pools.values()]==[8,24,24,16]
    events=read(bank.root/"trajectory.json")
    assert [r["step"] for r in events]==[1,2,3,4] and all(r["valid_targets"]==46 for r in events)
    assert [i for r in events for i in r["document_ids"]]==[d["document_id"] for d in pools["trajectory"]]
    doc=pools["validation"][11]
    indexes=[i for i,r in enumerate(cells["validation"].rows) if r["document_id"]==doc["document_id"]]
    positions=[cells["validation"].rows[i]["offset"] for i in indexes]
    records={}
    for key,info in bank.manifest["models"].items():
        teacher=key=="teacher"
        path=(model if teacher else bank.root)/info["checkpoint"]
        hashed=bind(path,info["checkpoint_sha256"])
        records[key]={"checkpoint_sha256":hashed}
        if key=="student_4":
            continue
        with torch.inference_mode():
            if teacher:
                with safe_open(str(path),framework="pt",device="cpu") as archive:
                    hidden=hidden_from_state(archive.get_tensor,doc["prefix"],12,12)
            else:
                sd=torch.load(path,weights_only=True,map_location="cpu")
                hidden=hidden_from_state(lambda k:sd["transformer."+k],doc["prefix"],6,4)
        cell=bank.load("validation",0 if teacher else int(key.split("_")[1]),purpose="validate")
        expected=(cell.teacher if teacher else cell.student)[indexes]
        actual=hidden[positions]
        err=float(np.max(np.abs(expected-actual)))
        assert err<= (4e-4 if teacher else 2e-5),(key,err)
        records[key].update(max_abs=err,stored_bytes_sha256=array_sha(expected),recomputed_bytes_sha256=array_sha(actual))
    return {"source_documents":len(rows),"reencoded_prefixes":len(seen),"unique_groups":len(groups),
            "unique_texts":len(texts),"token_rows_verified":sum(len(c.rows) for c in cells.values()),
            "selected_doc":doc["document_id"],"selected_prefix_sha256":digest_bytes(json.dumps(doc["prefix"]).encode()),
            "positions":positions,"token_ids":[doc["prefix"][i] for i in positions],"features":records,
            "doc_counts":{n:len(d) for n,d in pools.items()}}


if __name__=="__main__":
    canon,out=map(Path,sys.argv[1:])
    out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    record={"id":"BANK-001-R1-20261122","start":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "clean":not subprocess.check_output(["git","status","--porcelain"],text=True).strip(),
            "torch":torch.__version__,"numpy":np.__version__,"pid":os.getpid(),"affinity":psutil.Process().cpu_affinity(),
            "threads":torch.get_num_threads(),"device":"CPU","status":"running"}
    try:
        record["receipts"]=verify_receipts(canon)
        producer=read(ROOT/"research/evidence/BANK-001-B1.json")
        for tag,capture in zip(("mnist","wikitext"),producer["captures"],strict=True):
            bank=TrajectoryBank(canon/capture["canonical_relative"],expected_manifest_sha256=capture["manifest_sha256"])
            a,cells=access(bank,tag=="wikitext")
            record[tag]={"access":a}
            record[tag]["source"]=(wiki if tag=="wikitext" else vision)(canon,bank,cells)
        record["status"]="passed"
    except Exception as err:
        record.update(status="failed",error=repr(err))
        raise
    finally:
        record.update(end=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      wall_seconds=time.perf_counter()-started,peak_working_set=psutil.Process().memory_info().peak_wset)
        (out/"bank-review.json").write_bytes((json.dumps(record,indent=2,allow_nan=False)+"\n").encode())
        print(record["status"],record.get("error",""),out)
