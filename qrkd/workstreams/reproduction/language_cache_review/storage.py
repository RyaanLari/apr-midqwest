"""Independent source-window reconstruction and interval occupancy for the original 165 jobs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[3]
SRC=ROOT/"workstreams/quantum_extensions/language_teacher_cache"

def read(p):return json.loads(p.read_bytes())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def make_tapes(census_dir):
    data=read(census_dir/"census.json")
    assert h(census_dir/"census.json")=="15e2a2c15187e8ff1f137a0af53a05b8877901aec551e6cb76e0af6391bccde0"
    tapes={};weights=[];kinds=[];keys={};witness={}
    for corpus,record in data["datasets"].items():
        path=census_dir/(corpus+"-train-aliases.json")
        assert h(path)==record["splits"]["train"]["ordered_alias_sha256"]
        rows=read(path)
        lens={r["id"]:r["tokens"] for r in rows if r["id"]==r["representative"]}
        names=sorted(lens);window_records={};ordinal=0
        for doc in names:
            n=lens[doc];ws=[]
            for first in range(1,n,511):
                end=min(n,first+511);start=max(0,end-512)
                ws.append((ordinal,start,end,first));ordinal+=1
            window_records[doc]=ws
        for p in record["plans"]:
            seed=p["seed"];stream=[];widths={};hd=hashlib.sha256()
            for epoch in range(3):
                perm=names.copy();random.Random(f"language-order-v1/{seed}/{epoch}").shuffle(perm)
                for doc in perm:
                    for code,start,end,first in window_records[doc]:
                        hd.update((json.dumps([epoch,doc,start,end,first],separators=(",",":"),ensure_ascii=False)+"\n").encode())
                        stream.append(code);widths[code]=end-start
            assert hd.hexdigest()==p["order_sha256"]
            tape=[]
            for k in range(0,len(stream),4):
                group=tuple(stream[k:k+4]);key=(corpus,group);size=len(group)*max(widths[z] for z in group)
                if key not in keys:
                    keys[key]=len(weights);weights.append(size);kinds.append(corpus)
                ident=keys[key];assert weights[ident]==size;tape.append(ident)
            assert len(tape)==p["steps"];tapes[corpus,seed]=np.array(tape,dtype=np.int32)
            witness[f"{corpus}/{seed}"]={"windows":len(stream),"steps":len(tape),"digest":hd.hexdigest()}
    return tapes,np.array(weights,dtype=np.int64),np.array(kinds)=="wikitext2",witness


def peak(jobs,tapes,weights,wiki,policy,cp):
    # Preserve job boundaries, including FT jobs with no teacher visit, for the checkpoint envelope.
    edges=[];pieces=[];persist=[];alternate=[];counter=0
    nkeys=len(weights);seeds=sorted({job["seed"] for job in jobs})
    for job in jobs:
        edges.append(counter)
        t=np.array([],dtype=np.int32) if job["arm"]=="ft" else tapes[job["corpus"],job["seed"]]
        pieces.append(np.r_[-1,t])
        if policy=="global":retain=np.ones(len(t),dtype=bool);scoped=t
        else:retain=wiki[t];scoped=t+nkeys*seeds.index(job["seed"])
        persist.append(np.r_[False,retain]);alternate.append(np.r_[-1,scoped])
        counter+=len(t)+1
    edges.append(counter);obs=np.concatenate(pieces);keep=np.concatenate(persist);ids=np.concatenate(alternate)
    dates=np.flatnonzero(keep);birth=np.full(int(ids[keep].max()+1),counter);death=np.full(len(birth),-1)
    np.minimum.at(birth,ids[keep],dates);np.maximum.at(death,ids[keep],dates)
    accepted=death>=0
    diff=np.zeros(counter+1,dtype=np.int64)
    sizes=weights[np.flatnonzero(accepted)%nkeys]
    np.add.at(diff,birth[accepted],sizes);np.add.at(diff,death[accepted]+1,-sizes)
    live=np.cumsum(diff)[:-1]
    ephemeral=(obs>=0)&~keep;live[ephemeral]+=weights[obs[ephemeral]]
    cell_peaks=np.array([max(live[a:b]) for a,b in zip(edges[:-1],edges[1:])],dtype=np.int64)
    best=int(cell_peaks.argmax());peak=int(cell_peaks[best]);budget=(np.arange(len(jobs),dtype=np.int64)+2)*cp
    assert int(budget[-1])==(len(jobs)+1)*cp
    joined={}
    for bytes_per_position in (1536,3072):
        values=cell_peaks*bytes_per_position+budget;b=int(values.argmax())
        joined[str(bytes_per_position)]={"bytes":int(values[b]),"job":b,"job_id":jobs[b]["id"]}
    visits=int(np.sum(obs>=0))
    captures=int(accepted.sum()+ephemeral.sum())
    return {"captures":captures,"hits":visits-captures,"visits":visits,"peak_job":best,
        "peak_job_id":jobs[best]["id"],"peak_positions":peak,"fp16":1536*peak,"fp32":3072*peak,
        "joint_budget":joined}


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--census",type=Path,required=True);a.add_argument("--output",type=Path,required=True);args=a.parse_args()
    psutil.Process().cpu_affinity([0])
    jobs=read(args.census/"portable/queue.json")["jobs"];assert jobs==read(args.census/"queue.json")["jobs"]
    assert len(jobs)==165 and len({j["id"] for j in jobs})==165
    tapes,weights,wiki,witness=make_tapes(args.census);assert len(witness)==15
    cp=read(ROOT/"workstreams/reproduction/rep002/cost.json")["basis"]["earlier_checkpoint_bytes"]
    result={"registered_tapes":witness,"jobs":len(jobs),"keys":len(weights),
        "permanent_positions":int(weights.sum()),"permanent_fp16":int(weights.sum())*1536,
        "permanent_fp32":int(weights.sum())*3072,"single_checkpoint":cp,
        "global":peak(jobs,tapes,weights,wiki,"global",cp),"selective":peak(jobs,tapes,weights,wiki,"selective",cp)}
    args.output.with_suffix(".calculated.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    reference=read(SRC/"lifetime.json")
    for ours,name in (("global","original_global_last_use"),("selective","original_cache_only_wikitext_per_seed_else_stream")):
        b=reference["policies"][name];o=result[ours]
        assert (o["captures"],o["hits"],o["visits"],o["fp16"],o["fp32"])==(b["captures"],b["exact_cache_hit_visits"],b["teacher_batch_visits"],b["peak_fp16_payload_bytes"],b["peak_fp32_payload_bytes"])
        for d,s in (("fp16","1536"),("fp32","3072")):
            assert o["joint_budget"][s]["bytes"]==b["max_same_job_cache_plus_checkpoint_budget_"+d][0], (ours,d,o["joint_budget"][s],b["max_same_job_cache_plus_checkpoint_budget_"+d])
    assert result["keys"]==261131 and result["permanent_positions"]==213188641
    args.output.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print("Exact source-derived resource envelopes independently matched.",flush=True)
