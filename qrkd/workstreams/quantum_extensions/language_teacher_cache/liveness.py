"""Peak exact hidden-cache occupancy in the unmodified registered execution order."""
import argparse
from array import array
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess

import psutil


def git_json(path):
    return json.loads(subprocess.check_output(["git","show","b27b471b:"+path]))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(repo,source,summary):
    census_bytes=(source/"census.json").read_bytes()
    assert digest(census_bytes)==summary["census_sha256"]
    census=json.loads(census_bytes)
    i2size=[]
    tapes={}
    for corpus,c in census["datasets"].items():
        alias=(source/(corpus+"-train-aliases.json")).read_bytes()
        assert digest(alias)==c["splits"]["train"]["ordered_alias_sha256"]
        rows=json.loads(alias)
        sizes={r["id"]:r["tokens"] for r in rows if r["representative"]==r["id"]}
        windows={}
        for doc,size in sizes.items():
            pieces=[]
            for first in range(1,size,511):
                end=min(size,first+511)
                pieces.append((doc,max(0,end-512),end,first))
            windows[doc]=pieces
        mapping={}
        for plan in c["plans"]:
            key=(plan["seed"],corpus)
            tape=tapes[key]=array("I")
            batch=[]
            checks=hashlib.sha256()
            def complete():
                k=tuple(batch)
                if k not in mapping:
                    mapping[k]=len(i2size)
                    i2size.append(len(k)*max(e-s for _,s,e,_ in k))
                tape.append(mapping[k])
                batch.clear()
            for epoch in range(3):
                order=sorted(sizes)
                random.Random(f"language-order-v1/{key[0]}/{epoch}").shuffle(order)
                for doc in order:
                    for w in windows[doc]:
                        checks.update((json.dumps([epoch,*w],ensure_ascii=False,separators=(",",":"))+"\n").encode())
                        batch.append(w)
                        if len(batch)==4:
                            complete()
            if batch:
                complete()
            assert checks.hexdigest()==plan["order_sha256"] and len(tape)==plan["steps"]
        assert len(mapping)==summary["corpora"][corpus]["unique_exact_batch_all_seeds_epochs"]["keys"]
    return tapes,i2size


def simulate(segments,tapes,sizes,cp,keep=lambda job:True):
    total_captured=total_positions=events=peak_positions=peak_keys=0
    peak_at=None
    combined={1536:(0,None),3072:(0,None)}
    for segment in segments:
        remaining=Counter()
        for seq,seed,arm,corpus in segment:
            if arm!="ft" and keep((seq,seed,arm,corpus)):
                remaining.update(tapes[seed,corpus])
        live=set()
        active=0
        for job in segment:
            seq,seed,arm,corpus=job
            # Prior retained optimizer checkpoints, one current checkpoint and its atomic .next.
            checkpoint_budget=(seq+2)*cp
            jobpeak=active
            if arm!="ft":
                retained=keep(job)
                for k in tapes[seed,corpus]:
                    events+=1
                    obj=sizes[k]
                    if k not in live:
                        total_captured+=1
                        total_positions+=obj
                        if retained:
                            live.add(k)
                            active+=obj
                    # A streaming entry can be consumed and dropped instantly.
                    observed=active if retained else active+obj
                    jobpeak=max(jobpeak,observed)
                    peak_keys=max(peak_keys,len(live)+(not retained))
                    if observed>peak_positions:
                        peak_positions,peak_at=observed,job
                    if retained:
                        remaining[k]-=1
                        if remaining[k]==0:
                            live.remove(k)
                            active-=obj
            for size in combined:
                cost=jobpeak*size+checkpoint_budget
                if cost>combined[size][0]:
                    combined[size]=(cost,job)
        assert not live and active==0
    return {"captures":total_captured,"captured_positions":total_positions,"teacher_batch_visits":events,
            "exact_cache_hit_visits":events-total_captured,"peak_keys":peak_keys,"peak_at_job":peak_at,
            "peak_padded_positions":peak_positions,"peak_fp16_payload_bytes":1536*peak_positions,
            "peak_fp32_payload_bytes":3072*peak_positions,
            "max_same_job_cache_plus_checkpoint_budget_fp16":combined[1536],
            "max_same_job_cache_plus_checkpoint_budget_fp32":combined[3072]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--census-dir",type=Path,required=True)
    p.add_argument("--sizes",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    psutil.Process().cpu_affinity([2])
    spec=git_json("configs/experiments/rep002_language_l1.json")
    cost=git_json("workstreams/reproduction/rep002/cost.json")
    sizes=json.loads(a.sizes.read_bytes())
    tapes,weights=build(spec,a.census_dir,sizes)
    cp=cost["basis"]["earlier_checkpoint_bytes"]
    flat=[(seed,arm,corpus) for seed in spec["paired_seeds"] for arm in spec["arm_order"] for corpus in spec["corpus_order"]]
    jobs=[(i,*job) for i,job in enumerate(flat)]
    q=json.loads((a.census_dir/"queue.json").read_bytes())
    assert [j["id"] for j in q["jobs"]]==[f"rep002-l1-{c}-{arm}-{seed}" for _,seed,arm,c in jobs]
    by_seed=[[job for job in jobs if job[1]==s] for s in spec["paired_seeds"]]
    hypothetical=[(s,arm,c) for s in spec["paired_seeds"] for c in spec["corpus_order"] for arm in spec["arm_order"]]
    hypothetical=[(i,*job) for i,job in enumerate(hypothetical)]
    by_cell=[[job for job in hypothetical if job[1]==s and job[3]==c] for s in spec["paired_seeds"] for c in spec["corpus_order"]]
    policies={
        "original_global_last_use":simulate([jobs],tapes,weights,cp),
        "original_regenerate_each_seed":simulate(by_seed,tapes,weights,cp),
        "original_regenerate_each_fit":simulate([[job] for job in jobs],tapes,weights,cp),
        "original_cache_only_wikitext_per_seed_else_stream":simulate(by_seed,tapes,weights,cp,lambda j:j[3]=="wikitext2"),
        "original_stream_every_batch":simulate([jobs],tapes,weights,cp,lambda j:False),
        "hypothetical_regroup_methods_by_seed_corpus":simulate(by_cell,tapes,weights,cp)}
    assert policies["original_global_last_use"]["captures"]==len(weights)
    assert len({p["teacher_batch_visits"] for p in policies.values()})==1
    assert policies["original_stream_every_batch"]["exact_cache_hit_visits"]==0
    assert policies["original_global_last_use"]["captured_positions"]==sum(weights)
    result={"code":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"policies":policies,
            "all_keys_one_cpu_header_policy_excluded_from_payload":True,
            "max_single_atomic_checkpoint_replacement_scenario_bytes":2*cp,
            "retained_165_optimizer_checkpoints_plus_one_next_scenario_bytes":166*cp,
            "retained_165_optimizer_checkpoints_bytes":165*cp,
            "upstream_reference_single_checkpoint_bytes":cp,"upstream_journal_forecast_bytes":cost["forecast"]["illustrative_journal_bytes"],
            "preexisting_teacher_safetensors_bytes":548105171,"observed_free_bytes":shutil.disk_usage(a.out.parent).free,
            "full_window":512,"passed_schedule_digests":len(tapes),"jobs":len(jobs),"source_queue_sha256":digest((a.census_dir/"queue.json").read_bytes())}
    with a.out.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print("Verified all 165 job identities and all 15 window timelines",flush=True)


if __name__=="__main__":
    main()
