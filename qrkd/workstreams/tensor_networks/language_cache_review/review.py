"""Independent M1 cache ledger. Reads released train tokens, tapes, clocks and a historical CPU receipt."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
import unicodedata

os.environ["TOKENIZERS_PARALLELISM"]="false"
os.environ["RAYON_NUM_THREADS"]="1"
import psutil
from tokenizers import Tokenizer

CANDIDATE="ac10f9a6a5d264c0f7452f928d3fca96cc57ac54"
SOURCE="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
CPU="d03b53f41e379ddaba4e7d7b8bf7d918f198edbe"
M1_REVIEW="3719c1d61fd13009a53454e98c65ee8caaffc2b8"
HERE=Path(__file__).resolve().parent
def encoded(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
sha=lambda b:hashlib.sha256(b).hexdigest()
def dump(p,x):
    p.write_bytes((json.dumps(x,indent=2)+"\n").encode())


def check_equal(lhs,rhs,label):
    if isinstance(lhs,float):
        assert math.isclose(lhs,rhs,abs_tol=1e-8,rel_tol=1e-12),label
    else:
        assert lhs==rhs,label


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("canonical",type=Path)
    parser.add_argument("output",type=Path)
    opt=parser.parse_args()
    start=time.perf_counter()
    process=psutil.Process();process.cpu_affinity([6])
    dt=datetime.now(timezone.utc).isoformat()
    pins={}
    def gitread(rev,name):
        f=subprocess.check_output(["git","show",rev+":"+name],cwd=HERE)
        pins[rev+":"+name]=sha(f)
        return json.loads(f)
    a=opt.canonical/"artifacts"
    run=a/"wikitext2-4080-four-v1-gtx1650-fallback-r1"
    def local(p):
        b=p.read_bytes()
        pins[p.relative_to(a).as_posix()]=sha(b)
        return b
    queue=json.loads(local(run/"registered-queue.json"))
    manifest=json.loads(local(run/"retained-provenance/frozen-inputs.json"))
    ident=json.loads(local(run/"study-identity.json"))
    index=json.loads(local(run/"artifact-file-index.json"))["files"]
    assert queue["base_source_commit"]==manifest["source_commit"]==SOURCE
    assert [r["family"] for r in queue["rows"]]==["ordinary_kd","trig_r1"]*2
    assert [r["seed"] for r in queue["rows"]]==[104729,104729,104759,104759]
    assert ident["source"]["teacher_dtype"]=="torch.float16" and ident["gpu"]==manifest["gpu"]
    native=gitread(SOURCE,"configs/experiments/base002_registration.json")["native_training"]["language"]
    assert native["train_context"]==128 and native["logical_rows"]==4 and native["microbatch_rows"]==1
    assert all(r["beta"]==.5 and r["temperature"]==2 for r in queue["rows"])
    physical=a/"proto001-wikitext-articles-v2/wikitext2.train.jsonl"
    source=local(physical)
    assert sha(source)==manifest["train"]["payload_sha256"]==ident["fit_payload_sha256"]
    tokpath=a/"spec002-language-sources-20261122T045645Z/prepared/gpt2-tokenizer/tokenizer.json"
    assert sha(local(tokpath))==manifest["source"]["tokenizer_sha256"]
    tokenizer=Tokenizer.from_file(str(tokpath))
    tapes=manifest["paired_schedules"]
    enrolled={v["document_id"] for seed in tapes.values() for step in seed["scheduled_windows"] for v in step}
    tokens={}
    for row in map(json.loads,source.splitlines()):
        name=row["document_id"]
        if name in enrolled:
            assert name not in tokens and row["split"]=="train"
            text=unicodedata.normalize("NFC",row["text"].replace("\r\n","\n").replace("\r","\n"))
            tokens[name]=tokenizer.encode(text,add_special_tokens=False).ids
    assert set(tokens)==enrolled
    input_reference=gitread(M1_REVIEW,"workstreams/reviewer/milestone1/input_reference.json")["schedules"]
    clock_reference=gitread(M1_REVIEW,"workstreams/reviewer/milestone1/gtx_final_inspector.json")["time"]
    namespace={"teacher_tensor":ident["teacher_tensor_sha256"],"release":manifest["train"]["release_sha256"],
        "teacher_dtype":ident["source"]["teacher_dtype"],"checkpoint_revision":ident["source"]["revision"],
        "tokenizer":ident["source"]["tokenizer_sha256"],"device":ident["gpu"],"torch":ident["torch"],"attention":ident["source"]["attention"],
        "training_payload":ident["fit_payload_sha256"],"mode":"frozen_eval","microbatch":1}
    visits=defaultdict(list)
    keys_by_seed=defaultdict(set)
    numeric=set()
    tokens_per={}
    details={}
    clocks=[]
    seed_stats={}
    for job in queue["rows"]:
        seed=str(job["seed"])
        schedule=tapes[seed]["scheduled_windows"]
        assert sha(encoded(schedule))==job["schedule_sha256"]==input_reference[seed]["tape_sha256"]
        logfile=run/"trial"/job["job_id"]/"progress.jsonl"
        progress=list(map(json.loads,local(logfile).splitlines()))
        assert sha(logfile.read_bytes())==index[logfile.relative_to(run).as_posix()]["sha256"]
        assert len(progress)==len(schedule)==127
        previous=0;anchors=pairs=0
        for i,(step,record) in enumerate(zip(schedule,progress)):
            assert len(step)==4 and record["step"]==i+1 and record["applied_updates"]==i+1
            expected_owned=0
            for b,w in enumerate(step):
                doc=w["document_id"];start_at=w["start"];end=w["end"];owned=w["first_owned"]
                seq=tokens[doc][start_at:end]
                n=len(seq)
                assert n==end-start_at==128 and sha(encoded(seq))==w["input_token_ids_sha256"]
                predictor=tuple(range(owned-start_at-1,n-1))
                assert predictor and predictor[0]>=0 and predictor[-1]<n-1
                positions=tuple(range(n))
                attention=(1,)*n
                physical_key=sha(encoded([namespace,doc,start_at,end,seq,positions,attention,predictor]))
                numeric.add((tuple(seq),positions,attention))
                seq_no=i*4+b+(len(clocks)*508)
                visits[physical_key].append(seq_no)
                keys_by_seed[seed].add(physical_key)
                tokens_per[physical_key]=(n,len(predictor))
                details[physical_key]=(doc,start_at,end,owned,sha(encoded(seq)))
                expected_owned+=len(predictor)
                if b==0 and job["family"]=="trig_r1":
                    relation=record["result"]["relation"]
                    key_fields=relation["keys"]
                    rel_pos=[k["offset"]-start_at for k in key_fields]
                    assert len(set(rel_pos))==len(rel_pos) and set(rel_pos)<=set(predictor)
                    assert all(k["document_id"]==doc and k["token_id"]==seq[j] for j,k in zip(rel_pos,key_fields))
                    target_pairs=[(x,y) for x,y in ((0,1),(1,2),(0,1),(2,3)) if y<len(rel_pos)]
                    assert [tuple(e) for e in relation["pairs"]]==target_pairs
                    anchors+=len(rel_pos);pairs+=len(target_pairs)
            assert expected_owned==record["result"]["valid_targets"]==record["owned_tokens_so_far"]-previous==input_reference[seed]["per_update_targets"][i]
            previous=record["owned_tokens_so_far"]
        if job["family"]=="trig_r1":
            seed_stats[seed]={"anchors":anchors,"pairs":pairs,"owned":previous,"source_schedule_sha256":job["schedule_sha256"]}
        clocks.append({"seed":int(seed),"arm":job["family"],"steps":len(progress),"writer_checkpoint_events":sum(bool(z["checkpoint_written"]) for z in progress),
                       "owned":previous,"active_fit_s":progress[-1]["active_wall_s"]})
    all_rows=sum(map(len,visits.values()))
    hist=Counter(map(len,visits.values()))
    unique_pos,unique_owned=(sum(v[j] for v in tokens_per.values()) for j in (0,1))
    occurrence_pos,occurrence_owned=(sum(tokens_per[k][j]*len(x) for k,x in visits.items()) for j in (0,1))
    # First and last events define each resident interval; weight and sum their difference array.
    payload={}
    for label,position,dimensions in (("full_hidden",0,768),("owned_hidden",1,768),("owned_logits",1,50257)):
        delta=[0]*(all_rows+1)
        writes=hits=0
        for k,occ in visits.items():
            sz=2*dimensions*tokens_per[k][position]
            writes+=sz
            hits+=(len(occ)-1)*sz
            delta[occ[0]]+=sz
            delta[occ[-1]]-=sz
        peak=resident=0
        for change in delta:
            resident+=change;peak=max(peak,resident)
        assert resident==0
        payload[label]={"first_write_bytes":writes,"later_hit_read_bytes":hits,"peak_resident_bytes":peak,
                        "build_ahead_read_bytes":writes+hits,"minimum_write_through_io_s_at_500MBps":(writes+hits)/500e6}
    cpu=gitread(CPU,"workstreams/quantum_extensions/language_teacher_cache/run-01/result.json")
    cold=cpu["binding_s"]+sum(x["request_s"]+x["teacher_forward_s"]+x["put_fsync_s"] for x in cpu["captures"])
    old={"cold_s":cold,"serialized_bytes":sum(x["bytes"] for x in cpu["captures"]),
         "median_read_s":statistics.median(x["file_read_s"] for x in cpu["reader_samples"]),
         "median_service_s":statistics.median(x["whole_service_s"] for x in cpu["reader_samples"]),"passes":{}}
    for name,tr in cpu["trajectories"].items():
        passes={}
        for mode,entries in tr.items():
            assert [e["batch"] for e in entries]==[0,1,0,1]
            passes[mode]=[sum(e["full_update_s"] for e in entries[i:i+2]) for i in (0,2)]
        gaps=[x-y for x,y in zip(passes["online"],passes["cached"])]
        pay=lambda g:None if g<=0 else math.ceil(cold/g)
        old["passes"][name]={"times":passes,"averaged_break_even":pay(statistics.mean(gaps)),"break_even_by_pass":list(map(pay,gaps))}
    fit_s=math.fsum(z["active_fit_s"] for z in clocks)
    # Compare against the sealed candidate only after reconstruction of every listed result.
    candidate=gitread(CANDIDATE,"workstreams/quantum_extensions/language_efficiency_cost/result.json")
    for x,y,name in [(all_rows,candidate["forward_visits"],"forward visits"),(len(visits),candidate["unique_physical_keys"],"keys"),
        (unique_pos,candidate["unique_full_positions"],"unique pos"),(unique_owned,candidate["unique_owned_positions"],"unique owned"),
        (occurrence_pos,candidate["full_position_visits"],"all positions"),(occurrence_owned,candidate["total_owned_occurrences"],"all owned"),
        (dict(hist),{int(k):v for k,v in candidate["key_visit_histogram"].items()},"histogram"),
        (len(set.intersection(*keys_by_seed.values())),candidate["physical_keys_shared_across_seeds"],"shared"),
        (fit_s,candidate["fit_clock_total_s"],"training clock"),(occurrence_owned/fit_s,candidate["fit_throughput_owned_per_s"],"rate"),
        (sum(x["pairs"] for x in seed_stats.values())*4,candidate["relation_sidecar_bytes_fp32"],"pair sidecar")]:
        check_equal(x,y,name)
    for name,row in payload.items():
        for bit,mult in (("16",1),("32",2)):
            theirs=candidate["projected_payload"][name][bit]
            for k1,k2 in (("peak_resident_bytes","first_to_last_peak_bytes"),("later_hit_read_bytes","hit_reads_bytes"),
                         ("first_write_bytes","writes_bytes"),("build_ahead_read_bytes","offline_reads_bytes"),
                         ("minimum_write_through_io_s_at_500MBps","min_total_disk_s_at_500_MBps_write_through")):
                check_equal(row[k1]*mult,theirs[k2],name+"/"+bit+"/"+k1)
    for a,b in zip(clocks,candidate["timing"]):
        for ka,kb in (("seed","seed"),("arm","arm"),("active_fit_s","fit_to_last_checkpoint_s"),("steps","applied_updates"),
                      ("writer_checkpoint_events","checkpoint_writes"),("owned","train_targets")):
            check_equal(a[ka],b[kb],ka)
    for tag,v in old["passes"].items():
        cc=candidate["cpu_review"][tag]
        for mode,arr in v["times"].items():
            assert all(math.isclose(l,r,abs_tol=1e-8) for l,r in zip(arr,cc["observed_pass_times"][mode]))
        assert v["averaged_break_even"]==cc["break_even_from_mean"] and v["break_even_by_pass"]==cc["break_even_by_single_pass"]
    for k1,k2 in (("cold_s","cold_cache_exclusive_s"),("serialized_bytes","actual_serialized_bytes"),("median_read_s","actual_median_file_read_s"),("median_service_s","actual_median_verified_service_s")):
        check_equal(old[k1],candidate["cpu_measured"][k2],k1)
    out=opt.output
    out.mkdir(exist_ok=True,parents=True)
    archive=out/"window-keys.jsonl.gz"
    with gzip.GzipFile(filename=str(archive),mode="wb",mtime=0) as f:
        for k,occ in sorted(visits.items()):
            doc,start_at,end,owned,content=details[k]
            f.write(encoded(dict(source=doc,start=start_at,end=end,first_target=owned,content_sha256=content,physical_sha256=k,visits_zero_based=occ)) + b"\n")
    data={"phase":"independent read-only train-tape reconstruction and cross-check","candidate":CANDIDATE,
          "execution_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip(),"timestamp_utc":dt,
          "accessed_training_documents":len(tokens),"namespace":namespace,"source_sha256":pins,"visits":all_rows,"unique_keys":len(visits),
          "distinct_actual_token_and_position_inputs":len(numeric),"histogram":hist,"cross_seed_shared":len(set.intersection(*keys_by_seed.values())),
          "all_transformer_positions":occurrence_pos,"all_owned_predictors":occurrence_owned,"unique_transformer_positions":unique_pos,"unique_owned_predictors":unique_owned,
          "key_ledger_sha256":sha(archive.read_bytes()),"seed_tapes":seed_stats,"physical_calls_avoidable_max":all_rows-len(visits),
          "fp16_bytes":payload,"clocks":clocks,"fit_seconds":fit_s,"fit_owned_per_second":occurrence_owned/fit_s,
          "actual_invocation_s_previously_reviewed":clock_reference["all_invocation_wall_s"],
          "other_time_s":clock_reference["all_invocation_wall_s"]-fit_s,"prior_cpu":old,
          "conditional_extra_127_steps_minutes":fit_s/60,"conditional_new_254_steps_minutes":2*fit_s/60,
          "wall_seconds":time.perf_counter()-start,"cpu_seconds":sum(process.cpu_times()[:2]),"affinity":process.cpu_affinity(),"differences":[]}
    dump(out/"observed.json",data)
    print("independent checks passed",all_rows,len(visits),hist,fit_s,flush=True)


if __name__=="__main__":
    main()
