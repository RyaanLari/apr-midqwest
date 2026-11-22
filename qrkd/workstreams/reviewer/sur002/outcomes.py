"""Recompute SUR-002 cohort endpoints, refresh histories and sample-matched setup costs."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean,stdev
import subprocess
import sys
from scipy.special import betainc

SEAL="29154ed332299a71ff5425d26b78bad05c2c7f12"
def git(p):return subprocess.check_output(["git","show",SEAL+":"+p])
def js(p):return json.loads(p.read_bytes())
def h(b):return sha256(b).hexdigest()
def crit(alpha):
    lo,hi=0.,20.
    for _ in range(64):
        x=(lo+hi)/2
        survival=.5*betainc(2.5,.5,5/(5+x*x))
        if survival>alpha:lo=x
        else:hi=x
    return (lo+hi)/2
def equivalence(dif,margin,alpha):
    width=crit(alpha)*stdev(dif)/math.sqrt(len(dif)); ctr=mean(dif)
    return {"differences":dif,"interval":[ctr-width,ctr+width],"strict_inside":abs(ctr)+width<margin-4e-15}
def audit(can,raw):
    cfg=json.loads(git("configs/experiments/sur002_t1.json"))
    co=json.loads(git("workstreams/tensor_networks/sur002/cohorts.json"))
    sealraw=git("workstreams/tensor_networks/sur002/training_seal.json");seal=json.loads(sealraw)
    assert not seal["heldback_quality_scored"] and len(seal["files"])==381
    for f,sha in seal["files"].items():assert h((raw/f).read_bytes())==sha
    quality=js(raw/"quality.json");assert quality["seal"]==h(sealraw)
    label=(can/"data/vision/MNIST/raw/train-labels-idx1-ubyte").read_bytes();assert h(label)=="65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5"
    gold=[label[8+i] for i in co["quality"]]
    old=js(can/"artifacts/train-001-t1-mnist-fixed/dataset.json")
    keep=[i for i,j in enumerate(co["quality"]) if j not in set(old["dev"]+old["train"])]
    assert len(co["quality"])==1536 and len(keep)==1531
    panel={}; score_rows=0
    for row in quality["rows"]:
        matches=[a==b for a,b in zip(row["predictions"],gold)]
        assert matches==row["correct_by_image"] and sum(matches)==row["correct"] and row["count"]==len(matches)==1536
        assert abs(row["accuracy"]-sum(matches)/1536)<1e-15 and abs(row["total_ce"]-math.fsum(row["ce_by_image"]))<1e-8
        score_rows+=len(matches)
        k=(row["condition"],row["seed"],row["arm"],row["view"])
        assert k not in panel
        panel[k]=[(sum(matches)/1536,mean(row["ce_by_image"])),(sum(matches[i] for i in keep)/1531,mean(row["ce_by_image"][i] for i in keep))]
    assert len(panel)==264
    def get(s):return set(co[s])
    assert get("train").isdisjoint(get("quality")|get("probes")) and get("probes").isdisjoint(get("quality"))
    steps=refresh=aux_refresh=0;cost=defaultdict(list);matches=defaultdict(list);checks={}; setups=js(raw/"setup.json")
    dx={}
    for cond,arms in cfg["arms"].items():
        view="clean" if cond=="native_clean" else "shifted"
        for seed in cfg["seeds"]:
            tape=js(raw/f"tape.{seed}.json")
            assert len(tape)==128 and all(set(t["ids"])<=get("train") and len(t["ids"])==16 and len(t["pairs"])==len({tuple(z) for z in t["pairs"]})==32 for t in tape)
            initial=None
            for arm in arms:
                r=js(raw/f"{cond}.{seed}.{arm}.json")
                ident=(r["init"],r["teacher"],r["tape"]);initial=initial or ident;assert initial==ident
                assert len(r["updates"])==128
                assert r["tape"]==h(json.dumps(tape,sort_keys=True,separators=(",",":")).encode())
                for i,u in enumerate(r["updates"],1):
                    assert u["step"]==i and bool(u["shift"])==(view=="shifted" and i>=65)
                    exp=.5*(u["ce"]+u["kd"])+(.4 if arm=="COS" else .025)*u["aux"]
                    assert abs(u["objective"]-exp)<2e-6
                steps+=128;charged=0.
                for v in r["refresh"]:
                    i=v["checkpoint"];win=tape[i-2:i]
                    assert v["source_steps"]==[i-1,i] and v["ids"]==win[0]["ids"][:8]+win[1]["ids"][:8]
                    assert v["shifted_views"]==[view=="shifted" and j>=65 for j in [i-1,i]]
                    assert all(v["ranks"][who]==sum(x>1.e-8 for x in vals) for who,vals in v["eigenvalues"].items())
                    assert v["oracle_gram_pair_values"]==2*16**2 and v["oracle_row_encodings"]==2*16 and bool(v["training_cost"])==(arm=="ONLINE16")
                    if arm=="ONLINE16":refresh+=1;charged+=v["wall"]
                    else:aux_refresh+=1
                assert [v["checkpoint"] for v in r["refresh"]]==([32,64,96] if arm in ["STRUCT","ONLINE16"] else [])
                cost[cond,arm].append(r["initialization_wall"]+sum(u["wall"] for u in r["updates"])+charged)
                if arm in ["NY16","ONLINE16"]:
                    for ix,vr in enumerate(["primary","source_sensitivity"]):
                        vals=panel[cond,seed,arm,view][ix];ref=panel[cond,seed,"STRUCT",view][ix]
                        for metric,y,z in zip(["accuracy","ce"],vals,ref):matches[cond,arm,vr,metric].append(y-z)
        best=min([a for a in ("STRUCT","DIRECT") if a in arms],key=lambda a:mean(cost[cond,a]))
        for arm in ("NY16","ONLINE16"):
            saved=mean(a-b for a,b in zip(cost[cond,best],cost[cond,arm]))
            overhead=setups["frontiers"]["NY16"]["cold_search_s"]+setups["map_load_wall"]["NY16"]+setups["bank_capture_wall"]
            checks[cond+"/"+arm]={"reference":best,"paired_mean_seconds_saved":saved,"positive_savings_seed_count":sum(a>b for a,b in zip(cost[cond,best],cost[cond,arm])),"cold_search_plus_bank":overhead,"break_even":math.ceil(overhead/saved) if saved>0 else None,"net_seconds_at_reuse":{str(n):n*saved-overhead for n in [1,10,100,1000]}}
    for k,values in matches.items():
        margin=.01 if k[-1]=="accuracy" else .03
        dx["/".join(k)]={title:equivalence(values,margin,a) for a,title in ((.05,"individual_tost"),(.05/6,"family_tost"))}
    assert steps==16896 and refresh==aux_refresh==54
    return {"seal":h(sealraw),"hashes_verified":len(seal["files"]),"independent_label_comparisons":score_rows,"training_updates":steps,"paid_refits":refresh,"separate_diagnostic_refits":aux_refresh,"cost":checks,"quality":dx,"total_live_cross_kernels_both_roles_per_ny16_fit":2*16*16*128,"total_online_refit_pair_queries_per_fit":512*3,"protected_rows":0}
if __name__=="__main__":print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
