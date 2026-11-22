"""Check comparative MLP utility, costs and final gradient tolerances directly from raw rows."""
from collections import defaultdict
from pathlib import Path
import json,math,statistics,sys
from outcomes import crit, equivalence, js
def study(raw):
    q={(r["condition"],r["seed"],r["arm"],r["view"]):r for r in js(raw/"quality.json")["rows"]}
    diag=js(raw/"terminal_diagnostics.json")["measurements"]
    passes=defaultdict(lambda:[0,0]);crits=defaultdict(list)
    for r in diag:
        c,a,view=r["condition"],r["arm"],r["view"]
        d=r["diagnostic"];valid=lambda x:x["relative"] is not None and x["relative"]<=.1 and x["cosine"] is not None and x["cosine"]>=.95
        summed=valid(d["shared_row_huber_gradient"])
        ok=all(d[k]["value_rmse"]<=.02 and valid(d[k]["gradient"]) for k in ("teacher","student"))
        assert ok==d["pass_value_and_raw_gradients"]
        if view==("clean" if c=="native_clean" else "shifted"):
            passes[a][1]+=1;passes[a][0]+=int(ok and summed);crits[c,a].append(d["student"]["gradient"]["relative"])
    seeds=sorted({k[1] for k in q});rows={}; prior=js(raw/"setup.json")
    for cond in ["native_clean","native_switch","wide_switch"]:
        view="clean" if cond=="native_clean" else "shifted"
        arms=sorted({k[2] for k in q if k[0]==cond})
        cost={}
        for a in arms:
            values=[]
            for seed in seeds:
                r=js(raw/f"{cond}.{seed}.{a}.json")
                values.append(r["initialization_wall"]+sum(x["wall"] for x in r["updates"])+sum(x["wall"] for x in r["refresh"] if x["training_cost"]))
            cost[a]=values
        exact=min((a for a in ("STRUCT","DIRECT") if a in arms),key=lambda k:statistics.mean(cost[k]))
        for a in [x for x in ["NY16","ONLINE16","MLPVG","TRIG","COS","KD"] if x in arms]:
            save=[x-y for x,y in zip(cost[exact],cost[a])]
            m=statistics.mean(save);hw=crit(.025)*statistics.stdev(save)/math.sqrt(6)
            src=prior["frontiers"]["NY16" if a=="ONLINE16" else a] if a in ["NY16","ONLINE16","MLPVG"] else None
            cold=(src["cold_search_s"]+prior["map_load_wall"]["NY16" if a=="ONLINE16" else a]+prior["bank_capture_wall"]) if src else 0
            dif=[(q[cond,i,a,view]["correct"]-q[cond,i,"STRUCT",view]["correct"])/1536 for i in seeds]
            mse=[q[cond,i,a,view]["mean_ce"]-q[cond,i,"STRUCT",view]["mean_ce"] for i in seeds]
            rows[cond+"/"+a]={"mean_seconds_saved":m,"paired_savings_ci95":[m-hw,m+hw],"faster_exact_route":exact,"setup_search_bank_s":cold,"reuse_break_even":max(1,math.ceil(cold/m)) if m>0 else None,"accuracy_individual":equivalence(dif,.01,.05),"ce_individual":equivalence(mse,.03,.05),"mean_student_relative_vjp":statistics.mean(crits[cond,a]) if crits[cond,a] else None}
    return {"per_condition_arm":rows,"terminal_gates_pass_total":dict(passes)}
if __name__=="__main__":print(json.dumps(study(Path(sys.argv[1])),indent=2))
