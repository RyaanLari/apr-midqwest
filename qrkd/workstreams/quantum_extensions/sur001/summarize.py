"""Create compact derived, reproducible tables for the frozen SUR-001 packet."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def rows(out):
    for phase in ("fit","validation","late"):
        for path in sorted((out/phase).glob("*.json")):
            c=json.loads(path.read_text())
            for uid,r in c["records"].items():
                row=dict(bank=c["bank"],target=c["target"],phase=phase,step=c["step"],method=uid)
                for role in ("teacher","student"):
                    e=r[role]
                    row.update({role+"_rmse":e["value_rmse"],role+"_gradient_relative":e["raw_gradient"]["relative"],
                                role+"_gradient_cosine":e["raw_gradient"]["cosine"],role+"_value_p95":e["value_p95"],
                                role+"_pair_gradient_relative_p95":e["pair_relative_p95"],role+"_stationary":e["stationary_candidate"]})
                for key,v in r["update"].items():
                    row[key+"_relative"]=v["relative"]
                    row[key+"_cosine"]=v["cosine"]
                row["qualified_snapshot"]=all(row[u+"_rmse"]<=.02 and row[u+"_gradient_relative"]<=.1 and row[u+"_gradient_cosine"]>=.95
                                              for u in ("teacher","student")) and row["both_relative"]<=.1 and row["both_cosine"]>=.95
                yield row


def write(data,path):
    data=list(data)
    with path.open("x",encoding="utf-8",newline="") as f:
        table=csv.DictWriter(f,fieldnames=list(data[0]))
        table.writeheader()
        table.writerows(data)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    args=p.parse_args()
    write(rows(args.raw),args.raw/"atlas.csv")
    price=json.loads((args.raw/"frontier.json").read_text())
    result=[]
    for cell,methods in price.items():
        for uid,r in methods.items():
            row=dict(cell=cell,route=uid,fit_seconds=r["cold_candidate_fit_s"],search_seconds=r["cold_search_s"],
                     exact_marginal_ms=1e3*r["marginal_exact_s"],candidate_marginal_ms=1e3*r["marginal_candidate_s"],
                     breakeven_fit=r["break_even_fit_uses"],breakeven_search=r["break_even_full_search_uses"])
            for n,times in r["costs"].items():
                for key,v in times.items():
                    row[n+"_"+key]=v
            result.append(row)
    write(result,args.raw/"costs.csv")
