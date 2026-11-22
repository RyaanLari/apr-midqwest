"""Cross-check independently computed effects against the separate on-host arithmetic."""
import argparse
import json
from pathlib import Path

from custody import blob,digest

def compare(independent,producer):
    measured=independent["measurement"]
    result={"compared_seed_level_contrasts":0,"compared_interval_fields":0,"maximum_absolute_difference":0.}
    def agree(a,b,k):
        delta=abs(a-b)
        if delta>3e-12:
            raise ValueError(f"Independent and onsite arithmetic differ for {k}: {a!r}/{b!r}")
        result["maximum_absolute_difference"]=max(result["maximum_absolute_difference"],delta)
    seed_rows={str(r["seed"]):r for r in producer["by_seed"]}
    assert list(measured["primary_per_seed"])==list(seed_rows)
    terms={"ce":"ce","t2kl":"temperature_squared_teacher_kl"}
    for seed,value in measured["primary_per_seed"].items():
        pr=seed_rows[seed]["R1_minus_KD"]
        agree(value,pr["late_minus_early"]["ce"],seed)
        result["compared_seed_level_contrasts"]+=1
        for window,terms2 in measured["per_seed_per_window"][seed].items():
            for t,col in terms.items():
                agree(terms2[t],pr["all" if window=="full" else window][col],seed+"/"+window+"/"+t)
                result["compared_seed_level_contrasts"]+=1
    for window,m in [(w,measured["per_window"][w]) for w in measured["per_window"]]+[("late_minus_early",{"ce":{"paired":measured["primary_late_minus_early_paired_ce"]}})]:
        pr=producer["seed_paired_descriptive_pointwise_intervals"]["all" if window=="full" else window]
        for t in terms.keys() & m.keys():
            a=m[t]["paired"]; b=pr[terms[t]]
            keys=[(a["mean"],b["mean"]),(a["sd"],b["sd"]),(a["descriptive_paired_t95"][0],b["pointwise_95_interval"][0]),(a["descriptive_paired_t95"][1],b["pointwise_95_interval"][1])]
            for x,y in keys: agree(x,y,window+"/"+t)
            assert a["lower"]==b["negative"] and a["higher"]==b["positive"] and a["ties"]==b["exact_zero"]
            result["compared_interval_fields"]+=len(keys)
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("commit");ap.add_argument("path");ap.add_argument("sha256")
    a=ap.parse_args()
    raw=blob(a.commit,a.path)
    assert digest(raw)==a.sha256
    out=compare(json.loads(Path(__file__).with_name("MEASUREMENTS.json").read_bytes()),json.loads(raw))
    print(json.dumps(out,indent=2))
