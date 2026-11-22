"""Source-style descriptive tables on a complete, explicitly named evaluation population."""
import argparse
import json
import math
from pathlib import Path
import statistics

from analysis import compare
from recipe import P

SOURCE = Path(__file__).with_name("source_tables.json")
COLUMNS = {"wikitext2":"WikiText-2","ptb":"Penn Treebank","imdb":"IMDB"}


def summarize(rows, teachers, population):
    if not population or not isinstance(population, str):
        raise ValueError("Provide the scored population label")
    contrasts=compare(rows)
    if len(teachers)!=3 or {r["corpus"] for r in teachers}!=set(COLUMNS):
        raise ValueError("Require the three common teacher endpoints")
    t_scores={}
    for r in teachers:
        matches=[x for x in rows if x["corpus"]==r["corpus"]]
        if any((x["owned_targets"],x["owned_key_sha256"])!=(r["owned_targets"],r["owned_key_sha256"])
               for x in matches) or not math.isfinite(r["nll_sum"]) or r["nll_sum"]<0:
            raise ValueError("Teacher and student target sets/likelihoods disagree")
        t_scores[r["corpus"]]=math.exp(r["nll_sum"]/r["owned_targets"])
    source=json.loads(SOURCE.read_bytes())["tables"]
    arm_lookup={"FT":"ft","KD":"kd","RKD":"rkd","QRKD-A":"angle","QRKD-D":"distance"}
    tables={}
    for version, edition in source.items():
        for table, source_rows in edition.items():
            suffix=("projected" if table=="T4" else "r1" if version=="S01" else "r2")
            desc={}
            for method in source_rows:
                arm={**arm_lookup,"QRKD":"full_"+suffix,"QRKD-Q":"q_"+suffix}.get(method)
                scores={}
                for corpus in COLUMNS:
                    if method=="Teacher":
                        ppls=[t_scores[corpus]]
                    else:
                        group={r["seed"]:r for r in rows if r["arm"]==arm and r["corpus"]==corpus}
                        ppls=[math.exp(group[s]["nll_sum"]/group[s]["owned_targets"]) for s in P["paired_seeds"]]
                    scores[corpus]={"per_seed_ppl":ppls,"mean_ppl":statistics.mean(ppls),
                                    "published_ppl":source_rows[method][COLUMNS[corpus]]}
                ratios=[scores[c]["mean_ppl"]/t_scores[c] for c in COLUMNS]
                desc[method]={"arm":arm or "public-teacher","corpora":scores,
                              "arithmetic_ppl":statistics.mean(s["mean_ppl"] for s in scores.values()),
                              "mean_relative_ppl":statistics.mean(ratios)}
            for method, info in desc.items():
                info["relative_gap"]=info["mean_relative_ppl"]-1
                info["relative_gain_from_ft"]=desc["FT"]["mean_relative_ppl"]-info["mean_relative_ppl"]
            tables[version+"/"+table]=desc
    return {"population":population,"tables":tables,"primary_contrasts":contrasts}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    a=json.loads(p.parse_args().panel.read_bytes())
    print(json.dumps(summarize(a["students"],a["teachers"],a["population"]),allow_nan=False,indent=2))
