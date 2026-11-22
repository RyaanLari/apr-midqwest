"""Merge fit-donor projections and preserve both document weights and target ownership."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

from inputs import NAMES, dump


def lines(p):
    with gzip.open(p,"rt",encoding="utf8") as f:
        return [json.loads(s) for s in f]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    import psutil
    psutil.Process().cpu_affinity([6])
    docs=lines(a.raw/"document-index.jsonl.gz")
    totals=json.loads((a.raw/"sources.json").read_bytes())["denominators"]
    result=[]
    for L in (32,64):
        spans=lines(a.raw/f"matches-{L}.jsonl.gz")
        for recipient in NAMES[1::2]:
            for donors in ("within_corpus","other_corpora","any_fit"):
                for p1_rec,p1_donor in ((False,False),(True,False),(True,True)):
                    eligible={n for n in NAMES[::2] if donors=="any_fit" or
                        (n.split(".")[0]==recipient.split(".")[0])==(donors=="within_corpus")}
                    for filtered in (False,True):
                        marked=defaultdict(set)
                        for row in spans:
                            occ=row["occ"]
                            groups={(docs[d]["lane"].split(".")[0],docs[d]["source_group"]) for d,_ in occ}
                            if filtered and (row["formatting"] or len(groups)>=10):
                                continue
                            if not any(docs[d]["lane"] in eligible and (not p1_donor or docs[d]["p1_physical"]) for d,_ in occ):
                                continue
                            for d,s in occ:
                                if docs[d]["lane"]==recipient and (not p1_rec or docs[d]["p1_physical"]):
                                    marked[d].add(s)
                        out={k:0 for k in ("unique_targets","physical_targets","unique_complete","physical_complete")}
                        for i,starts in marked.items():
                            # Independent explicit set of owned integer target indices.
                            indices={j for s in starts for j in range(s+1,s+L)}
                            assert all(0<j<docs[i]["length"] for j in indices)
                            for k,m in (("unique",1),("physical",docs[i]["p1_physical" if p1_rec else "physical"])):
                                out[k+"_targets"]+=m*len(indices)
                                out[k+"_complete"]+=m*len(starts)
                        den=totals[recipient]
                        result.append({"tokens":L,"recipient":recipient,"donors":donors,
                              "recipient_p1":p1_rec,"donor_p1":p1_donor,
                              "exclude_format_and_ten_group_recurrent":filtered,
                              "eligible_unique_targets":den["p1_unique" if p1_rec else "unique"]["targets"],
                              "eligible_physical_targets":den["p1_physical" if p1_rec else "physical"]["targets"],
                              "recipient_normalized_documents":len(marked),
                              "recipient_source_groups":len({docs[i]["source_group"] for i in marked}),**out})
    with a.output.open("w",encoding="utf8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(result)


if __name__=="__main__":
    main()
