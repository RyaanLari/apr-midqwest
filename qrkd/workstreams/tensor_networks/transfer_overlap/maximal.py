"""Coalesce overlapping k-grams into maximal aligned source passages, without source text."""
import argparse
import collections
import itertools
import json
from pathlib import Path

import psutil
from inputs import NAMES, digest, dump
from target_union import lines


def main():
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    psutil.Process().cpu_affinity([6])
    docs=lines(a.raw/"document-index.jsonl.gz")
    result={}
    for size in (32,64):
        profiles={}
        rows=lines(a.raw/f"matches-{size}.jsonl.gz")
        for i,j in itertools.combinations(range(6),2):
            for scope in ("full","both_p1"):
                by_diagonal=collections.defaultdict(dict)
                for row in rows:
                    t=row["token_sha256"]
                    aa=[(d,s) for d,s in row["occ"] if docs[d]["lane"]==NAMES[i] and (scope=="full" or docs[d]["p1_physical"])]
                    bb=[(d,s) for d,s in row["occ"] if docs[d]["lane"]==NAMES[j] and (scope=="full" or docs[d]["p1_physical"])]
                    for x,l in aa:
                        for y,r in bb:
                            by_diagonal[x,y,r-l][l]=t
                runs=[]
                distinct=set()
                for (x,y,offset),matched in sorted(by_diagonal.items()):
                    ordered=sorted(matched)
                    for _,g in itertools.groupby(enumerate(ordered),lambda v:v[1]-v[0]):
                        starts=[s for _,s in g]
                        # Ordered sequence of exact k-gram digests identifies the longer text.
                        signature=digest(b"".join(bytes.fromhex(matched[s]) for s in starts))
                        n=size+len(starts)-1
                        runs.append({"left_doc":x,"left_start":starts[0],"right_doc":y,
                                     "right_start":starts[0]+offset,"tokens":n,"signature":signature})
                        distinct.add(signature)
                pairs={(docs[row["left_doc"]]["source_group"],docs[row["right_doc"]]["source_group"]) for row in runs}
                profiles[NAMES[i]+"/"+NAMES[j]+"/"+scope]={"maximal_aligned_occurrence_pairs":len(runs),
                    "distinct_maximal_sequences":len(distinct),"source_group_pairs":len(pairs),
                    "longest_tokens":max((v["tokens"] for v in runs),default=0),"rows":runs}
        result[str(size)]=profiles
    dump(a.output,result)


if __name__=="__main__":
    main()
