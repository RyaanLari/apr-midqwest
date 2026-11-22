"""Verify identities from the compact ledger, then examine within-article ordinal phase."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
counts = json.loads((path/"counts.json").read_bytes())
ledger = (path/"windows.jsonl").read_bytes()
assert hashlib.sha256(ledger).hexdigest() == counts["window_ledger_sha256"]
steps, ordinals, hist = defaultdict(list), Counter(), Counter()
all_joint, native_joint, all_rows, native_rows = Counter(), Counter(), set(), set()
terms = ((0,1),(1,2),(0,1),(2,3))
for n,line in enumerate(ledger.splitlines()):
    row = json.loads(line)
    step, slot = divmod(n, 4)
    assert row["step"] == step+1 and row["slot"] == slot
    doc, length, start, first, end = [row[k] for k in ("article","article_token_length","start","first_target","end")]
    ordinal = ordinals[doc]
    assert first == (1 if ordinal==0 else 128 + (ordinal-1)*64)
    assert end == min(length,128+64*ordinal) and start==end-128
    ordinals[doc]+=1
    for i,j in terms:
        if j >= len(row["anchors"]):
            continue
        a,b=[row["anchors"][k] for k in (i,j)]
        assert first-1<=a<b<=end-2
        key=(doc,ordinal%4)
        all_joint[key]+=1
        all_rows.update(((doc,a),(doc,b)))
        if slot==0:
            native_joint[key]+=1
            native_rows.update(((doc,a),(doc,b)))
    steps[step+1].append(row)
    hist[slot]+=row["pairs"]
assert len(all_rows)==counts["all_rows"]["unique_predictor_rows"] and len(native_rows)==counts["native"]["unique_predictor_rows"]
assert sum(all_joint.values())==counts["all_rows"]["pair_occurrences"]
assert sum(native_joint.values())==counts["native"]["pair_occurrences"]
assert all(sum((d,k) in native_joint for k in range(4))==1 for d in ordinals)
assert all(sum((d,k) in all_joint for k in range(4))==4 for d in ordinals)
tv=.5*sum(abs(native_joint[k]/native_joint.total()-all_joint[k]/all_joint.total()) for k in all_joint)
out={"article_phase":"zero-based ordinal within article modulo 4, weighted by native-graph pair occurrence",
     "native_occupied_article_phase_cells":len(native_joint),"all_occupied_article_phase_cells":len(all_joint),
     "article_phase_cells":len(ordinals)*4,"total_variation_distributions":tv,
     "article_phase_counts":{d:{"native":[native_joint[d,i] for i in range(4)],"all":[all_joint[d,i] for i in range(4)]}
                             for d in sorted(ordinals)},
     "single_article_B4":sum(len({r["article"] for r in step})==1 for step in steps.values()),
     "short_B4s":{str(k):[r["pairs"] for r in v] for k,v in steps.items() if sum(r["pairs"] for r in v)<16}}
print(json.dumps(out,indent=2,sort_keys=True))
