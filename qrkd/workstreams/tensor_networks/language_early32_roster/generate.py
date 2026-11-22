"""Prospective score-free EARLY32 enrollment. Native seed_for uses unsigned 64-bit stream seeds."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PRE=HERE.parent/"language_small_effect_roster"
sys.path.insert(0,str(PRE))
import roster as prior

STUDY="W2-EARLY32-v1"
STAGE="exploratory"
NEW_METADATA="80889b66b802f2695c8058f4bc2c74a6925cb165"
FULL_TAPE_FILE="c3050b6a7bcb9aef5387f56fedc25e0561d389dd810d3af120955e19d2751e84"
FULL_ROSTER_FILE="a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0"
DECIMAL=re.compile(r"(?<![\w.\-])\d{1,20}(?![\w.])")
LOW32=2**32-1
def digest(value):return sha256(prior.compact(value)).hexdigest()
def git(*args):return subprocess.check_output(["git",*args],cwd=ROOT)
def exact_file(name,expected):
    b=(PRE/name).read_bytes()
    if sha256(b).hexdigest()!=expected:raise ValueError("Wrong original file "+name)
    return json.loads(b)


def newer_seeds():
    names=git("diff","--name-only","--diff-filter=ACMR",prior.REGISTRY,NEW_METADATA,"--","configs","research/protocols").decode().splitlines()
    found={}
    def extract(v):
        if type(v) is int:return {v} if 0<v<=2**64-1 else set()
        if isinstance(v,list):return {n for item in v for n in extract(item)}
        if isinstance(v,dict):return {n for item in v.values() for n in extract(item)}
        if isinstance(v,str):return {int(s) for s in DECIMAL.findall(v) if 0<int(s)<=2**64-1}
        return set()
    def walk(v):
        result=set()
        if isinstance(v,dict):
            for key,member in v.items():
                if "seed" in key.lower() and not any(x in key.lower() for x in ("digest","sha","hash")):
                    result.update(extract(member))
                else:result.update(walk(member))
        elif isinstance(v,list):
            for member in v:result.update(walk(member))
        return result
    for name in names:
        b=git("show",NEW_METADATA+":"+name)
        if name.endswith(".json"):numbers=walk(json.loads(b))
        else:numbers={int(s) for l in b.decode().splitlines() if "seed" in l.lower() and len(l)<=800 for s in DECIMAL.findall(l) if 0<int(s)<=2**64-1}
        found[name]=sorted(numbers)
    return found


def make_tape():
    original=exact_file("tape.json",FULL_TAPE_FILE)
    full=original["rows"]; rows=full[:32]
    if digest([row["windows"] for row in full])!=prior.TAPE:raise ValueError("Wrong 127-step donor")
    historical=git("show",prior.REGISTRY+":workstreams/experiments/language_utility/analysis/training-witness.json")
    if sha256(historical).hexdigest()!=original["old_training_witness_sha256"]:raise ValueError("Historical source mismatch")
    expected=json.loads(historical)["steps"][:32]
    owner_keys=[];edge_keys=[]; counts=Counter()
    for i,(row,check) in enumerate(zip(rows,expected,strict=True),1):
        assert all(row[k]==v for k,v in check.items()) and row["step"]==i
        assert len(row["windows"])==4 and digest(row["windows"])==row["batch_sha256"]
        batch=[]
        for w in row["windows"]:
            assert w["start"]<w["first_owned"]<=w["end"] and w["document_id"].startswith("wikitext2:train:")
            batch.extend((w["epoch"],w["document_id"],n) for n in range(w["first_owned"],w["end"]))
        assert len(batch)==row["owned_targets"]
        owner_keys.extend(batch)
        w=row["windows"][0]; pos=row["predictor_local_offsets"]
        assert all(w["first_owned"]<=1+w["start"]+i<w["end"] for i in pos)
        edges=[list(edge) for edge in ((0,1),(1,2),(0,1),(2,3)) if edge[1]<len(pos)]
        assert edges==row["ordered_local_pairs"] and len(edges)==row["pair_occurrences"]
        for a,b in edges:
            edge_keys.append([i,w["epoch"],w["document_id"],w["start"]+pos[a],w["start"]+pos[b]])
        counts[len(edges)]+=1
    assert len(owner_keys)==len(set(owner_keys))==8365 and len(edge_keys)==128
    return {"study_id":STUDY,"native_source":original["native_source"],"data_seed_only":209837,"logical_B4":32,
            "physical_B1":128,"owned":len(owner_keys),"pair_occurrences":len(edge_keys),"ordered_occurrence_histogram":dict(counts),
            "ordered_fit_owner_keys_sha256":digest(owner_keys),"ordered_absolute_predictor_pairs_sha256":digest(edge_keys),
            "fixed_tape_sha256":prior.TAPE,"prefix_tape_sha256":digest([r["windows"] for r in rows]),
            "ordered_batch_digests_sha256":digest([r["batch_sha256"] for r in rows]),
            "ordered_relation_digests_sha256":digest([r["relation_sha256"] for r in rows]),
            "historical_127_tape_file_sha256":FULL_TAPE_FILE,"historical_step_witness_sha256":original["old_training_witness_sha256"],
            "public_fit_sha256":original["public_fit_sha256"],"tokenizer_sha256":original["tokenizer_sha256"],
            "development_owners_sha256":prior.OWNERS,"rows":rows}


def make_roster(tape):
    old=exact_file("roster.json",FULL_ROSTER_FILE)
    old_ids=old["pilot"]+old["confirmation"]
    assert len(old_ids)==80
    old_meta=json.loads((PRE/"prior_seeds.json").read_bytes())
    assert digest(old_meta["positive_31bit_denylist"])==old["denylist_sha256"]
    updates=newer_seeds()
    old_masters=set(old_meta["positive_31bit_denylist"])|{r["master_seed"] for r in old_ids}
    new_known={n for val in updates.values() for n in val}
    old_masters|={n for n in new_known if n<=prior.CAP}
    native_streams={prior.stream(k,kind) for k in old_masters for kind in ("initialization","dropout")}
    for a in old_ids:
        assert a["initialization_seed"]==prior.stream(a["master_seed"],"initialization")
        assert a["dropout_seed"]==prior.stream(a["master_seed"],"dropout")
    denied=old_masters|native_streams|new_known
    lowered={n&LOW32 for n in denied}
    inventory={"historical_enrollment_sha256":old["denylist_sha256"],"new_source":NEW_METADATA,
               "additional_seed_metadata":updates,"prior_80_master_sha256":digest([r["master_seed"] for r in old_ids]),
               "prior_160_streams_sha256":digest([[r["initialization_seed"],r["dropout_seed"]] for r in old_ids]),
               "denied_full_integer_count":len(denied),"denied_full_sha256":digest(sorted(denied)),
               "denied_low32_count":len(lowered),"denied_low32_sha256":digest(sorted(lowered))}
    prior.STUDY=STUDY
    rows=[];used=set(lowered)
    for index in range(1,7):
        retry=0
        while True:
            master=int.from_bytes(prior.hashed("master",STAGE,index,retry)[:4],"big")&prior.CAP
            stream_ids=[prior.stream(master,kind) for kind in ("initialization","dropout")]
            low={n&LOW32 for n in [master,*stream_ids]}
            if master and len(low)==3 and not (low&used):break
            retry+=1
        used.update(low)
        rows.append({"stage":STAGE,"index":index,"master_seed":master,"retry":retry,
                     "initialization_seed":stream_ids[0],"dropout_seed":stream_ids[1],
                     "arm_order":list(prior.ARMS if index%2 else reversed(prior.ARMS))})
    r={"study_id":STUDY,"native_study_id":prior.NATIVE_STUDY,"fixed_data_seed":209837,"stage":STAGE,
       "fixed_tape_sha256":prior.TAPE,"prefix_tape_sha256":tape["prefix_tape_sha256"],
       "development_owners_sha256":prior.OWNERS,"prior_roster_file_sha256":FULL_ROSTER_FILE,
       "denied_full_sha256":inventory["denied_full_sha256"],"arm_names":list(prior.ARMS),"rows":rows}
    r["roster_sha256"]=digest(r)
    return inventory,r


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--write",action="store_true");args=parser.parse_args()
    tape=make_tape();inv,roster=make_roster(tape)
    for name,value in (("inventory.json",inv),("roster.json",roster),("tape.json",tape)):
        data=(json.dumps(value,indent=2,ensure_ascii=False)+"\n").encode()
        if args.write:prior.dump_new(HERE/name,value)
        elif (HERE/name).read_bytes()!=data:raise ValueError("Changed frozen evidence: "+name)
        print(name,sha256(data).hexdigest())
    print("masters", [r["master_seed"] for r in roster["rows"]])
