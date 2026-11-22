"""Rebuild EARLY32 master and stream identities and test old/new and low32 collisions."""
from hashlib import sha256
import json
import re
import subprocess

from analysis import canonical, checked, reference

ROLE="3ee0cf04061b190ea0ac3c3866900f899a62944b:workstreams/tensor_networks/"
NEW=ROLE+"language_early32_roster/"
OLD=ROLE+"language_small_effect_roster/"
OLD_SCAN="be1250509b02b79f1d21a034894c0be0c0071747"
NEW_SCAN="80889b66b802f2695c8058f4bc2c74a6925cb165"
MASK=(1<<32)-1
ARMS=["ordinary_kd","row_l2_sparse_r1"]

def git(*args):
    return subprocess.check_output(["git",*args])

def stream(master,key):
    return int(canonical(["BASE-002-D1",master,key,0])[:16],16)

def audit():
    roster=checked(NEW+"roster.json","4d1ee54842b1627d6c900aecc04a7f60199ad1b59f6ec5715bd4f1b6cdf1f44f")
    inv=checked(NEW+"inventory.json","bf7e56c0a610a3e18582ffe66db776ff1c69a1d27d649a610204e3592b377f0c")
    tape=checked(NEW+"tape.json","503f375bed759afab5ccd39051c54cb236bec7dc437149c6ea480c31b06f1d11")
    original=checked(OLD+"roster.json","a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0")
    past=json.loads(git("show",OLD+"prior_seeds.json"))["positive_31bit_denylist"]
    assert canonical(past)==original["denylist_sha256"]==inv["historical_enrollment_sha256"]
    trials=original["pilot"]+original["confirmation"]
    assert len(trials)==80 and 209849 in past
    newer={n for vals in inv["additional_seed_metadata"].values() for n in vals}
    previous=set(past)|{r["master_seed"] for r in trials}|{n for n in newer if 0<n<2**31}
    denied=previous|newer|{stream(v,k) for v in previous for k in ("initialization","dropout")}
    assert canonical(sorted(denied))==inv["denied_full_sha256"]==roster["denied_full_sha256"]
    low={n&MASK for n in denied}
    assert canonical(sorted(low))==inv["denied_low32_sha256"]
    # Superset corroboration: scan ALL decimal integer literals in changed protocol/config files, independently of naming conventions.
    paths=git("diff","--name-only","--diff-filter=ACMR",OLD_SCAN,NEW_SCAN,"--","configs","research/protocols").decode().splitlines()
    assert set(paths)==set(inv["additional_seed_metadata"])
    broad=set()
    for path in paths:
        text=git("show",NEW_SCAN+":"+path).decode()
        nums={int(tok) for tok in re.findall(r"(?<![A-Za-z0-9_])[0-9]{1,20}(?![A-Za-z0-9_])",text)}
        assert set(inv["additional_seed_metadata"][path])<=nums
        broad.update(n for n in nums if 0<n<2**64)
    broad.update(stream(n,k) for n in list(broad) if n<2**31 for k in ("initialization","dropout"))
    aliases={n&MASK for n in broad}|low
    picked=set()
    for i,r in enumerate(roster["rows"],1):
        msg=f"W2-EARLY32-v1\nv1\nmaster\nexploratory\n{i}\n0"
        master=int(sha256(msg.encode("ascii")).hexdigest()[:8],16)&0x7fffffff
        assert (r["index"],r["retry"],r["stage"],r["master_seed"])==(i,0,"exploratory",master)
        ints=master,stream(master,"initialization"),stream(master,"dropout")
        assert r["initialization_seed"]==ints[1] and r["dropout_seed"]==ints[2]
        residues={v&MASK for v in ints}
        assert len(residues)==3 and not residues.intersection(aliases|picked)
        picked.update(residues)
        assert r["arm_order"]==(ARMS if i%2 else ARMS[::-1])
    assert len(picked)==18
    assert canonical({k:v for k,v in roster.items() if k!="roster_sha256"})==roster["roster_sha256"]
    source=checked(OLD+"tape.json","c3050b6a7bcb9aef5387f56fedc25e0561d389dd810d3af120955e19d2751e84")
    expected,_=reference()
    rows=tape["rows"]
    assert rows==source["rows"][:32]
    assert [[r[k] for k in e] for r,e in zip(rows,expected,strict=True)]==[list(e.values()) for e in expected]
    assert canonical([r["windows"] for r in rows])==tape["prefix_tape_sha256"]==roster["prefix_tape_sha256"]
    positions=[];pairs=[]
    for j,r in enumerate(rows,1):
        assert canonical(r["windows"])==r["batch_sha256"] and len(r["windows"])==4
        owned=[(w["epoch"],w["document_id"],target) for w in r["windows"] for target in range(w["first_owned"],w["end"])]
        assert len(owned)==r["owned_targets"] and all(k[1].startswith("wikitext2:train:") for k in owned)
        positions.extend(owned)
        w=r["windows"][0];off=r["predictor_local_offsets"]
        assert r["ordered_local_pairs"]==[[0,1],[1,2],[0,1],[2,3]]
        loc=[w["start"]+i for i in off]
        assert all((w["epoch"],w["document_id"],i+1) in owned for i in loc)
        pairs.extend([j,w["epoch"],w["document_id"],loc[i],loc[k]] for i,k in r["ordered_local_pairs"])
    assert len(set(positions))==len(positions)==8365 and len(pairs)==128
    assert canonical(positions)==tape["ordered_fit_owner_keys_sha256"] and canonical(pairs)==tape["ordered_absolute_predictor_pairs_sha256"]
    return dict(decision="accepted_prospective_roster_and_prefix",role_source=NEW,study=roster["study_id"],
                rows=roster["rows"],denied_integers=len(denied),denied_low32=len(low),new_files_examined=len(paths),
                additional_broad_low32=len(aliases-low),original_population=len(trials),new_streams_and_masters=18,
                collisions=0,raw_prefix_sha256=tape["prefix_tape_sha256"],training_owners=len(positions),
                raw_owner_sha256=canonical(positions),ordered_edges=len(pairs),raw_pair_sha256=canonical(pairs))

if __name__=="__main__":
    print(json.dumps(audit(),indent=2,ensure_ascii=False))
