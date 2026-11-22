"""Conditional USPS custody derives the selection from the existing accepted EXT-004 review."""
import bz2
import json
import os
from pathlib import Path
import subprocess

from core import (CANONICAL,CONFIRM_DIR,D,DISCOVERY_ACCESSION,ROOT,encoded,file_sha,np,read,require,sha,tracked,torch)

RELEASEPATH="research/evidence/CONF-002-EXT004-USPS-release.json"


def executor(main):
    agents=json.loads(tracked(main,"state/agents.json"))["roles"]
    runner=agents["reviewer"]
    require(runner["native_id"]!=agents["quantum_extensions"]["native_id"] and
            ROOT.resolve()==Path(runner["worktree"]).resolve() and os.environ.get("CODEX_THREAD_ID")==runner["native_id"],
            "Conditional replication belongs to the allocated independent reviewer")
    return runner["native_id"]


def independent_record(main,path):
    """A one-use coordinator-integrated release may be supplied at its actual tracked evidence path."""
    p=Path(path)
    require(not p.is_absolute() and ".." not in p.parts,"Expected canonical relative release record")
    try: content=subprocess.check_output(["git","show",main+":"+p.as_posix()],cwd=ROOT,stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as error: raise ValueError("No integrated single-use release: "+str(p)) from error
    r=json.loads(content)
    require(r["executor_id"]==executor(main) and r["task"]=="CONF-002","Wrong independent release executor")
    return r,sha(content)


def links_primary(value,target):
    if isinstance(value,list): return any(links_primary(v,target) for v in value)
    if not isinstance(value,dict): return False
    if value.get("primary_sha256")==target: return True
    if str(value.get("path","")).replace(chr(92),"/").endswith("/primary.json") and value.get("sha256")==target: return True
    for k,v in value.items():
        if str(k).replace(chr(92),"/").split("/")[-1]=="primary.json" and (v==target or isinstance(v,dict) and v.get("sha256")==target):
            return True
        if links_primary(v,target): return True
    return False


def selected(main):
    executor(main)
    state=json.loads(tracked(main,"state/campaign.json"))["tasks"]["EXT-004"]
    review=state["reviewer_record"]
    content=tracked(main,review["path"])
    require(sha(content)==review["sha256"] and review["reviewer_id"]!=review["producer_id"],"Missing accepted decision review")
    primary=read(DISCOVERY_ACCESSION/"primary.json")
    digest=file_sha(DISCOVERY_ACCESSION/"primary.json")
    matched=False
    for e in json.loads(content)["evidence"]:
        p=Path(e["path"])
        p=p if p.is_absolute() else CANONICAL/p
        if e["sha256"]==digest and p.name=="primary.json":
            matched=True
        elif p.suffix==".json" and p.is_file() and file_sha(p)==e["sha256"]:
            matched=matched or links_primary(read(p),digest)
    require(matched,"Accepted EXT-004 review does not bind the frozen primary directly or through its evidence inventory")
    pred=read(DISCOVERY_ACCESSION/"prediction-seal.json")
    require(primary["prediction_sha256"]==pred["predictions_sha256"]==file_sha(DISCOVERY_ACCESSION/"predictions.json") and
            pred["models_sha256"]==file_sha(DISCOVERY_ACCESSION/"all-models.json"),"Retained discovery chain changed")
    choice=primary["conditional_replication_choice"]
    require(choice in D.CFG["eligibility_priority"],"The accepted primary selected no contrast")
    return choice


def claim_once(path,payload):
    with path.open("xb") as f:
        f.write(encoded(payload))
        f.flush()
        os.fsync(f.fileno())


def begin_episode(main,seal,reserve,archive,release_path=RELEASEPATH):
    choice=selected(main)
    r,release_sha=independent_record(main,release_path)
    primary=file_sha(DISCOVERY_ACCESSION/"primary.json")
    require(r["decision"]=="single_joint_usps_train_reserve_scoring" and r["contrast"]==choice
            and r["primary_sha256"]==primary and r["replication_models_sha256"]==file_sha(CONFIRM_DIR/"all-models.json")
            and seal==read(CONFIRM_DIR/"all-models.json") and r["reserve_digest"]==D.digest(reserve),"Single-use release mismatch")
    expected="3771e9dd6ba685185f89867b6e249233dd74652389f263963b3b741e994b034f"
    require(r["archive_sha256"]==expected and file_sha(archive)==expected,"USPS training archive mismatch")
    claim_once(CONFIRM_DIR/"usps-reserve-consumed.json",{"release":release_sha,"primary":primary,
               "models":r["replication_models_sha256"],"reserve":r["reserve_digest"]})


def usps_rows(reserve,archive):
    """Called only by the separate independent command after taking its unique claim."""
    selected={i:r["group"] for r in reserve for i in r["rows"]}
    positions=np.arange(28)*16//28
    seen={}
    with bz2.open(archive,"rb") as f:
        for i,line in enumerate(f):
            if i not in selected: continue
            fields=line.split()
            indices,values=zip(*(v.split(b":",1) for v in fields[1:]))
            require(tuple(map(int,indices))==tuple(range(1,257)),"USPS pixel ordering")
            x=np.array(values,np.float32).reshape(16,16)
            pixels=((x+1)/2*255).astype(np.uint8)[positions[:,None],positions]
            label=int(fields[0])-1
            require(sha(pixels.tobytes())==selected[i] and 0<=label<=9,"USPS physical image identity")
            seen[i]=(pixels,label)
    require(set(seen)==set(selected) and len(selected)==2048,"USPS reserve is incomplete")
    ids=list(selected)
    return ids,torch.from_numpy(np.stack([seen[i][0] for i in ids])).unsqueeze(1).float()/255,torch.tensor([seen[i][1] for i in ids])
