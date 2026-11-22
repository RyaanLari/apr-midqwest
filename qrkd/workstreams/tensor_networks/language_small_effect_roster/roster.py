"""Create the prospective small-effect roster from immutable enrollment metadata, without model or score APIs."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess


STUDY="W2-SMALL-R1-P8"
NATIVE_STUDY="BASE-002-D1"
REGISTRY="be1250509b02b79f1d21a034894c0be0c0071747"
SEED_TAPE=209837
RESERVATION=209849
TAPE="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
OWNERS="3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
ARMS=("ordinary_kd","row_l2_sparse_r1")
CAP=2**31-1
NUM=re.compile(r"(?<![\w.\-])\d{1,10}(?![\w.])")
HERE=Path(__file__).resolve().parent


def compact(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()


def git_bytes(*args):return subprocess.check_output(["git",*args])


def enrollment_inventory():
    """Read all tracked text declarations. Keep only integer tokens on seed/registration provenance, never score values as observations."""
    lines=git_bytes("ls-tree","-lr",REGISTRY,"--","configs","research","state","workstreams","scripts","prompts").decode().splitlines()
    files=[]
    for ln in lines:
        spec,path=ln.split("\t",1)
        mode,kind,obj,size=spec.split()
        if kind=="blob" and path.endswith((".py",".json",".md",".toml",".yaml",".yml",".tsv")):
            files.append((path,obj,int(size)))
    # Communicate path identifiers to a single read-only git process; no command shells or per-file writes.
    raw=git_bytes_batch([obj for _,obj,_ in files])
    pos=0; sources=defaultdict(list);files_with_seeds=set()
    def note(value,where):
        if 1<=value<=CAP:
            sources[value].append(where);files_with_seeds.add(where.split("#",1)[0])
    def gather(value,where):
        if type(value) is int: note(value,where)
        elif isinstance(value,str) and len(value)<=256:
            for t in NUM.findall(value):note(int(t),where)
        elif isinstance(value,list):
            for v in value:gather(v,where)
        elif isinstance(value,dict):
            for k,v in value.items():
                if str(k).isdecimal():note(int(k),where)
                gather(v,where)
    def visit(value,path,where=""):
        if isinstance(value,dict):
            for k,v in value.items():
                key=str(k).lower()
                at=where+"/"+str(k)
                if "seed" in key and not any(x in key for x in ("sha","hash","digest")):
                    gather(v,path+"#"+at)
                else:visit(v,path,at)
        elif isinstance(value,list):
            for i,v in enumerate(value):visit(v,path,where+"/"+str(i))
    for path,obj,size in files:
        stop=raw.index(b"\n",pos);header=raw[pos:stop].decode().split()
        assert header[:2]==[obj,"blob"] and int(header[2])==size
        buf=raw[stop+1:stop+1+size];pos=stop+2+size
        if b"seed" not in buf.lower():continue
        text=buf.decode("utf-8-sig",errors="replace")
        if path.endswith(".json"):
            visit(json.loads(text),path)
        # Conservative fallback for human/source declarations and seeds embedded in free text.
        # Reject other small integers on such lines as a safety superset. Cap line length to prose/source bounds.
        for line_num,line in enumerate(text.splitlines(),1):
            if "seed" in line.lower() and len(line)<=800:
                for t in NUM.findall(line):note(int(t),path+"#L"+str(line_num))
    note(SEED_TAPE,"explicit packet#old-data-and-model")
    note(RESERVATION,"explicit packet#untouched-reserved")
    examples={str(k):{"mentions":len(set(v)),"source_examples":sorted(set(v),key=lambda x:(0 if x.startswith("configs/") else 1,len(x),x))[:4]}
              for k,v in sorted(sources.items())}
    return {"campaign_scope_commit":REGISTRY,"tracked_metadata_files_scanned":len(files),"files_with_candidate_ids":len(files_with_seeds),
            "tracked_bytes_scanned":sum(size for _,_,size in files),"positive_31bit_denylist":sorted(sources),
            "denylist_sha256":sha256(compact(sorted(sources))).hexdigest(),"source_examples":examples,
            "scope":"Committed configs, research protocols/evidence, state, scripts, workstream sources/reports and prompts including conservative numeric matches on seed-labeled lines. Out-of-repository undeclared enrollment cannot be certified."}


def git_bytes_batch(objects):
    return subprocess.check_output(["git","cat-file","--batch"],input=("\n".join(objects)+"\n").encode())


def hashed(domain,stage,index,retry=None):
    keys=[STUDY,"v1",domain,stage,str(index)]
    if retry is not None:keys.append(str(retry))
    return sha256("\n".join(keys).encode("utf8")).digest()


def stream(seed,role):
    return int.from_bytes(sha256(compact([NATIVE_STUDY,seed,role,0])).digest()[:8],"big")


def create(inventory):
    blocked=set(inventory["positive_31bit_denylist"]);used=set();streams=set()
    output={"study_id":STUDY,"native_study_id":NATIVE_STUDY,"fixed_data_seed":SEED_TAPE,
            "fixed_tape_sha256":TAPE,"development_owners_sha256":OWNERS,
            "denylist_sha256":inventory["denylist_sha256"],"arm_names":list(ARMS)}
    for stage,count in (("pilot",8),("confirmation",72)):
        rows=[]
        for index in range(1,count+1):
            retry=0
            while True:
                master=int.from_bytes(hashed("master",stage,index,retry)[:4],"big") & CAP
                if master and master not in blocked and master not in used:break
                retry+=1
            used.add(master)
            first_bit=hashed("arm-order",stage,(index+1)//2)[0]&1
            first=first_bit if index%2 else 1-first_bit
            init=stream(master,"initialization");drop=stream(master,"dropout")
            assert init!=drop and init not in streams and drop not in streams
            streams.update((init,drop))
            rows.append({"stage":stage,"index":index,"master_seed":master,"retry":retry,
                         "initialization_seed":init,"dropout_seed":drop,"arm_order":[ARMS[first],ARMS[1-first]]})
        assert sum(r["arm_order"][0]==ARMS[0] for r in rows)==count//2
        output[stage]=rows
    assert len(used)==80 and len(streams)==160
    return {**output,"roster_sha256":sha256(compact(output)).hexdigest()}


def dump_new(path,r):
    with Path(path).open("xb") as f:f.write((json.dumps(r,indent=2,ensure_ascii=False)+"\n").encode())


def load_roster(path):
    r=json.loads(Path(path).read_bytes())
    stored=r.pop("roster_sha256")
    if sha256(compact(r)).hexdigest()!=stored:
        raise ValueError("Roster canonical digest mismatch")
    return {**r,"roster_sha256":stored}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--inventory",type=Path,required=True);p.add_argument("--roster",type=Path,required=True)
    args=p.parse_args();inv=enrollment_inventory();r=create(inv);dump_new(args.inventory,inv);dump_new(args.roster,r)
    print(json.dumps({"roster_sha256":r["roster_sha256"],"inventory_size":len(inv["positive_31bit_denylist"]),"pilot":r["pilot"],"confirmation_master_seeds":[x["master_seed"] for x in r["confirmation"]]}))
