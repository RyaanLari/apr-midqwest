"""Reduce native causal pre-update fitting totals. Only journal and restore members are opened."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json
import math
import subprocess
import sys

OLD=("ad1ea402164e3f173fa5996db9108fa203407b22:handoff/language-minilm-v1/peer/w2-warm-r1-suffix/native-analysis.zip",
     "783fe36055827c3ed5cc625dd0d09f27bd11ef40b4c809851ce9feb275cfe225")
NEW=("f3d3c867ca65bbd58615af3cd5eae2002fe760aa:handoff/language-minilm-v1/peer/w2-warm-perm-r1/native-analysis.zip",
     "4bcc8f8f08f332718faf3dd1656ffeeb6c98897001d032d634817326f2e1414d")
REG="d4d8267acc377626aaa64fc5d0f7dda4c5973525:workstreams/classical_baselines/language_warm_fit_loss/PROTOCOL.md"
WIT="e4ec6c1e2010b60bba24b0d8e8a5d958cbeb1566:workstreams/tensor_networks/language_warm_suffix/full-suffix.json"
WINDOWS=((128,254),(128,159),(160,191),(192,223),(224,254))
SIG=("ordinary","intact","broken")
NATIVE=("warm_ordinary_kd","warm_sparse_r1_lambda4","warm_sparse_r1_permuted")
RESULTS=("CE","T2_KL","base")
OTHER=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(OTHER/"language_warm_suffix"))
from check import tape,digest
from audit import fit_reference


def git(ref):return subprocess.check_output(["git","show",ref])
def sha(b):return sha256(b).hexdigest()

def read_fields(arm,key,archive):
    origin,digest0=archive
    b=git(origin); assert sha(b)==digest0
    prefix="W2-WARM-PERM-R1" if key=="broken" else "W2-WARM-R1-SUFFIX"
    bas=prefix+"/"+arm+"/"
    with ZipFile(BytesIO(b)) as z:
        restore=json.loads(z.read(bas+"restore.json"))
        raw=z.read(bas+"fit-attempts.jsonl")
    rows=[json.loads(line) for line in raw.splitlines()]
    out={}; physical=0; skipped=0
    for idx,r in enumerate(rows,1):
        physical+=r["owned_targets"]; k=r["logical_step"]; v=r["values"]; obs=r["observation"]
        assert k==128+len(out) and r["physical_attempt_arm"]==idx
        assert obs["adam_step_before"]==k-1 and v["valid_targets"]==r["owned_targets"]
        if obs["outcome"]=="amp_skip":
            assert not v["optimizer_applied"] and obs["optimizer_step_calls"]==0 and obs["rng_restored_after_skip"]
            skipped+=1;continue
        assert obs["outcome"]=="applied" and v["optimizer_applied"] and obs["optimizer_step_calls"]==1 and obs["adam_step_after"]==k
        terms=v["relation"]; edges=[] if terms is None else list(map(tuple,terms["pairs"]))
        assert (terms is None)==(key=="ordinary")
        h=0. if not edges else terms["raw_losses"]["relation"]
        n=v["valid_targets"]; u,vv=v["task_ce_sum"],v["kd_sum"]
        assert math.isfinite(u+vv+h) and u>=0 and vv>=0 and math.isclose((u+vv)/(2*n)+4*h,v["objective"],abs_tol=1e-6,rel_tol=0)
        out[k]={"n":n,"CE":u,"T2_KL":vv,"base":(u+vv)/2,"H":h,"edges":edges,"batch":r["batch_sha256"]}
    assert list(out)==list(range(128,255)) and sum(r["n"] for r in out.values())==32779
    return out,{"journal_sha256":sha(raw),"restore":restore["restore_sha256"],"physical_attempts":len(rows),"physical_target_presentations":physical,
                "applied":len(out),"verified_skips":skipped}


def analyze(canonical):
    signed=json.loads(git(WIT))["rows"]; prefix,_=fit_reference(canonical); suffix,truth=tape(canonical)
    memberships=[set(),set()]; numbers=[0,0]
    for step in prefix:
        for row in step:
            keys=[(0,row["document_id"],i) for i in range(row["first_owned"],row["window_end"])]
            memberships[0].update(keys); numbers[0]+=len(keys)
    for step in suffix:
        for row in step:
            keys=[(row["epoch"],row["document_id"],i) for i in range(row["first_owned"],row["end"])]
            memberships[1].update(keys);numbers[1]+=len(keys)
    assert list(map(len,memberships))==numbers==[32976,32779] and not memberships[0]&memberships[1]
    arms={};sources={}
    for key,arm in zip(SIG,NATIVE):
        arms[key],sources[key]=read_fields(arm,key,NEW if key=="broken" else OLD)
    assert len({r["restore"] for r in sources.values()})==1
    for i,(w,group,batch) in enumerate(zip(signed,truth,suffix,strict=True)):
        k=i+128;n=sum(x["owned_targets"] for x in group); edges=list(map(tuple,group[0]["pairs"]))
        assert k==w["step"] and len(edges)==w["pair_occurrences"] and w["batch_sha256"]==digest(batch)
        for key in SIG:
            r=arms[key][k];assert r["n"]==n and r["batch"]==w["batch_sha256"]
            assert r["edges"]==(edges if key!="ordinary" else [])
    for k in RESULTS:
        assert len({r[128][k].hex() for r in arms.values()})==1
    result={}
    for lo,hi in WINDOWS:
        steps=range(lo,hi+1);den=sum(arms["ordinary"][i]["n"] for i in steps)
        rolled={"steps":len(steps),"owners":den,"arms":{},"contrasts":{}}
        for key,rows in arms.items():
            x={f:math.fsum(rows[i][f] for i in steps)/den for f in RESULTS}
            x.update({"unscaled_teacher_to_student_KL":x["T2_KL"]/4,
                      "occurrences":sum(len(rows[i]["edges"]) for i in steps),"distinct_within_step_edges":sum(len(set(rows[i]["edges"])) for i in steps)})
            vals=[rows[i]["H"] for i in steps if rows[i]["edges"]]
            x.update(active_steps=len(vals),mean_Huber_among_supported=math.fsum(vals)/len(vals) if vals else None)
            rolled["arms"][key]=x
        for a,b in (("intact","ordinary"),("broken","intact"),("broken","ordinary")):
            dif={}
            for f in RESULTS:
                vals=[arms[a][i][f]-arms[b][i][f] for i in steps]
                dif[f]={"delta_per_owner":math.fsum(vals)/den,"smaller_steps":sum(v<0 for v in vals),
                        "larger_steps":sum(v>0 for v in vals),"equal_steps":vals.count(0.)}
            rolled["contrasts"][a+"_minus_"+b]=dif
        result[f"{lo}-{hi}"]=rolled
    return {"registered":REG,"registered_sha256":sha(git(REG)),"temporal_scope":"Pre-update same-current-B4 CE and native T² KL. The three states first coincide at global128; these measurements do not re-evaluate one fixed model after training.",
            "sources":sources,"old_archive":OLD[0],"new_archive":NEW[0],"prefix_and_suffix_unique_owner_counts":numbers,
            "shared_prefix_suffix_owner_count":len(memberships[0]&memberships[1]),"bitwise_shared_first_CE":arms["ordinary"][128]["CE"],
            "bitwise_shared_first_T2_KL":arms["ordinary"][128]["T2_KL"],"empty_global_164":{k:v[164] for k,v in arms.items()},"periods":result}

if __name__=="__main__":
    Path(sys.argv[2]).write_bytes((json.dumps(analyze(Path(sys.argv[1])),indent=2,allow_nan=False)+"\n").encode())
