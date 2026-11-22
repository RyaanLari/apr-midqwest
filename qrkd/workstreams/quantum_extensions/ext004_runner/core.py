"""Frozen study inputs, content-addressed objects and the coordinator-owned discovery gate."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
import psutil
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREP=HERE.parent/"ext004_preparation"
sys.path[:0]=[str(PREP),str(ROOT/"src")]
import design as D
import sensitivity as S
from qrkd.cli import validate_review
from qrkd.language_training import _run_lock as lock
from qrkd.training import model_digest
from qrkd.vision_models import build_vision_model

CANONICAL=Path(subprocess.check_output(["git","rev-parse","--path-format=absolute","--git-common-dir"],cwd=ROOT,text=True).strip()).parent
REVIEW="09c5c4b27255591caf1f944291bd47dd842b1358"
REVIEWFILE="workstreams/reviewer/ext004_prep/REVIEW.json"
BASE_REVIEW="dc306a2b0fc7b22691cf56598aac8f10e89f0557"
BASEFILE="workstreams/reviewer/base002_stage/REVIEW.json"
BASESELECTION="workstreams/reviewer/base002_stage/vision.json"
IMAGES="ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db"
LABELS="65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5"
G2=S.G2
S1="f91040e2561e5d913d7dddacbdced2ecc57533358f056bc7f026c2c06b726105"
QUEUE="033bfd53eec105f20ace481acb285e7d99f267d5f3679e61e6d449385ca30cd0"
DISCOVERY_DIR=ROOT/"artifacts/EXT004-G2-discovery"
DISCOVERY_ACCESSION=CANONICAL/"artifacts/EXT004-G2-discovery"
CONFIRM_DIR=ROOT/"artifacts/CONF002-EXT004-USPS"


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    psutil.Process().cpu_affinity([2])


def sha(b):
    return hashlib.sha256(b).hexdigest()


def file_sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def encoded(v):
    return (json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode()


def require(condition,msg):
    if not condition:
        raise ValueError(msg)


def read(p):
    return json.loads(Path(p).read_bytes())


def put(p,b,*,replace=False):
    """Publish complete bytes atomically and enforce immutable contents by default."""
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write(b)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        if replace:
            os.replace(tmp,p)
        else:
            try: os.link(tmp,p)
            except FileExistsError:
                require(file_sha(p)==sha(b),"Immutable artifact conflict: "+str(p))
    finally:
        tmp.unlink(missing_ok=True)
    return sha(b)


def save(p,v):
    return put(p,encoded(v))


def object_put(folder,v):
    buf=io.BytesIO()
    torch.save(v,buf)
    data=buf.getvalue()
    ident=sha(data)
    put(Path(folder)/(ident+".pt"),data)
    return ident


def object_get(folder,ident):
    require(isinstance(ident,str) and len(ident)==64 and all(c in "0123456789abcdef" for c in ident),"Invalid object identity")
    data=(Path(folder)/(ident+".pt")).read_bytes()
    require(sha(data)==ident,"Model/cache object failed content check")
    return torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)


def tracked(ref,path):
    return subprocess.check_output(["git","show",ref+":"+path],cwd=ROOT)


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def read_review(main,pin,path):
    require(subprocess.run(["git","merge-base","--is-ancestor",pin,main],cwd=ROOT).returncode==0,"Review not integrated")
    original=tracked(pin,path)
    require(tracked(main,path)==original,"Independent review bytes changed")
    rev=json.loads(original)
    require(rev["reviewer_id"]!=rev["producer_id"] and rev["checks_performed"],"Missing independent reviewer")
    return rev


def code_id():
    dependencies=[*(HERE/name for name in ("core.py","engine.py","authority.py","panel.py","run.py")),PREP/"design.py",PREP/"sensitivity.py",ROOT/"src/qrkd/extension_screen.py",
                  ROOT/"src/qrkd/vision_models.py",ROOT/"src/qrkd/baselines.py",ROOT/"src/qrkd/comparative_relations.py",
                  ROOT/"src/qrkd/training.py",ROOT/"configs/experiments/ext004_preparation.json",
                  ROOT/"research/specifications/extensions/EXT-001-R1.json"]
    return {p.relative_to(ROOT).as_posix():file_sha(p) for p in sorted(dependencies)}


def gate(phase):
    """No caller-supplied state or review. Coordinator's integrated main and live checkout must agree."""
    main=git("rev-parse","refs/heads/main")
    state=json.loads(tracked(main,"state/campaign.json"))
    live=read(CANONICAL/"state/campaign.json")
    task="EXT-004" if phase=="discovery" else "CONF-002"
    catalogue=json.loads(tracked(main,"research/tasks.json"))["tasks"]
    dependencies=next(x["depends_on"] for x in catalogue if x["id"]==task)
    for dep in dict.fromkeys(["BASE-002",*dependencies]):
        entry=state["tasks"].get(dep,{})
        require(entry.get("status")=="accepted" and entry==live["tasks"].get(dep),
                "Production closed: "+dep+" lacks a live, committed acceptance")
        receipt=entry["reviewer_record"]
        actual=validate_review(CANONICAL,receipt["path"],"task",dep,"accepted",entry["evidence"])
        require(actual==receipt and sha(tracked(main,receipt["path"]))==receipt["sha256"],"Acceptance receipt changed")
    require(state["tasks"].get(task,{}).get("status")=="running" and live["tasks"].get(task)==state["tasks"][task],
            "Coordinator has not opened and allocated "+task)
    frozen=audited_selection(main)
    for name in code_id():
        validate_source_transport(tracked(main,name),(ROOT/name).read_bytes(),name)
    return {"task":task,"allocation_commit":main,**frozen,"base_acceptance":state["tasks"]["BASE-002"]["reviewer_record"]}


def validate_source_transport(blob,checkout,name):
    if checkout==blob:
        return "exact"
    # Allow a fully reversible homogeneous Git LF -> Windows CRLF checkout. Mixed edits fail.
    lf=bytes([10])
    crlf=bytes([13,10])
    require(crlf not in blob and blob.replace(lf,crlf)==checkout and checkout.replace(crlf,lf)==blob,
            "Execution source differs from committed bytes: "+name)
    return "reversible_lf_to_crlf"


def audited_selection(main):
    reg=read_review(main,REVIEW,REVIEWFILE)
    require(reg["decision"]=="preregistration_verified","G2/S1 learning specification unreviewed")
    audit={}
    for item in reg["evidence"]:
        name=item["path"]
        try:
            blob=subprocess.check_output(["git","show",main+":"+name],cwd=ROOT,stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            p=CANONICAL/name
            require(p.is_file() and file_sha(p)==item["sha256"],"Archived G2 review input changed: "+name)
            audit[name]={"wire":"canonical_raw","signed":item["sha256"]}
            continue
        # The review hashes are authoritative. Never replace them with hashes of normalized data.
        if sha(blob)==item["sha256"]:
            mode="git_exact"
        else:
            checkout=(CANONICAL/name).read_bytes()
            require(sha(checkout)==item["sha256"],"Signed G2 review bytes changed: "+name)
            mode=validate_source_transport(blob,checkout,name)
        audit[name]={"wire":mode,"signed":item["sha256"]}
    base=read_review(main,BASE_REVIEW,BASEFILE)
    selected=next(x for x in base["evidence"] if x["path"]==BASESELECTION)
    content=tracked(main,BASESELECTION)
    require(sha(content)==selected["sha256"],"Independent baseline selection changed")
    w=json.loads(content)["trial"]["winners"]
    require((w["C01-KD"]["family"],w["C01-KD"]["slot"],w["C02-classical"]["family"],w["C02-classical"]["slot"])
            ==("ordinary_kd",3,"trig_r1",0),"Frozen comparator and accepted selection differ")
    return {"preregistration_review":sha(tracked(REVIEW,REVIEWFILE)),
            "baseline_selection_sha256":selected["sha256"],"signed_evidence":audit}


def roster():
    p=PREP/"g2/components.json"
    mask=PREP/"g2/sur_disjoint_mask.json"
    require(file_sha(p)==G2 and file_sha(mask)==S1,"G2/S1 roster changed")
    c=read(p)
    jobs=D.queue(c)
    require(D.digest(jobs)==QUEUE and len(jobs)==168,"Discovery queue mismatch")
    return c,read(mask),jobs


def mnist_rows(entries):
    raw=CANONICAL/"data/vision/MNIST/raw"
    img=raw/"train-images-idx3-ubyte"
    lab=raw/"train-labels-idx1-ubyte"
    require(file_sha(img)==IMAGES and file_sha(lab)==LABELS,"Training IDX source changed")
    x=np.memmap(img,mode="r",offset=16,shape=(60000,28,28),dtype=np.uint8)
    y=np.memmap(lab,mode="r",offset=8,shape=(60000,),dtype=np.uint8)
    ids=[r["rows"][0] for r in entries]
    require(len(set(ids))==len(ids) and all(r["rows"]==[i] and r["group"]==sha(x[i].tobytes()) for r,i in zip(entries,ids)),
            "Physical IDX pixel/row mismatch")
    return torch.from_numpy(np.array(x[ids])).unsqueeze(1).float()/255,torch.tensor(y[ids],dtype=torch.long)


def teacher():
    file=CANONICAL/"artifacts/train-001-t1-mnist-fixed/teacher.pt"
    require(file_sha(file)==D.CFG["teacher_checkpoint"],"Teacher checkpoint mismatch")
    m=build_vision_model("mnist","teacher").eval().requires_grad_(False)
    m.load_state_dict(torch.load(file,map_location="cpu",weights_only=True)["state"])
    require(model_digest(m)==D.CFG["teacher_tensors"],"Teacher value hash mismatch")
    return m
