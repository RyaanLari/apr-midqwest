"""Single-episode REP-only classifier scoring. Preflight panel before opening any test source."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import os
import tempfile
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from qrkd.training import model_digest
from qrkd.training_vision import architecture
from qrkd.vision_models import build_vision_model
from .collect import collect, compact_hash
from .lane_images import assemble, check_ids, id_hash
from .paired_analysis import summarize
from .queue import CONFIG, ROOT, trials


SIGNATURE="331eb330761d27096714214d57394ab85f739f80"
ARITHMETIC="f5f6d8c93aee630b4caee39b99ca877e1c0e9050"
RELEASE_PATH="workstreams/reviewer/proto001/REP-001-V1-release.json"
STOP_PATH="research/evidence/REP-001-V1-resource-stop.json"
ID_FILES={"mnist":"8e257de7db320c217e6bda2bff12a508aafca21f8f6409185408c9c3465f9028",
          "cifar10":"3a68136eb93da5d120c13c7d274a086640d29920fd091e5bbd5f2397fa71ed74"}
EPISODE="REP-001-V1-official-rep-lane-once"


def utc():
    return datetime.now(timezone.utc).isoformat()


def blob(version,path):
    return subprocess.check_output(["git","show",f"{version}:{path}"],cwd=ROOT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path,value):
    with path.open("x",encoding="utf8",newline="\n") as stream:
        json.dump(value,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write("\n")


def archive_failures(queue,jobs):
    records={}
    for job in jobs:
        path=queue/job["trial_id"]/"segments.jsonl"
        if path.exists():
            segments=[json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
            records[job["trial_id"]]={"sha256":sha(path.read_bytes()),"segments":segments}
    # The production queue has one prior setup-only failure, retained in its original store.
    initial=queue.parent/"rep-001-v1-local"
    files={}
    for name in ("queue_status.json","supervisor.log"):
        if (initial/name).is_file():
            files[str(initial/name)]=sha((initial/name).read_bytes())
    return {"per_trial_segments":records,"setup_failure_files":files}


def finality(missing, panel_digest, resource_stop):
    if not missing:
        return "all_registered_endpoints"
    if not resource_stop:
        raise ValueError(f"Panel is still open with {len(missing)} missing endpoints")
    if (resource_stop.get("task_id")!="REP-001" or resource_stop.get("protocol_id")!="REP-001-V1" or
        resource_stop.get("status")!="registered_resource_stop" or not resource_stop.get("reason") or
        resource_stop.get("panel_sha256")!=panel_digest or set(resource_stop.get("missing_trial_ids",[]))!=set(missing)):
        raise ValueError("Resource-stop record does not match the available and missing registered endpoints")
    return "registered_resource_stop"


def preflight(queue,release,*,resource_stop=None):
    config=json.loads(CONFIG.read_bytes())
    jobs=list(trials(config))
    if compact_hash(jobs)!=release["expanded_92_recipes_sha256"]:
        raise ValueError("Expanded trial list differs from custody authorization")
    if len(jobs)!=92 or release["release_id"]!=EPISODE or release["epochs"]!=10:
        raise ValueError("Incorrect release scope")
    audit=collect(queue)
    finished={r["trial_id"]:r for r in audit["trial_status"] if r["status"]=="succeeded"}
    missing=[j["trial_id"] for j in jobs if j["trial_id"] not in finished]
    identities=[(j["trial_id"],finished[j["trial_id"]]["checkpoint"]["sha256"] if j["trial_id"] in finished else None)
                for j in jobs]
    digest=compact_hash(identities)
    state=finality(missing,digest,resource_stop)
    if not finished:
        raise ValueError("No eligible final checkpoints")
    qstatus=json.loads((queue/"queue_status.json").read_bytes())
    if state=="registered_resource_stop" and qstatus["status"]=="running":
        raise ValueError("Training queue still reports an active run")
    for key,record in finished.items():
        source=json.loads((queue/key/"manifest.json").read_bytes())
        if source["code"]["commit"]!=release["executed_recipe_compatible_code"] or source["code"]["dirty"]:
            raise ValueError(f"Unregistered training executable for {key}")
    return config,jobs,finished,{r["trial_id"]:r for r in audit["normalized_rows"]["development"]},{
        "finality":state,"panel_sha256":digest,"trial_endpoints":identities,"missing_trial_ids":missing,
        "source_manifests":{key:r["manifest_sha256"] for key,r in finished.items()},
        "source_statuses":audit["trial_status"],"failures_and_attempts":archive_failures(queue,jobs),
    }


@torch.inference_mode()
def score_rows(model,images,labels,ids,batch_size=64):
    if len(images)!=len(labels) or len(ids)!=len(labels) or not ids or len(set(ids))!=len(ids):
        raise ValueError("Each input must have one unique physical ID and one label")
    ordered=[]
    predictions=hashlib.sha256()
    correct=0
    nll=0.
    model.eval()
    for start in range(0,len(ids),batch_size):
        end=min(start+batch_size,len(ids))
        x=torch.from_numpy(np.array(images[start:end],copy=True)).float().div_(255.)
        y=torch.from_numpy(np.array(labels[start:end],copy=True)).long()
        logits=model(x)
        if logits.shape!=(end-start,10) or not torch.isfinite(logits).all():
            raise ValueError("Classifier produced invalid per-row logits")
        pred=logits.argmax(1)
        predictions.update(pred.to(torch.uint8).numpy().tobytes())
        correct+=int((pred==y).sum())
        nll+=float(F.cross_entropy(logits.double(),y,reduction="sum"))
        ordered.extend(ids[start:end])
    if ordered!=ids:
        raise ValueError("Model prediction order/coverage differs from release")
    return {"correct":correct,"examples":len(ordered),"total_nll":nll,"mean_nll":nll/len(ordered),
            "ordered_ids_sha256":id_hash(ordered),"ordered_prediction_u8_sha256":predictions.hexdigest()}


def load_model(queue,job,end):
    key=job["trial_id"]
    path=queue/key/end["path"]
    data=path.read_bytes()
    if sha(data)!=end["sha256"]:
        raise ValueError(f"Changed final checkpoint for {key}")
    record=torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
    role=job["role"]
    seed=job["teacher_seed"] if role=="teacher" else job["student_seed"]
    model=build_vision_model(job["dataset"],role)
    if (record["role"],record["seed"],record["epochs"])!=(role,seed,10):
        raise ValueError(f"Checkpoint role/seed/epoch mismatch for {key}")
    source=json.loads((queue/key/"dataset.json").read_bytes())
    if (record["architecture"]!=architecture(model) or record["dataset_contract"]!=source["data_contract"]
        or record["identity"]["split"]!=source["data_contract"] or record["identity"]["config_sha256"]!=compact_hash(job)):
        raise ValueError(f"Checkpoint architecture, data, or recipe mismatch for {key}")
    model.load_state_dict(record["state"],strict=True)
    if model_digest(model)!=record["fingerprint"]:
        raise ValueError(f"Model fingerprint mismatch for {key}")
    return model.eval()


def signed_inputs():
    record=json.loads(blob(SIGNATURE,RELEASE_PATH))
    for name in ("workstreams/reproduction/rep001/paired_analysis.py","research/protocols/REP-001-V1-A1.md"):
        if (ROOT/name).read_bytes().replace(b"\r\n",b"\n")!=blob(ARITHMETIC,name):
            raise ValueError("Scorer inference module differs from the signed prospective amendment")
    return record


def common_root():
    path=subprocess.check_output(["git","rev-parse","--path-format=absolute","--git-common-dir"],cwd=ROOT,text=True).strip()
    return Path(path).parent


def signed_ids(canonical,release,ds):
    data=(canonical/"research/evidence/custody/v1/rep-ids"/(ds+".json")).read_bytes()
    if sha(data)!=ID_FILES[ds]:
        raise ValueError(f"Signed row list file changed for {ds}")
    ids=json.loads(data)
    check_ids(ids,release["rows"][ds],10000)
    return ids


def stop_record(stop):
    if not stop:
        return None
    if not re.fullmatch("[0-9a-f]{40}",stop):
        raise ValueError("Supply the integrated immutable coordinator resource-stop commit")
    subprocess.run(["git","merge-base","--is-ancestor",stop,"main"],cwd=ROOT,check=True)
    return json.loads(blob(stop,STOP_PATH))


def episode(queue,data_root,*,stop=None):
    release=signed_inputs()
    canonical=common_root()
    if data_root.resolve()!=(canonical/"data/vision").resolve():
        raise ValueError("Official scoring requires the previously verified canonical data root")
    resource_stop=stop_record(stop)
    config,jobs,done,training_provenance,panel=preflight(queue,release,resource_stop=resource_stop)
    # Validate all checkpoints and both signed lists before entering the official source boundary.
    ids={}
    models={job["trial_id"]:load_model(queue,job,done[job["trial_id"]]["checkpoint"])
            for job in jobs if job["trial_id"] in done}
    for ds in ("mnist","cifar10"):
        ids[ds]=signed_ids(canonical,release,ds)
    ledger=canonical/"artifacts"/EPISODE
    ledger.mkdir(exist_ok=False)  # Shared across worktrees; any existing episode requires custody reconciliation.
    identity_files=["workstreams/reproduction/rep001/"+f for f in ("score_release.py","lane_images.py","paired_analysis.py","collect.py","queue.py")]
    save(ledger/"start.json",{"status":"reserved","release_commit":SIGNATURE,"release_sha256":sha(blob(SIGNATURE,RELEASE_PATH)),
        "signed_id_files_sha256":ID_FILES,"analysis_commit":ARITHMETIC,"resource_stop_commit":stop,"utc_before_first_source_read":utc(),
        "panel":panel,"sources":{f:sha((ROOT/f).read_bytes().replace(b"\r\n",b"\n")) for f in identity_files},
        "pid":os.getpid(),"torch":str(torch.__version__),"python":sys.version})
    try:
        rows=[]
        for ds in ("mnist","cifar10"):
            paths=([data_root/"MNIST/raw/t10k-images-idx3-ubyte",data_root/"MNIST/raw/t10k-labels-idx1-ubyte"]
                   if ds=="mnist" else [data_root/"cifar-10-batches-py/test_batch"])
            stat=lambda path:(path.stat().st_size,path.stat().st_mtime_ns)
            before=[stat(path) for path in paths]
            proof_name="MNIST" if ds=="mnist" else "CIFAR10"
            known=json.loads((ROOT/f"research/evidence/vision-verified/{proof_name}.json").read_bytes())["files"]
            if any(s[0]!=known[path.relative_to(data_root).as_posix()]["bytes"] for path,s in zip(paths,before)):
                raise ValueError("Data size differs from the historical source inventory")
            (images,labels),access=assemble(ds,ids[ds],release["rows"][ds],paths)
            if before!=[stat(path) for path in paths]:
                raise ValueError("Physical source changed during explicit row reads")
            source_receipts={str(p):{"historically_verified_sha256":known[p.relative_to(data_root).as_posix()]["sha256"],
                                "size_at_access":s[0],"mtime_ns_at_access":s[1]} for p,s in zip(paths,before)}
            save(ledger/f"{ds}.access.json",{"dataset":ds,"lane":"rep","source_files":source_receipts,
                 "official_identity_only_manifest_sha256":release["official_identity_only_manifest_sha256"],
                 "selected_file_sha256":release["rows"][ds]["selected_file_sha256"],**access})
            for j in jobs:
                key=j["trial_id"]
                if j["dataset"]!=ds or key not in models:
                    continue
                scores=score_rows(models[key],images,labels,ids[ds])
                provenance=training_provenance[key]
                rows.append({**scores,"epoch":10,"trial_id":key,"population":"replication_bucket",
                    "population_sha256":scores["ordered_ids_sha256"],"endpoint_sha256":done[key]["checkpoint"]["sha256"],
                    "initial_state_sha256":provenance["initial_state_sha256"],"teacher_state_sha256":provenance["teacher_state_sha256"]})
        if {r["trial_id"] for r in rows}!=set(done) or len(rows)!=len(done):
            raise ValueError("Evaluated panel differs from locked terminal panel")
        result={"normalized_rows":rows,"analysis":summarize(rows,"replication_bucket",config),"panel_sha256":panel["panel_sha256"]}
        sealed={"status":"consumed","release_id":EPISODE,"utc_released":utc(),
                "panel_sha256":panel["panel_sha256"],"scored_checkpoints":len(rows),"release_commit":SIGNATURE,
                "scores_compact_sha256":compact_hash(result),"scores":result,
                "audit_sha256":{p.name:sha(p.read_bytes()) for p in sorted(ledger.glob("*.access.json"))}}
        # The only public score record first appears as a complete file with its consumption receipt.
        with tempfile.NamedTemporaryFile(dir=ledger,prefix=".sealed-",suffix=".tmp",delete=False) as stream:
            tmp=Path(stream.name)
        try:
            tmp.write_bytes((json.dumps(sealed,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
            os.link(tmp,ledger/"consumed.json")
        finally:
            tmp.unlink(missing_ok=True)
    except BaseException as error:
        save(ledger/"interrupted.json",{"utc":utc(),"error":type(error).__name__,"message":str(error),
             "panel_sha256":panel["panel_sha256"],"release_state":"reserved; scorer refuses automatic re-entry"})
        raise
    return ledger


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue",type=Path)
    parser.add_argument("data_root",type=Path)
    parser.add_argument("--resource-stop-commit")
    parser.add_argument("--preflight-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.preflight_only:
        # This mode never opens protected arrays and never reserves a released scoring episode.
        preflight(args.queue,signed_inputs(),resource_stop=stop_record(args.resource_stop_commit))
        print("Complete compatible checkpoint panel verified")
    else:
        print(episode(args.queue,args.data_root,stop=args.resource_stop_commit))
