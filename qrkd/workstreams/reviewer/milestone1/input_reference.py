"""Rebuild the four-run enrollment and ownership from the pinned source pack only."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import subprocess
import sys
import unicodedata
from zipfile import ZipFile
from tokenizers import Tokenizer

INPUT = "cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef"
RUNNER = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
PACK = "handoff/wiki4080/"
def h(data):
    return sha256(data).hexdigest()
def digest(obj):
    return h(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode())
def file(ref,name):
    return subprocess.check_output(["git","show",ref+":"+name])
def windows(ids):
    first=1
    while first < len(ids):
        end=min(len(ids),128 if first==1 else first+64)
        start=max(0,end-128)
        yield start,end,first
        first=end
def relation_metadata(batch,train):
    first = batch[0]
    start, end, target = (first[k] for k in ("start","end","first_owned"))
    doc = first["document_id"]
    eligible = list(range(target-1,end-1))
    if len(eligible)<4:
        pos = eligible
    else:
        default = [start+1,start+(end-start)//3,start+2*(end-start)//3,end-2]
        pos = default if default[0]>=eligible[0] and len(set(default))==4 else [eligible[i*(len(eligible)-1)//3] for i in range(4)]
    keys = [{"sample_id":f"0/{doc}/{start}-{end}","document_id":doc,"offset":offset,"token_id":train[doc][offset]} for offset in pos]
    pairs = [[i,j] for i,j in ((0,1),(1,2),(0,1),(2,3)) if j < len(keys)]
    return {"keys":keys,"pairs":pairs}


def study(root,laptop,relation_support=False):
    manifest=json.loads(file(INPUT,PACK+"INPUTS-READY.json"))
    compressed=file(INPUT,manifest["zip_path"])
    assert manifest["experiment_id"]=="wikitext2-4080-four-v1" and manifest["runner_base"]==RUNNER
    assert len(compressed)==manifest["zip_size"] and h(compressed)==manifest["zip_sha256"]
    data={}
    with ZipFile(BytesIO(compressed)) as z:
        assert len(z.infolist())==len(manifest["members"])==7
        assert set(z.namelist())=={m["path"] for m in manifest["members"]}
        for m in manifest["members"]:
            raw=z.read(m["path"]);assert len(raw)==m["size"] and h(raw)==m["sha256"]
            assert (root/"artifacts"/m["path"]).read_bytes()==raw
            data[m["path"]]=raw
    def payload(suffix):
        return next(v for n,v in data.items() if n.endswith(suffix))
    path=root/"artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json"
    tok=Tokenizer.from_file(str(path));tokenhash=h(path.read_bytes())
    assert tokenhash=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    spec=json.loads(file(RUNNER,"configs/experiments/base002_registration.json"))
    menu=json.loads(file(RUNNER,spec["design_path"]))["trial_policy"]
    assert menu["kd_configs"][3]=={"T":2,"kd":.5} and menu["relation_configs"][0]=={"lambda":.025,"scale":1}
    sources={}
    selected=json.loads(payload("wikitext2.selected.json"))
    for lane in ("train","dev"):
        records=[json.loads(line) for line in payload("wikitext2."+lane+".jsonl").splitlines()]
        assert [r["document_id"] for r in records]==selected[lane]
        assert all(r["split"]==("train" if lane=="train" else "validation") for r in records)
        sources[lane]={r["document_id"]:tok.encode(unicodedata.normalize("NFC",r["text"].replace("\r\n","\n").replace("\r","\n")),add_special_tokens=False).ids for r in records}
    counts={doc:len(ids)-1 for doc,ids in sources["dev"].items()}
    owners=[(doc,k) for doc,n in counts.items() for k in range(1,n+1)]
    assert len(owners)==129276 and len(counts)==32
    train=sources["train"];plans={}
    for seed in (104729,104759):
        serial=[];order=sorted(train);key=int(digest([spec["study_id"],seed,"batch-order",0])[:16],16)
        random.Random(key).shuffle(order);owned=0;batch=[];batch_counts=[]
        for doc in order:
            for start,end,first in windows(train[doc]):
                batch.append({"epoch":0,"document_id":doc,"start":start,"end":end,"first_owned":first,"input_token_ids_sha256":digest(train[doc][start:end])})
                if len(batch)==4:
                    n=sum(row["end"]-row["first_owned"] for row in batch)
                    owned+=n;serial.append(batch);batch_counts.append(n);batch=[]
                if owned>=32768:break
            if owned>=32768:break
        plans[str(seed)]={"tape_sha256":digest(serial),"training_targets":owned,"logical_updates":len(serial),"per_update_targets":batch_counts}
        if relation_support:
            metadata = [relation_metadata(batch,train) for batch in serial]
            plans[str(seed)] = {"key_pair_tape_sha256":digest(metadata),"updates":len(metadata),
                                "pair_occurrences":sum(len(v["pairs"]) for v in metadata),
                                "short_steps":[i+1 for i,v in enumerate(metadata) if len(v["keys"])<4]}
    if relation_support:
        return plans
    base=laptop/"language-c01/trial";rows=[];ordinary_absent=[];identities={}
    for seed in (104729,104759):
        key=str(seed);q=base/f"trial__development__dense_fidelity_r1__s0__{seed}"
        rec=json.loads((q/"receipt.json").read_bytes());identity=json.loads((q/"setup.json").read_bytes())["identity"];dv=rec["development"]
        assert rec["status"]=="complete" and rec["applied_updates"]==rec["steps"]==plans[key]["logical_updates"]==127
        assert rec["schedule_sha256"]==plans[key]["tape_sha256"] and rec["owned_train_tokens"]==plans[key]["training_targets"]
        assert digest(owners)==dv["owned_key_sha256"]==identity["development_ownership_sha256"]
        assert {r["id"]:r["owned_targets"] for r in dv["documents"]}==counts
        import math
        nll=math.fsum(r["nll_sum"] for r in dv["documents"])/sum(counts.values())
        assert abs(nll-dv["mean_nll"])<3e-12 and abs(math.exp(nll)/dv["perplexity"]-1)<1e-11
        identities[key]=identity["initialization_sha256"]
        rows.append({"family":rec["trial"]["family"],"seed":seed,"device":identity["gpu"],"NLL":nll,"PPL":math.exp(nll),"active_wall_s":rec["active_wall_s"],"receipt":h((q/"receipt.json").read_bytes()),"setup":h((q/"setup.json").read_bytes()),"teacher_tensor":identity["teacher_tensor_sha256"]})
        if not (base/f"trial__development__ordinary_kd__s3__{seed}"/"receipt.json").exists():ordinary_absent.append(seed)
    cal=laptop/"language-calibration/training-only-calibration.json";caldata=json.loads(cal.read_bytes())
    return {"experiment_id":manifest["experiment_id"],"runner":RUNNER,"input_ref":INPUT,"verified_zip":h(compressed),"all_members_compared":len(data),"heldout_test_read":False,
            "teacher":manifest["teacher"],"tokenizer_sha256":tokenhash,"teacher_fp16_state_sha256":rows[0]["teacher_tensor"],"w2_train_payload":h(payload("wikitext2.train.jsonl")),"w2_dev_payload":h(payload("wikitext2.dev.jsonl")),
            "release_hash":h(payload("language-manifest.json")),"registered_model_inits":identities,"dev_document_token_counts":counts,"development_owners_sha256":digest(owners),"development_targets":len(owners),"schedules":plans,"laptop_native_training":rows,"laptop_ordinary_slot3_absent":ordinary_absent,
            "laptop_calibration":{"receipt_sha256":h(cal.read_bytes()),**{k:caldata[k] for k in ["actual_valid_tokens","update_wall_s","update_owned_tokens_per_s","peak_device_allocated_bytes"]}}}
if __name__=="__main__":print(json.dumps(study(Path(sys.argv[1]),Path(sys.argv[2]),'--relation-tape' in sys.argv[3:]),indent=2))
