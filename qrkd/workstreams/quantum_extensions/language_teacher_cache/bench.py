"""Run only the train-only, two-batch parity and timing protocol."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import psutil
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from cache import Binding, array_info, encoded, get, key, put, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT),str(ROOT / "src")]
from scripts.run_language_distillation import verified_sources
from qrkd import dense, language_training as lt
from qrkd.cli import sha256

RECIPE = "16c34467eca779302622b8c9ac1b8a2f74ec023c"
P = json.loads(subprocess.check_output(["git","show",RECIPE+":configs/experiments/rep002_language_l1.json"]))
CANONICAL = Path(r"C:\Users\Ryaan\Desktop\qrkd")
LENGTHS = [[31,19,13,9],[17,27,22,12]]
DEVICE = torch.device("cpu")


def write(path, value):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")


def timed(fn):
    s = time.perf_counter()
    result = fn()
    return result,time.perf_counter()-s


def rows(canonical):
    model = canonical/P["teacher"]["relative_model"]
    train,tokenizer,source = verified_sources(model,canonical/P["datasets"]["wikitext2"]["source"],"wikitext2")
    docs = lt.TrainDocuments(train,lambda t:tokenizer.encode(t,add_special_tokens=False).ids)
    assert docs.sha256 == P["datasets"]["wikitext2"]["train_sha256"]
    eligible = []
    for doc in docs.offsets:
        tokens = docs._tokens(doc)
        if len(tokens)>=40:
            eligible.append((doc,tokens))
        if len(eligible)==8:
            break
    batches = []
    receipts = []
    for b,lengths in enumerate(LENGTHS):
        ws = []
        for j,size in enumerate(lengths):
            doc,tok = eligible[4*b+j]
            ws.append(lt.Window(doc,0,0,4 if j==2 else 1,tok[:size]))
        args = tensors(ws)
        receipts.append({"rows":args[0],"ids":array_info(args[1]),"attention":array_info(args[2]),
                         "owned":array_info(args[3]),"positions":array_info(args[4]),
                         "lengths":lengths,"valid":int(args[3].sum())})
        batches.append(ws)
    return model,batches,{"source":source,"fixture_batches":receipts}


def tensors(ws):
    ids,attention,owned = lt.collate(ws,50256,DEVICE)
    position = torch.arange(ids.shape[1],dtype=torch.long)[None,:]
    return [[w.document_id,w.start,w.end,w.first_target] for w in ws],ids,attention,owned,position


def request(binding,ws):
    return binding.request(P["datasets"]["wikitext2"]["train_sha256"],*tensors(ws),50256)


@torch.no_grad()
def teacher_forward(t,ws):
    _,ids,attn,_,_ = tensors(ws)
    return t.transformer(input_ids=ids,attention_mask=attn,use_cache=False,return_dict=True).last_hidden_state


@torch.no_grad()
def targets(t,h,ws):
    _,_,_,owned,_ = tensors(ws)
    selected = h[:,:-1][owned]
    logits = [array_info(t.lm_head(a)) for a in selected.split(16)]
    pos = lt._eligible_positions(ws[0])
    x = h[0,list(pos)]
    pairs = torch.tensor([[0,1],[1,2],[0,1],[2,3]],dtype=torch.long)
    measures = {n:array_info(dense.pair_values(x,pairs,s).values) for n,s in lt.KERNELS.items()}
    measures["rowwise_distances"] = array_info(torch.cdist(x,x))
    differences = torch.nn.functional.normalize(x[:,None]-x[None,:],dim=-1)
    measures["angles"] = array_info(torch.bmm(differences,differences.transpose(1,2)))
    return {"hidden":array_info(h),"owned_full_vocabulary_logits":logits,"relation_targets":measures}


class Reader(torch.nn.Module):
    def __init__(self,folder,binding):
        super().__init__()
        self.folder,self.binding = folder,binding
        self.ws = []
        self.times = []

    def forward(self,input_ids,attention_mask,use_cache,return_dict):
        if use_cache or not return_dict:
            raise ValueError("Unsupported teacher call")
        start = time.perf_counter()
        rows,ids,mask,owned,position = tensors(self.ws)
        if not torch.equal(ids,input_ids) or not torch.equal(mask,attention_mask):
            raise ValueError("Teacher call does not match scheduled context")
        req = self.binding.request(P["datasets"]["wikitext2"]["train_sha256"],rows,input_ids,
                                   attention_mask,owned,position,50256)
        h,readtime = get(self.folder,req)
        self.times.append({"whole_service_s":time.perf_counter()-start,"file_read_s":readtime})
        return SimpleNamespace(last_hidden_state=h)


class CachedTeacher(torch.nn.Module):
    def __init__(self,folder,binding):
        super().__init__()
        self.transformer = Reader(folder,binding)
        self.lm_head = binding.model.lm_head


def tensor_receipt(student,optim):
    gradients,weights,moments = {},{},{}
    norm = 0
    for n,p in student.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise ValueError("Missing or nonfinite student gradient")
        norm += float(p.grad.norm())**2
        gradients[n] = array_info(p.grad)
        weights[n] = array_info(p)
        moments[n] = {k:array_info(v) for k,v in optim.state[p].items()}
    assert norm>0 and all("exp_avg" in v and "exp_avg_sq" in v and "step" in v for v in moments.values())
    return {"gradients":sha(encoded(gradients)),"weights":sha(encoded(weights)),"adam":sha(encoded(moments)),
            "parameter_tensors":len(weights),"grad_norm":norm**.5}


def trajectory(teacher,batches,seed,arm,cached):
    lt.seed_run(seed)
    cfg = lt.TrainConfig(corpus="wikitext2",seed=seed,**P["base_config"],**P["arms"][arm])
    conf = GPT2Config(vocab_size=50257,n_positions=cfg.positions,n_layer=cfg.student_layers,n_head=cfg.student_heads,
                      n_embd=cfg.student_width,use_cache=False,bos_token_id=50256,eos_token_id=50256,
                      resid_pdrop=cfg.dropout,embd_pdrop=cfg.dropout,attn_pdrop=cfg.dropout)
    conf._attn_implementation = "sdpa"
    student = GPT2LMHeadModel(conf).to(DEVICE)
    optimizer = torch.optim.AdamW(student.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cpu",enabled=False)
    result = []
    for k in (0,1,0,1):
        ws = batches[k]
        if cached:
            teacher.transformer.ws = ws
        rec,elapsed = timed(lambda:lt.train_step(teacher,student,optimizer,scaler,ws,cfg,50256))
        assert rec["optimizer_applied"] and rec["valid_targets"]==sum(w.owned for w in ws)
        result.append({"batch":k,"full_update_s":elapsed,"outcome_sha256":sha(encoded(rec)),
                       "valid":rec["valid_targets"],"matched_terms":list(rec["relations"]),
                       "state":tensor_receipt(student,optimizer)})
    return result


def invalidation(folder,binding,ws):
    base = request(binding,ws)
    rejected = []
    for field in ("rows","ids","attention","owned","positions","physical_shape","microbatch_rows","pad_id",
                  "train_source","right_padded","position_policy","teacher"):
        altered = deepcopy(base)
        altered[field] = [altered[field],"changed"]
        try: get(folder,altered)
        except FileNotFoundError: rejected.append(field)
        else: raise AssertionError(field)
    param = next(binding.model.parameters())
    with torch.no_grad():
        before = param.reshape(-1)[0].clone()
        param.reshape(-1)[0].add_(1.)
    try: binding.check()
    except ValueError: rejected.append("real_inplace_weight_update")
    else: raise AssertionError("Stale teacher accepted")
    with torch.no_grad():
        param.reshape(-1)[0].copy_(before)
    binding.model.train()
    try: binding.check()
    except ValueError: rejected.append("real_train_mode")
    else: raise AssertionError("Training teacher accepted")
    binding.model.eval()
    return rejected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=["ids","run"])
    ap.add_argument("--canonical",type=Path,default=CANONICAL)
    ap.add_argument("--output",type=Path,required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    psutil.Process().cpu_affinity([2])
    (mp,bs,meta),source_s = timed(lambda:rows(args.canonical))
    if args.phase=="ids":
        write(args.output,meta)
        return
    assert meta==json.loads((HERE/"identities.json").read_bytes())
    args.output.mkdir(parents=True,exist_ok=False)
    start = datetime.now(timezone.utc).isoformat()
    (teacher,load_s) = timed(lambda:GPT2LMHeadModel.from_pretrained(mp,local_files_only=True,use_safetensors=True,
                                torch_dtype=torch.float32,attn_implementation="sdpa").requires_grad_(False).eval())
    binding,bind_s = timed(lambda:Binding(teacher,P["teacher"]))
    cached = CachedTeacher(args.output,binding).eval()
    receipts = []
    for ws in bs:
        req,req_s = timed(lambda:request(binding,ws))
        h,fwd_s = timed(lambda:teacher_forward(teacher,ws))
        path,put_s = timed(lambda:put(args.output,req,h))
        (restored,disk_s),get_s = timed(lambda:get(args.output,req))
        a,b = targets(teacher,h,ws),targets(teacher,restored,ws)
        assert a==b and torch.equal(h,restored)
        receipts.append({"key":key(req),"target_digests":a,"request_s":req_s,"teacher_forward_s":fwd_s,
                         "put_fsync_s":put_s,"first_get_verified_s":get_s,"first_file_read_s":disk_s,
                         "file":path.name,"bytes":path.stat().st_size,"file_sha256":sha256(path)})
    results = {}
    for seed,arm,modes in ((872101,"kd",("online","cached")),(872113,"full_r2",("cached","online"))):
        runs = {}
        for mode in modes:
            gc.collect()
            runs[mode] = trajectory(cached if mode=="cached" else teacher,bs,seed,arm,mode=="cached")
        for a,b in zip(runs["online"],runs["cached"]):
            assert a["outcome_sha256"]==b["outcome_sha256"] and a["state"]==b["state"],(arm,a,b)
        results[arm] = runs
    assert all(p.grad is None for p in teacher.parameters())
    guards = invalidation(args.output,binding,bs[0])
    write(args.output/"result.json",{"start":start,"end":datetime.now(timezone.utc).isoformat(),
          "code":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
          "source_setup_s":source_s,"teacher_load_s":load_s,"binding_s":bind_s,"binding":binding.identity,
          "captures":receipts,"trajectories":results,"reader_samples":cached.transformer.times,"invalidated":guards,
          "affinity":psutil.Process().cpu_affinity(),"free_disk_bytes_at_end":shutil.disk_usage(args.output).free,
          "peak_working_set_bytes":psutil.Process().memory_info().peak_wset,"heldout_scores":0,
          "serialized_logits":0,"teacher_gradient_tensors":sum(p.grad is not None for p in teacher.parameters())})
    print("Completed exact parity for both paired trajectories",flush=True)


if __name__=="__main__":
    main()
