"""Compare a pinned GPT-2 packed adapter with direct raw-prefix model calls."""
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
from transformers import GPT2LMHeadModel

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
root = Path(sys.argv[1])
precision = sys.argv[2] if len(sys.argv) > 2 else "fp32"
if precision == "fp64":
    ref = "0901a483e211a3ffc7b841745e7df0a00373510f"
    dtype, tol = torch.float64, 1e-9
elif precision == "fp32":
    ref = "87f335fdf0c7d951bf3e7720d86e49ba484d5c98"
    dtype, tol = torch.float32, 2e-4
else:
    raise ValueError("Choose fp32 or fp64")
store = root / "artifacts/spec002-gpt2-checkpoint-20261122T050508Z"
checkpoint = store / "model/model.safetensors"
with checkpoint.open("rb") as handle:
    sha = hashlib.file_digest(handle, "sha256").hexdigest()
assert sha == "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
pkg = types.ModuleType("reviewlm")
pkg.__path__ = []
sys.modules[pkg.__name__] = pkg
for name in ("language_eval", "language_model_eval"):
    blob = subprocess.check_output(["git","show",ref + ":src/qrkd/" + name + ".py"])
    mod = types.ModuleType(pkg.__name__ + "." + name)
    sys.modules[mod.__name__] = mod
    exec(compile(blob,name+".py","exec"),mod.__dict__)
    setattr(pkg,name,mod)
le, adapter = pkg.language_eval, pkg.language_model_eval
model = GPT2LMHeadModel.from_pretrained(store / "model", local_files_only=True, attn_implementation="eager", torch_dtype=dtype).eval()
docs = {"a": [50256,14,50256,6000,2], "b": [140,900,13], "c": [50256]}
corpus = le.audit_corpus("fixed-review-ids","1",[le.SourceDocument(k,k,"validation",k) for k in docs])
tokenizer = le.TokenizerIdentity("GPT-2","607a30d783dfa663caf39e06633721c8d4cfcd7e",50257,
                                 (("tokenizer.json",hashlib.sha256((store/"model/tokenizer.json").read_bytes()).hexdigest()),),
                                 eos_id=50256, pad_id=50256)
plan = le.make_plan(corpus,"validation",tokenizer,docs,context_tokens=3,stride=2,row_tokens=11)
assert len(plan.rows) == 1
row = plan.rows[0]
# These prefixes and offsets are independent of the subject's packed metadata.
windows = [docs["a"][:3], docs["a"][2:], docs["b"]]
expected_targets = [("a",1),("a",2),("a",3),("a",4),("b",1),("b",2)]
assert tuple(expected_targets) == plan.expected_targets

with torch.inference_mode():
    rows = []
    for window in windows:
        for i in range(1,len(window)+1):
            raw = torch.tensor([window[:i]],dtype=torch.long)
            rows.append(model(input_ids=raw,use_cache=False).logits[0,-1])
    expected = torch.stack(rows)
    packed = adapter.row_logits(model,row,execution="packed")
    segmented = adapter.row_logits(model,row,execution="segmented")
    active = len(rows)
    errors = {k: float((x[:active]-expected).abs().max()) for k,x in (("packed",packed),("segmented",segmented))}
    assert all(x < tol for x in errors.values())
    assert torch.count_nonzero(packed[active:]) == torch.count_nonzero(segmented[active:]) == 0
    nll = []
    for offset in (0,3,6):
        for q in (offset,offset+1):
            logits = expected[q].double()
            target = windows[offset//3][q-offset+1]
            nll.append(float(torch.logsumexp(logits,0)-logits[target]))
    mean_nll = math.fsum(nll) / 6
    checked = adapter.score_plan(model,plan,execution="packed")
    assert checked.valid_tokens == 6 and abs(mean_nll - checked.mean_nll) < tol
    mutated_ids = list(row.input_ids)
    mutated_ids[:6] = [77, 81, 21, 77, 81, 21]
    mutated_ids[8] = 1001
    mutated_ids[9:] = [0,0]
    changed = adapter.row_logits(model,replace(row,input_ids=tuple(mutated_ids)),execution="packed")
    unaffected = float((changed[6:8]-packed[6:8]).abs().max())
    own_response = float((changed[8]-packed[8]).abs().max())
    assert unaffected < tol and own_response > 1e-3
    public_contiguous = model(input_ids=torch.tensor([row.input_ids]),use_cache=False).logits[0]
    cross_error = float((public_contiguous[6:8]-expected[6:8]).abs().max())
    assert cross_error > 1e-3
print(json.dumps({"adapter_commit":ref, "checkpoint_sha256":sha, "comparison":"stock eager HF isolated prefix vs packed/segmented",
                  "raw_public_forward_calls":len(rows), "active_vocabulary_logits":expected.numel(),
                  "dtype":str(expected.dtype),"max_abs_vs_prefix":errors,"valid_tokens":checked.valid_tokens,
                  "direct_mean_nll":mean_nll,"packed_mean_nll":checked.mean_nll,"direct_ppl":math.exp(mean_nll),
                  "cross_segment_future_and_pad_invariance":unaffected,"changed_token_own_logit_gap":own_response,
                  "incorrect_global_attention_and_positions_logit_gap":cross_error},indent=2))
