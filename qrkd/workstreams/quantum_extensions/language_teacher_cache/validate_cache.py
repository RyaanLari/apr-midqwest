"""Adversarial but valid train-only requests and payload corruption. No model scoring or student updates."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json

import psutil
import torch
from transformers import GPT2LMHeadModel
from bench import CANONICAL, P, DEVICE, rows, tensors, request, write
from cache import Binding, get, key, put


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    psutil.Process().cpu_affinity([2])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    modelpath,bs,_=rows(CANONICAL)
    model=GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,use_safetensors=True,
                                         torch_dtype=torch.float32,attn_implementation="sdpa").requires_grad_(False).eval()
    bind=Binding(model,P["teacher"])
    base=request(bind,bs[0])
    first,_=get(a.run,base)
    assert base["teacher"]["loaded_state"]==json.loads((a.run/"result.json").read_bytes())["binding"]["loaded_state"]
    src=base["train_source"]
    rr,ids,attn,owned,pos=tensors(bs[0])
    flip_ids=ids.clone()
    flip_ids[0,4]=(flip_ids[0,4]+1)%50257
    flip_attn=attn.clone()
    flip_attn[1,1]=False
    flip_owned=owned.clone()
    flip_owned[0,3]=False
    longer_ids=torch.nn.functional.pad(ids,(0,3),value=50256)
    padded_attn=torch.nn.functional.pad(attn,(0,3),value=False)
    padded_owned=torch.nn.functional.pad(owned,(0,3),value=False)
    inputs={
        "in_vocabulary_substitution":bind.request(src,rr,flip_ids,attn,owned,pos,50256),
        "causal_attention_mask_bit":bind.request(src,rr,ids,flip_attn,owned,pos,50256),
        "owned_mask_bit":bind.request(src,rr,ids,attn,flip_owned,pos,50256),
        "shifted_position_ids":bind.request(src,rr,ids,attn,owned,pos+1,50256),
        "extra_right_padding":bind.request(src,rr,longer_ids,padded_attn,padded_owned,torch.arange(pos.numel()+3)[None,:],50256),
        "changed_row_order":request(bind,bs[0][::-1]), "split_microbatch":request(bind,bs[0][:2])
    }
    rejected=[]
    for name,req in inputs.items():
        try: get(a.run,req)
        except FileNotFoundError: rejected.append(name)
        else: raise AssertionError(name)
    before_backend = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = not before_backend
    try: bind.check()
    except ValueError: rejected.append("real_backend_flag_change")
    else: raise AssertionError("Changed CPU backend accepted")
    finally: torch.backends.mkldnn.enabled = before_backend
    cfg=model.config
    cfg.attn_pdrop+=.01
    try: bind.check()
    except ValueError: rejected.append("changed_model_configuration")
    else: raise AssertionError("Modified config accepted")
    cfg.attn_pdrop-=.01
    with torch.no_grad():
        next(model.parameters()).reshape(-1)[0].add_(.01)
    rebound=Binding(model,P["teacher"])
    assert rebound.state!=bind.state and key(request(rebound,bs[0]))!=key(base)
    rejected.append("fresh_binding_changed_state_hash")
    with TemporaryDirectory(dir=a.out.parent) as folder:
        entry=put(folder,base,first)
        with entry.open("r+b") as f:
            f.seek(-1,2)
            b=f.read(1)
            f.seek(-1,2)
            f.write(bytes([b[0]^1]))
        try: get(folder,base)
        except ValueError: rejected.append("serialized_payload_flip")
        else: raise AssertionError("Modified payload accepted")
    write(a.out,{"rejected":rejected,"unchanged_source_binding_reads":1,"peak_temporary_hidden_bytes":first.numel()*4+2048})


if __name__=="__main__":
    main()
