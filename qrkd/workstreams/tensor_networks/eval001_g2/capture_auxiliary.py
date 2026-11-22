"""Retain full auxiliary logits by a lossless bytewise delta against archived packed outputs."""
import argparse
from pathlib import Path
from dataclasses import replace
import zipfile
import io
import time

import run as original
import numpy as np
import torch
import transformers


def retain(path,value,base,expected):
    assert original.sha(value.tobytes())==expected
    word=np.uint64 if value.dtype==np.float64 else np.uint32
    delta=np.bitwise_xor(value.view(word),base.view(word))
    # Integer XOR preserves every sign, mantissa and padding bit.
    with zipfile.ZipFile(path,"x",zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        buffer=io.BytesIO()
        np.save(buffer,delta,allow_pickle=False)
        archive.writestr("xor.npy",buffer.getvalue())
    with np.load(path,allow_pickle=False) as archive:
        recovered=np.bitwise_xor(base.view(word),archive["xor"]).view(value.dtype)
    assert original.sha(recovered.tobytes())==expected


def capture(canonical,raw,precision):
    ts=time.perf_counter()
    good=precision=="fp64"
    module=original.language_model_eval if good else original.historical_fp32()[0]
    modelpath=canonical/"artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model"
    original.bind(modelpath/"model.safetensors",original.WEIGHT)
    model=transformers.GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,use_safetensors=True,
                 torch_dtype=torch.float64 if good else torch.float32,attn_implementation="eager").eval()
    out=raw/"auxiliary"/precision
    out.mkdir(parents=True,exist_ok=False)
    roots=raw/precision
    records=[]
    with torch.inference_mode():
        for lane in ("train","dev"):
            info=original.read(roots/(lane+".json"))
            rows=[]
            for doc in info["rows"]:
                rows.append(original.le.PackedRow(tuple(doc["input_ids"]),tuple(doc["segment_ids"]),
                     tuple(doc["position_ids"]),tuple(tuple(k) if k is not None else None for k in doc["target_keys"])))
            mut=info["mutations"]
            cross,pad=mut["packed_row"],mut["padding_row"]
            for mode,refrow,ids in (("neighbor",cross,"neighbor"),("future",cross,"future"),("pads",pad,"padding"),
                                    ("wrong",cross,None),("wrong_neighbor",cross,"neighbor")):
                row=rows[refrow]
                if ids is not None:
                    row=replace(row,input_ids=tuple(mut["mutated_input_ids"][ids]))
                if mode.startswith("wrong"):
                    logits=model(torch.tensor([row.input_ids]),attention_mask=torch.tensor([[s is not None for s in row.segment_ids]]).long(),
                                 position_ids=torch.tensor([row.position_ids]),use_cache=False,return_dict=True).logits[0]
                else:
                    logits=module.row_logits(model,row,execution="packed")
                basefile=roots/f"{lane}.row{refrow}.packed.npy"
                extra=out/f"{lane}.{mode}.npz"
                h=mut["perturbation_tensor_sha256"][mode]
                retain(extra,logits.numpy(),np.load(basefile,allow_pickle=False),h)
                records.append({"base":basefile.name,"delta":extra.name,"tensor_sha256":h})
            for rec in info["rows"]:
                i=rec["row"]
                basefile=roots/f"{lane}.row{i}.segmented.npy"
                base=np.load(basefile,allow_pickle=False)
                independent=np.zeros_like(base)
                for span in rec["independent_spans"]:
                    pos=span["positions"]
                    ids=rows[i].input_ids[pos[0]:pos[-1]+1]
                    independent[pos]=model(torch.tensor([ids]),use_cache=False,return_dict=True).logits[0].numpy()
                extra=out/f"{lane}.row{i}.stock.npz"
                h=rec["independent_stock_full_logits_sha256"]
                retain(extra,independent,base,h)
                records.append({"base":basefile.name,"delta":extra.name,"tensor_sha256":h})
    original.write(out/"inventory.json",{"precision":precision,"arrays":records,"wall_seconds":time.perf_counter()-ts,
           "restore":"Load corresponding ../.. / precision / base and xor.npy; bitwise-XOR using uint64 for fp64, uint32 for fp32, then reinterpret original dtype."})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("canonical",type=Path)
    p.add_argument("raw",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for dtype in ("fp64","fp32"):
        capture(a.canonical,a.raw,dtype)
        print("complete auxiliary trace",dtype,flush=True)
