"""Attest an already restored warm-suffix actor. No mutation, fit, scoring or device launch."""
from hashlib import sha256
import json
from pathlib import Path

import torch

ARCHIVE="d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614"
MODEL="d96ffdae1e4da1803ec30c8a179c94cc31029419b05793408224056426b21e20"
EXECUTION="fb889aae0f6254fdfcded77909b013009bca00ba83c53bf5aa3c523b0f7c5dff"
CPU_RNG="b408c93d5b9120c78ccc45f076a68d06c7067e33c79a5dcdec8159a50e62ff6a"
CUDA_RNG="c74802ca61ae67548d698bb2bf9ecacb52d8eeca38ba320d88f8ea3e279b7753"


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def primitive_sha(obj):
    raw=json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
    return sha256(raw).hexdigest()


def file_sha(path):
    h=sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda:handle.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def raw_tensor(x,digest=None):
    """Copy small contiguous chunks, including CUDA-placed restored moments, to the hash on CPU."""
    result=digest if digest is not None else sha256()
    view=x.detach().reshape(-1)
    for i in range(0,view.numel(),262144):
        a=view[i:i+262144].to(device="cpu").contiguous().numpy()
        result.update(memoryview(a).cast("B"))
    return result.hexdigest() if digest is None else None


def student_sha(values):
    h=sha256()
    for name,v in sorted(values.items()):
        dtype=v.detach().reshape(-1)[:0].cpu().numpy().dtype.str
        h.update(f"{name};{dtype};{tuple(v.shape)}\n".encode())
        raw_tensor(v,h)
    return h.hexdigest()


def optimizer_receipt(named,opt):
    group,=opt["param_groups"]
    ids=group["params"]
    check(len(ids)==len(named)==len(opt["state"]) and len(set(ids))==len(ids),"Mismatched optimizer slot set.")
    mapping=[]
    for (name,parameter),key in zip(named,ids,strict=True):
        slot=opt["state"][key]
        check(set(slot)=={"exp_avg","exp_avg_sq","step"},"Incomplete or altered AdamW slot fields.")
        check(slot["step"].numel()==1 and torch.isfinite(slot["step"]).all() and slot["step"].item()==127,
              "Every real optimizer counter must be 127.")
        item={"name":name,"shape":list(parameter.shape),"counter":127}
        for field in ("step","exp_avg","exp_avg_sq"):
            val=slot[field]
            if field!="step":
                check(val.shape==parameter.shape and val.dtype==parameter.dtype,"Wrong AdamW moment shape/dtype.")
            item[field]={"dtype":str(val.dtype),"shape":list(val.shape),"sha256":raw_tensor(val)}
        mapping.append(item)
    return {"group_sha256":primitive_sha(group),"slots_sha256":primitive_sha(mapping),
            "first_moments_sha256":primitive_sha([(v["name"],v["exp_avg"]) for v in mapping]),
            "second_moments_sha256":primitive_sha([(v["name"],v["exp_avg_sq"]) for v in mapping]),
            "counters_sha256":primitive_sha([(v["name"],v["step"]) for v in mapping]),"slot_count":len(mapping)}


def compare(saved,student,optimizer,scaler,cpu_rng,cuda_rng):
    named=tuple(student.named_parameters())
    live_group,=optimizer.param_groups
    check(len(named)==len(live_group["params"]) and all(p is q for (_,p),q in zip(named,live_group["params"])),
          "Optimizer slots are not bound to the actual ordered student parameters.")
    check(all(p.grad is None for _,p in named),"A gradient was present before the branch's first update.")
    student_hash=student_sha(student.state_dict())
    check(student_hash==student_sha(saved["student"]),"Live student differs from neutral archive.")
    archived=optimizer_receipt(named,saved["optimizer"])
    actual=optimizer_receipt(named,optimizer.state_dict())
    check(archived==actual,"Restored optimizer hyperparameters, moments, counters or order differ.")
    amp=primitive_sha(scaler.state_dict())
    check(scaler.is_enabled() and amp==primitive_sha(saved["amp"]),"Changed or disabled mixed-precision scaler.")
    check(cpu_rng.dtype==cuda_rng.dtype==torch.uint8 and
          [raw_tensor(cpu_rng),raw_tensor(cuda_rng)]==[raw_tensor(saved["cpu_rng"]),raw_tensor(saved["cuda_rng"])],
          "Restored CPU/CUDA RNG diverges from the stored generators.")
    return {"student_tensor_sha256":student_hash,"optimizer":actual,"amp_sha256":amp,
            "cpu_rng_sha256":raw_tensor(cpu_rng),"cuda_rng_sha256":raw_tensor(cuda_rng)}


def verify_initial_state(checkpoint_path,student,optimizer,scaler,cpu_rng,cuda_rng):
    """Call after loading all five components and immediately before first suffix update for each branch.

    Supply actual torch.get_rng_state() and torch.cuda.get_rng_state(active_device) captured by
    the authorized trainer immediately before this call. The function itself launches no models,
    draws no random numbers and never constructs or steps an optimizer.
    """
    path=Path(checkpoint_path)
    check(path.stat().st_size==364172123 and file_sha(path)==ARCHIVE,"Incorrect historical ordinary checkpoint bytes.")
    data=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    identity=data["identity"];trial=identity["trial"]
    check((identity["execution"],identity["arm"],trial["family"],trial["slot"],trial["seed"],trial["temperature"],
           trial["beta"],trial["relation_coefficient"],trial["scale"],data["step"],data["owned"])==
          (EXECUTION,"ordinary_kd","ordinary_kd",3,209837,2,.5,0,1,127,32976),"Wrong frozen ordinary predecessor.")
    check(student.training and len(tuple(student.parameters()))==76 and sum(p.numel() for p in student.parameters())==30339456
          and student.lm_head.weight is student.transformer.wte.weight,"Incorrect student architecture, mode or tying.")
    result=compare(data,student,optimizer,scaler,cpu_rng,cuda_rng)
    check((result["student_tensor_sha256"],result["cpu_rng_sha256"],result["cuda_rng_sha256"])==
          (MODEL,CPU_RNG,CUDA_RNG),"Real warm model/RNG disagree with independently verified fitting probe.")
    group,=data["optimizer"]["param_groups"]
    check((group["lr"],group["weight_decay"],tuple(group["betas"]),group["eps"],data["amp"]["scale"])==
          (.00005,.01,(.9,.999),1e-8,65536.),"Changed original AdamW or AMP settings.")
    result.update(source_checkpoint_sha256=ARCHIVE,source_step=127,source_owned_targets=32976)
    result["restore_sha256"]=primitive_sha(result)
    return result
