"""CPU/GPU trainer receipt checks without random draws or model execution."""
from hashlib import sha256
import json


def check(value,message):
    if not value:raise ValueError(message)


def h(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def raw(t):
    return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def packed_tree(tree):
    """Bind Torch tensors by shape, dtype and raw bytes including nonzero moments. JSON order is canonical."""
    import torch
    if isinstance(tree,torch.Tensor):
        return {"shape":list(tree.shape),"dtype":str(tree.dtype),"sha256":raw(tree)}
    if isinstance(tree,dict):
        return {str(k):packed_tree(v) for k,v in tree.items()}
    if isinstance(tree,(tuple,list)):
        return [packed_tree(v) for v in tree]
    return tree


def attest(student,optimizer,scaler,cpu_rng,cuda_rng,model_digest):
    import torch
    named=list(student.named_parameters())
    ids=[p for group in optimizer.param_groups for p in group["params"]]
    check(len(named)==len(ids) and all(p is q for (_,p),q in zip(named,ids)), "Optimizer not bound to native model parameter order")
    check(cpu_rng.dtype==torch.uint8 and (cuda_rng is None or cuda_rng.dtype==torch.uint8), "Bad generator snapshot")
    state=optimizer.state_dict()
    return {"model_sha256":model_digest(student),"optimizer_sha256":h(packed_tree(state)),"optimizer_slots":len(state["state"]),
            "amp_sha256":h(packed_tree(scaler.state_dict())),"cpu_rng_sha256":raw(cpu_rng),"cuda_rng_sha256":raw(cuda_rng) if cuda_rng is not None else None}


def check_fresh_pair(left,right):
    check(left==right and left["optimizer_slots"]==0, "Paired fresh model, RNG, optimizer or scaler differs")
    return h(left)


def check_restored(current,expected):
    check(current==expected, "Restored actor, named optimizer, AMP or stochastic generator differs from saved state")
    return h(current)
