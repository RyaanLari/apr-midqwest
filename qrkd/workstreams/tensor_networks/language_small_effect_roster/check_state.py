"""Disposable, model-forward-free negative controls for fresh pairing and resume hashes."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["OMP_NUM_THREADS"]="1"
import torch
from paired_state import attest,check_fresh_pair,check_restored
from roster import HERE,dump_new


def sha_actor(model):
    sh=sha256()
    for n,t in sorted(model.state_dict().items()):
        a=t.detach().contiguous().numpy();sh.update(f"{n};{a.dtype.str};{a.shape}\n".encode());sh.update(a.tobytes())
    return sh.hexdigest()


class ScalerFixture:
    def __init__(self):self.value={"scale":65536.,"growth_interval":2000,"_growth_tracker":0}
    def state_dict(self):return dict(self.value)


def actor():
    return torch.nn.Linear(3,2)


def reject(fn):
    try:fn()
    except ValueError:return True
    raise AssertionError("Expected restoration mismatch")


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(47)
    a=actor(); b=actor(); b.load_state_dict(a.state_dict())
    oa=torch.optim.AdamW(a.parameters(),lr=.00005); ob=torch.optim.AdamW(b.parameters(),lr=.00005)
    scale=ScalerFixture();rcpu=torch.get_rng_state().clone()
    rcuda=torch.tensor([1,3,4,6],dtype=torch.uint8) # inert simulated payload, never a CUDA call
    manifest=lambda m,o:attest(m,o,scale,rcpu,rcuda,sha_actor)
    fresh=manifest(a,oa); assert check_fresh_pair(fresh,manifest(b,ob))
    assert torch.equal(torch.get_rng_state(),rcpu)
    # Set two synthetic Adam slots directly. There is no optimizer step, backward, forward or parameter update.
    for j,p in enumerate(a.parameters(),1):
        oa.state[p]={"step":torch.tensor(7.),"exp_avg":torch.full_like(p,0.03125*j),"exp_avg_sq":torch.full_like(p,0.0078125*j)}
    ob.load_state_dict(deepcopy(oa.state_dict()))
    observed=manifest(a,oa); assert check_restored(manifest(b,ob),observed)
    neg={"nonempty_is_not_fresh":reject(lambda:check_fresh_pair(observed,observed))}
    for name in ("model_sha256","optimizer_sha256","amp_sha256","cpu_rng_sha256","cuda_rng_sha256"):
        neg[name]=reject(lambda:check_restored(dict(observed,**{name:"0"*64}),observed))
    p0=tuple(b.parameters())[0];ob.state[p0]["exp_avg"][0,0]+=1
    neg["changed_real_slot_tensor"]=reject(lambda:check_restored(manifest(b,ob),observed))
    swapped=torch.optim.AdamW(list(b.parameters())[::-1],lr=.00005)
    neg["misbound_optimizer_order"]=reject(lambda:manifest(b,swapped))
    assert not torch.cuda.is_initialized()
    result={"fresh_actor_equal":True,"synthetic_checkpoint_restored_exactly":True,"negative_controls":neg,
            "verified_empty_slots":fresh["optimizer_slots"],"verified_synthetic_restored_slots":observed["optimizer_slots"],
            "real_student_models":0,"model_forwards":0,"optimizer_steps":0,"synthetic_cuda_state_bytes_only":True}
    if len(sys.argv)>1:dump_new(Path(sys.argv[1]),result)
    print(json.dumps(result))


if __name__=="__main__":main()
