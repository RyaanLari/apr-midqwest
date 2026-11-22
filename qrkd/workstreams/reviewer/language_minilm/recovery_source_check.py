"""Independent CPU checkpoint/AMP recovery tests for the sealed MiniLM runner source."""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import types

import torch


def load(remote, filename):
    package = "workstreams/experiments/language_minilm_recovery/"
    raw = subprocess.check_output(["git","show",f"{remote}:{package}{filename}.py"])
    module=types.ModuleType(filename)
    module.__file__=f"{remote}/{package}{filename}.py"
    sys.modules[filename]=module
    exec(compile(raw,module.__file__,"exec"),module.__dict__)
    return module,hashlib.sha256(raw).hexdigest()


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up=torch.nn.Linear(3,5)
        self.readout=torch.nn.Linear(5,2)
        object.__setattr__(self,"transformer",types.SimpleNamespace(h=[types.SimpleNamespace(attn=types.SimpleNamespace(c_attn=self.readout))]))
    def forward(self,v):
        return self.readout(torch.tanh(self.up(v)))


def statebytes(model):
    h=hashlib.sha256()
    for name,v in model.state_dict().items():
        h.update(name.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def taps(s,t):
    yield {"student":s.readout.weight,"teacher":t.readout.weight.detach()}


@contextmanager
def semantics(*unused):
    yield [True]


def training(teacher,student,opt,scaler,windows,pad,spec,losses,trial,mode):
    opt.zero_grad(set_to_none=True)
    x=torch.randn(5,3)
    value=(student(x)-teacher(x).detach()).square().mean()
    scaler.scale(value).backward()
    if training.fault in ("overflow","mutate_skip"):
        student.up.bias.grad[0]=float("inf")
    if training.fault=="mutate_skip":
        with torch.no_grad():
            student.readout.weight[0,0].add_(.125)
    old=scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    out={"optimizer_applied":scaler.get_scale()>=old,"scale_before":old,"scale_after":scaler.get_scale(),
         "valid_targets":len(x),"relation":{"raw_losses":{"relation":value.item()}},"objective":value.item()}
    if training.fault=="fake_skip":
        out["optimizer_applied"]=False
    return out


def serialize(model,opt,scaler):
    buf=io.BytesIO()
    torch.save({"m":model.state_dict(),"o":opt.state_dict(),"amp":scaler.state_dict(),"rng":torch.get_rng_state()},buf)
    return buf.getvalue()


def restore(blob):
    s=torch.load(io.BytesIO(blob),map_location="cpu",weights_only=True)
    model=Toy()
    opt=torch.optim.AdamW(model.parameters(),lr=.003,foreach=False)
    scaler=torch.amp.GradScaler("cpu",init_scale=65536.)
    model.load_state_dict(s["m"])
    opt.load_state_dict(s["o"])
    scaler.load_state_dict(s["amp"])
    torch.set_rng_state(s["rng"])
    return model,opt,scaler


def main(ref):
    obs,hash_obs=load(ref,"amp_observer")
    rec,hash_rec=load(ref,"recover")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(86221)
    teacher=Toy().requires_grad_(False)
    model=Toy()
    opt=torch.optim.AdamW(model.parameters(),lr=.003,foreach=False)
    scaler=torch.amp.GradScaler("cpu",init_scale=65536.)
    native=types.SimpleNamespace(train_update=training)
    adapter=types.SimpleNamespace(tap=taps,patch_semantics=semantics)
    base=types.SimpleNamespace(torch=torch,model_digest=statebytes)
    pairs=[types.SimpleNamespace(owned=5)]
    spec={"native_training":{"language":{}},"losses":{}}
    def act(trip,step,fault=None,wrapped=True):
        training.fault=fault
        if wrapped:
            return obs.monitored_native(base,native,adapter,None,teacher,*trip,pairs,0,spec,None,step)
        return training(teacher,*trip,pairs,0,{}, {},None,None)
    trip=(model,opt,scaler)
    for k in range(1,33):
        act(trip,k,wrapped=False)
    saved32=serialize(*trip)
    historical=[act(trip,k,wrapped=False) for k in range(33,46)]
    expected=(statebytes(model),obs.optimizer_sha(torch,opt),scaler.state_dict(),torch.get_rng_state().clone())
    recovered=restore(saved32)
    # Independent reference state at 45 exists in this fixture. It did not exist in the original GPU archive.
    for i,old in enumerate(historical,33):
        new,signal=act(recovered,i)
        assert obs.scientific(new)==old and signal["outcome"]=="applied"
    rm,ro,rs=recovered
    assert statebytes(rm)==expected[0] and obs.optimizer_sha(torch,ro)==expected[1]
    assert rs.state_dict()==expected[2] and torch.equal(torch.get_rng_state(),expected[3])
    snap45=serialize(*recovered)
    skipped,trace=act(recovered,46,"overflow")
    assert trace["outcome"]=="amp_skip" and trace["optimizer_step_calls"]==0
    assert trace["adam_step_counters_before"]==trace["adam_step_counters_after"]==[45]*4
    assert trace["scaled_qkv_gradient_finite"] and trace["scaled_inf_parameters"]==["up.bias"]
    assert trace["model_sha256_before"]==trace["model_sha256_after"]
    assert trace["adam_state_sha256_before"]==trace["adam_state_sha256_after"]
    assert trace["rng_restored_after_verified_skip"] and rs.get_scale()==32768.
    after_skip=serialize(*recovered)
    tried=restore(after_skip)
    value,successful=act(tried,46)
    assert successful["optimizer_step_calls"]==1 and successful["adam_step_counters_after"]==[46]*4
    expected_state=(statebytes(tried[0]),obs.optimizer_sha(torch,tried[1]),tried[2].state_dict(),torch.get_rng_state().clone())
    direct=restore(snap45)
    original_rng=torch.get_rng_state().clone()
    act(direct,46,"overflow",wrapped=False)
    torch.set_rng_state(original_rng)
    reference=act(direct,46,wrapped=False)
    assert obs.scientific(value)==reference
    assert statebytes(direct[0])==expected_state[0] and obs.optimizer_sha(torch,direct[1])==expected_state[1]
    assert direct[2].state_dict()==expected_state[2] and torch.equal(torch.get_rng_state(),expected_state[3])
    refusals=[]
    for bad in ("mutate_skip","fake_skip"):
        victim=restore(snap45)
        try:
            act(victim,46,bad)
        except ValueError:
            refusals.append(bad)
        else:
            raise AssertionError(f"false success for {bad}")
    assert obs.scientific({"objective":0.5,"gpu_memory":{},"synchronized_complete_step_wall_s":1.})=={"objective":.5}
    ops=[]
    for i in range(13):
        ops.append({"use":"reconstruct_recorded_prefix","native_physical_presentation_targets":3358 if i==0 else 0,
                    "diagnostic":{"outcome":"applied"}})
    ops.append({"use":"advance_retained_tape","native_physical_presentation_targets":256,"diagnostic":{"outcome":"amp_skip"}})
    for i in range(82):
        ops.append({"use":"advance_retained_tape","native_physical_presentation_targets":21253 if i==0 else 0,
                    "diagnostic":{"outcome":"applied"}})
    totals=rec.totals(ops)
    assert totals["physical_fit_target_presentations_total"]==36846 and totals["physical_fit_attempts_total"]==142
    assert totals["physical_optimizer_applications_total"]==140 and totals["new_retained_updates"]==82
    assert not torch.cuda.is_initialized()
    return {"source_ref":ref,"sources_sha256":{"recover.py":hash_rec,"amp_observer.py":hash_obs},
            "torch":torch.__version__,"device":"CPU synthetic","trained_scientific_students":0,
            "replayed_toy_prefix_steps":13,"exact_model_moments_rng_and_scaler_at_45":True,
            "overflow_parameter":"up.bias, outside the selected QKV witness","AMP_before":65536,"AMP_after_skip":32768,
            "resumed_state_match_to_uninstrumented_baseline":True,"adversarial_refusals":refusals,
            "one_skip_projected_physical_accounting":totals}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("producer_git_ref")
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.write_bytes((json.dumps(main(args.producer_git_ref),indent=2)+"\n").encode())
