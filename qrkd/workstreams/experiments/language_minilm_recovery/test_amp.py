"""Check genuine CPU GradScaler apply/skip/rewind with tiny stand-ins only."""

from contextlib import contextmanager
import hashlib
import json
import torch
from types import SimpleNamespace as Box

import amp_observer as observation
import recover

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def model_digest(model):
    return hashlib.sha256(model.weight.detach().numpy().tobytes()).hexdigest()


@contextmanager
def tap(student,teacher):
    yield {"student":student.weight,"teacher":teacher.weight.detach()}


@contextmanager
def semantic(_native,_objective,_projections):
    yield [True]


def native_step(teacher,student,opt,scaler,windows,_pad,_spec,_losses,_trial,_cal):
    opt.zero_grad(set_to_none=True)
    output=student(torch.ones(1,2)).square().sum()
    scaler.scale(output).backward()
    if native_step.overflow:
        student.weight.grad[0,0]=float("inf")
    old=scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    return {"optimizer_applied":scaler.get_scale()>=old,"scale_before":old,"scale_after":scaler.get_scale(),
            "valid_targets":sum(w.owned for w in windows),"relation":{"keys":[0],"pairs":[[0,0]]}}


native_step.overflow=False
model=torch.nn.Linear(2,1,bias=False)
object.__setattr__(model,"transformer",Box(h=[Box(attn=Box(c_attn=model))]))
teacher=torch.nn.Linear(2,1,bias=False).requires_grad_(False)
opt=torch.optim.AdamW(model.parameters(),lr=.001)
scaler=torch.amp.GradScaler("cpu",enabled=True)
base=Box(torch=torch,model_digest=model_digest)
native=Box(train_update=native_step)
adapter=Box(tap=tap,patch_semantics=semantic)
reg={"native_training":{"language":{}},"losses":{}}
def trial(step):
    return observation.monitored_native(base,native,adapter,None,teacher,model,opt,scaler,[Box(owned=2)],0,reg,None,step)

initial=trial(45)
assert initial[1]["outcome"]=="applied" and initial[1]["adam_step_counters_after"]==[1]
native_step.overflow=True
skipped=trial(46)
receipt=skipped[1]
assert receipt["outcome"]=="amp_skip" and receipt["optimizer_step_calls"]==0
assert receipt["model_sha256_before"]==receipt["model_sha256_after"]
assert receipt["adam_state_sha256_before"]==receipt["adam_state_sha256_after"]
assert receipt["amp_state_before"]["scale"]==65536.0 and receipt["amp_state_after"]["scale"]==32768.0
assert receipt["rng_restored_after_verified_skip"]
native_step.overflow=False
applied=trial(46)
assert applied[1]["outcome"]=="applied" and applied[1]["adam_step_counters_after"]==[2]
assert applied[0]["scale_before"]==32768.0
assert not torch.cuda.is_initialized()
counts=recover.totals(
    [{"use":"reconstruct_recorded_prefix","native_physical_presentation_targets":3358,"diagnostic":{"outcome":"applied"}},
     {"use":"advance_retained_tape","native_physical_presentation_targets":256,"diagnostic":{"outcome":"amp_skip"}},
     {"use":"advance_retained_tape","native_physical_presentation_targets":21253,"diagnostic":{"outcome":"applied"}}])
assert counts["physical_fit_target_presentations_total"]==36846
for outcome, allowed in (("amp_skip",8),("applied",95)):
    rows=[{"diagnostic":{"outcome":outcome}} for _ in range(allowed)]
    recover.check_operation_capacity(rows[:-1])
    try:
        recover.check_operation_capacity(rows)
    except ValueError as error:
        assert "signed cumulative cap" in str(error)
    else:
        raise AssertionError("A presentation past an authenticated outcome cap was not blocked.")
assert observation.scientific({"objective":2,"gpu_memory":3,"synchronized_complete_step_wall_s":4})=={"objective":2}
print(json.dumps({"status":"complete","toy_steps":3,"held_overflow_step_did_apply":False,
                  "actual_native_cpu_found_inf":receipt["amp_found_inf"],"unchanged_model_and_adam":True,
                  "rng_rewound":True,"before_scale":65536,"after_scale":32768,"retry_applied_once":True,
                  "real_model_updates":0,"cuda_initialized":False}))
