"""Run the real CPU probe and independently count Torch module calls and Adam steps."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter
from unittest.mock import patch
for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"

ROOT = Path(sys.argv[1]).resolve()
ARCH = Path(sys.argv[2]).resolve()
VISION = Path(sys.argv[3]).resolve()
CODE="bdf8e344985f74023c4e69322b9a932cf736625c"
for name in ["workstreams/classical_baselines/cost001/reference.py",
             "workstreams/classical_baselines/cost001/training_probe.py","src/qrkd/resource_cost.py",
             "src/qrkd/training.py","src/qrkd/training_vision.py","src/qrkd/vision_models.py"]:
    published=subprocess.check_output(["git","show",CODE+":"+name])
    assert (ROOT/name).read_bytes().replace(b"\r\n",b"\n")==published
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"workstreams/classical_baselines/cost001")]
import torch
import reference
import training_probe as probe
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
cfg=json.loads(subprocess.check_output(["git","show",CODE+":configs/experiments/cost_001_reference.json"]))
_,selected=reference.accepted_records(ARCH,cfg)
counts=Counter()
model_build=probe.build_vision_model
optimizer_step=torch.optim.Adam.step


def observed_model(dataset,role,*args,**kwargs):
    model=model_build(dataset,role,*args,**kwargs)
    def observed(module,inputs,output):
        counts[role+"_forwards"]+=1
    # Trainer calls the native feature/logit entry point directly, bypassing the
    # outer module __call__. The first actual convolution is reached on each pass.
    first_conv=next(layer for layer in model.modules() if isinstance(layer,torch.nn.Conv2d))
    first_conv.register_forward_hook(observed)
    return model


def observed_step(self,*args,**kwargs):
    counts["adam_updates"]+=1
    return optimizer_step(self,*args,**kwargs)


with patch.object(probe,"build_vision_model",observed_model), patch.object(torch.optim.Adam,"step",observed_step):
    profile=probe.profile_suite(selected,VISION,cfg)
assert counts=={"teacher_forwards":3,"student_forwards":6,"adam_updates":6}, counts
routes=profile["cpu_step_measurements"]
sha=routes["dense_uncached"]["student_post_update_sha256"]
assert sha==routes["dense_cold"]["student_post_update_sha256"]
assert all(r["student_post_update_sha256"]==sha for r in routes["dense_warm"])
print(json.dumps({"module_hooks_and_adam_calls":dict(counts),"dense_step_sha256":sha,
                  "changed_key_controls":profile["changed_input_key_controls"],
                  "dense_mps_update_max_abs_error":profile["dense_mps_max_parameter_update_abs_error"],
                  "warm_payload_bytes":routes["dense_warm"][0]["cache_logical_host_bytes"]},indent=2))
