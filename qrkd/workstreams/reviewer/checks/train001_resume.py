"""Resume the actual frozen CLI at another cut, compare exact state and semantic draws."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import psutil
import torch

code=Path(sys.argv[1]).resolve()
canonical=Path(sys.argv[2]).resolve()
packet=canonical/"artifacts/train-001-t1-mnist-fixed"
manifest=json.loads((packet/"manifest.json").read_bytes())
assert manifest["exit_code"]==0 and manifest["code"]["commit"]=="96e641bdcb97dd0c756e15ec3da39b72352d180e"
for path,digest in manifest["source_hashes"].items():
    assert hashlib.sha256((code/path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==digest
base=Path(tempfile.mkdtemp(prefix="train001-resume-",dir=Path(__file__).resolve().parents[1]/"cache"))
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
psutil.Process().cpu_affinity([5])


def run(name,ckpt,stop):
    output=base/name
    cmd=[sys.executable,"-s","-B","-X","utf8",str(code/"scripts/run_distillation.py"),"run","--config",
         str(code/"configs/experiments/train_001_mnist.json"),"--vision-root",str(canonical/"data/vision"),
         "--output",str(output),"--resume",str(ckpt),"--stop-step",str(stop),"--device","cpu"]
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
    (base/(name+".log")).write_bytes(result.stdout)
    assert result.returncode==0,(cmd,result.stdout[-1400:])
    audit=json.loads((output/"manifest.json").read_bytes())
    assert audit["exit_code"]==0 and audit["details"]["teacher_unchanged"] and audit["details"]["teacher_gradients_absent"]
    return output


def eq(left,right):
    if isinstance(left,torch.Tensor):
        assert isinstance(right,torch.Tensor) and left.dtype==right.dtype and left.shape==right.shape and torch.equal(left,right)
        return 1
    if isinstance(left,dict):
        assert left.keys()==right.keys()
        return sum(eq(left[k],right[k]) for k in left)
    if isinstance(left,(tuple,list)):
        assert type(left)==type(right) and len(left)==len(right)
        return sum(eq(x,y) for x,y in zip(left,right))
    assert type(left)==type(right) and left==right
    return 1


def logs(p):
    output=[]
    for text in (p/"train.jsonl").read_text(encoding="utf8").splitlines():
        line=json.loads(text)
        line.pop("wall_seconds")
        output.append(line)
    return output


a=run("steps5-6",packet/"student_000004.pt",6)
b=run("steps7-8",a/"student_000006.pt",8)
expected=torch.load(packet/"student_000008.pt",map_location="cpu",weights_only=False)
actual=torch.load(b/"student_000008.pt",map_location="cpu",weights_only=False)
leaves=eq(expected,actual)
assert logs(a)+logs(b)==logs(packet)[4:]
print(json.dumps({"code":manifest["code"]["commit"],"sources_verified":len(manifest["source_hashes"]),
                  "checkpoints":[4,6,8],"exact_checkpoint_leaves":leaves,"checkpoint_fields":sorted(actual),
                  "exact_replayed_steps":4,"final_model_fingerprint":actual["model_fingerprint"],
                  "teacher_gradients_absent":True,"scratch":str(base)},indent=2))
