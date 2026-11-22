"""Replay the independent synthesis from fixed code and audit its small-probability scope."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

REV="82dc1de"
path="workstreams/quantum_extensions/rev001/check.py"
src=subprocess.check_output(["git","show",REV+":"+path])
namespace={"__name__":"revision","__file__":path}
exec(compile(src,path,"exec"),namespace)
torch=namespace["torch"]
correct=namespace["correctness"]()
boundaries=namespace["boundaries"]()
readouts=namespace["readouts"]()
n=2
x=torch.tensor([[0.,0.]])
y=torch.tensor([[math.pi,0.]])
aggregate=float(namespace["specialized"](x,y,n,"p1"))
literal=float(namespace["dense"](x,y,n,"p1"))
ref=math.cos(math.pi/2)**2
assert aggregate==0 and math.isclose(literal,ref,rel_tol=2e-15)
result={"producer_code_sha256":hashlib.sha256(src).hexdigest(),"correctness_cases":len(correct),
        "max_absolute_value_error":max(x["value_error"] for x in correct),
        "max_absolute_both_endpoint_vjp":max(max(x["x_vjp_error"],x["y_vjp_error"]) for x in correct),
        "max_directional_error":max(x["directional_error"] for x in correct),
        "readout_mse_by_rounds":[x["output_mse"] for x in readouts],
        "conditioning":{"direct_first_wire_bloch":aggregate,"gate_oracle":literal,"single_wire_closed_form":ref}}
if len(sys.argv)>1:
    raw=Path(sys.argv[1]).read_bytes()
    captured=json.loads(raw)
    assert captured["correctness"]==correct and captured["boundaries"]==boundaries
    assert captured["readout"]==readouts
    for row in captured["timings"]:
        assert len(row["milliseconds"])==5 and statistics.median(row["milliseconds"])==row["median_ms"]
    result["raw_sha256"]=hashlib.sha256(raw).hexdigest()
    result["audited_timing_cells"]=len(captured["timings"])
    result["audited_timing_samples"]=5*len(captured["timings"])
print(json.dumps(result,indent=2))
