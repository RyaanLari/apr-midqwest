"""Exercise both the physical cutoff and an actual QR-chart guard from APX-001."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
source,atlas,banks=map(Path,sys.argv[1:4])
ref="715d275b0b5486e21d4e800f6c914fa4dfc31f36"
for file in ("src/qrkd/truncated_mps.py","src/qrkd/mps.py","src/qrkd/dense.py"):
    assert (source/file).read_bytes().replace(b"\r\n",b"\n")==subprocess.check_output(["git","show",ref+":"+file])
sys.path.insert(0,str(source/"src"))
from qrkd import truncated_mps as tn
ix=torch.tensor([[0,1]],dtype=torch.long)


def probe(a,spec,cap,expected):
    opts=tn.TruncationSpec(cap)
    val=tn.pair_values(a,ix,spec,opts).values.item()
    try:
        tn.input_vjp(a,ix,torch.ones(1,dtype=torch.float64),spec,opts)
    except tn.UnsupportedTruncationGradient as err:
        assert err.event["kind"]==expected
        return {"forward":val,"guard":err.event["kind"],"condition":err.event["relative_condition"]}
    raise AssertionError("Undefined derivative was accepted")


out={}
for shift in (0.,1e-12):
    angles=torch.tensor([[np.pi/2+shift,0],[0,0]],dtype=torch.float64)
    out["bell_"+str(shift)]=probe(angles,tn.KernelSpec(2,1,"first_wire_hs"),1,"schmidt_cut")
    assert abs(float(np.cos(np.pi/2+shift)))<1e-10
for path in sorted((atlas/"cells").glob("mnist-*-student-*-f3_stress.json")):
    rec=json.loads(path.read_bytes())
    rows=[r for r in rec["caps"]["2"]["rows"] if not r["gradient_supported"]]
    if rows:
        m=rec["cohort"]
        p=banks/"BANK-001-B1-MNIST-20261122"/(m+f'.student_{rec["step"]:03d}.npz')
        bank=np.load(p,allow_pickle=False)["values"]
        pair=rows[0]["ordered_indices"]
        angles=torch.tensor(bank[pair],dtype=torch.float64).reshape(2,-1,4).sum(1)
        out["real_mnist"]=dict(probe(angles,tn.KernelSpec(4,3,"fidelity"),2,"right_gauge"),
                               cell=path.name,ordered_indices=pair,archived_value=rows[0]["k"])
        assert abs(out["real_mnist"]["forward"]-rows[0]["k"])<1e-12
        break
assert "real_mnist" in out
print(json.dumps(out,indent=2))
