"""Check EXT-004 G2 sensitivity, inferential selection and signed feature derivatives."""
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
import torch

def blob(ref,p):return subprocess.check_output(["git","show",ref+":"+p])
def main(producer):
    base="workstreams/quantum_extensions/ext004_preparation/"
    file=producer/base/"design.py"; frozen=blob("f77bef3",base+"design.py")
    assert file.read_bytes().replace(b"\r\n",b"\n")==frozen
    spec=importlib.util.spec_from_file_location("verified_design",file)
    d=importlib.util.module_from_spec(spec);sys.modules[d.__name__]=d;spec.loader.exec_module(d)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg=d.CFG
    components=json.loads(blob("f77bef3",base+"g2/components.json"))
    cohort=json.loads(blob("4f80e6e","workstreams/tensor_networks/sur002/cohorts.json"))
    mask=json.loads(blob("a7d40cf",base+"g2/sur_disjoint_mask.json"))
    ids={k:[v["rows"][0] for v in components[k]] for k in ("fit","development")}
    cross={k:{t:len(set(v)&set(cohort[k])) for t,v in ids.items()} for k in ("train","probes","quality")}
    pos=[j for j,i in enumerate(ids["development"]) if i not in set(cohort["quality"])]
    assert mask["primary_ids"]==ids["development"] and mask["subset_positions"]==pos and mask["subset_ids"]==[ids["development"][j] for j in pos]
    assert len(pos)==1259 and mask["intersections"]==cross and mask["affected_primary_rules"]==0
    scores={arm:dict.fromkeys(cfg["seeds"],800) for arm in cfg["arms"]}
    axis=cfg["contrasts"][0];axes={}
    for gain in (0,20,21):
        test=deepcopy(scores);test[axis["candidate"]]=dict.fromkeys(cfg["seeds"],800+gain)
        choice=d.replication_choice(test,2048);assert choice==("axis" if gain>20 else None)
        axes[str(gain)]=choice
    for comparator in axis["comparators"]:
        tied=deepcopy(test);tied[comparator]=deepcopy(tied[axis["candidate"]])
        assert d.replication_choice(tied,2048) is None
    checks={}
    for name,values,n in (("incomplete_arm",{k:v for k,v in scores.items() if k!="KD"},2048),("subset_denominator",scores,1259),("missing_seed",{**scores,"KD":dict(list(scores["KD"].items())[1:])},2048)):
        try:d.replication_choice(values,n)
        except ValueError:checks[name]="rejected"
        else:raise AssertionError(name)
    assert d.bounds([51]*8,[50]*8,100,46)["snapped"]==[.01,.01]
    assert d.bounds([49]*8,[50]*8,100,46)["snapped"]==[-.01,-.01]
    gen=torch.Generator().manual_seed(568741)
    a=torch.rand(7,12,4,4,generator=gen,dtype=torch.float64).requires_grad_()
    b=torch.rand(7,12,4,4,generator=gen,dtype=torch.float64).requires_grad_()
    direction=torch.randn(a.shape,generator=gen,dtype=a.dtype);direction/=direction.norm()
    keys=tuple(f"review-{i}" for i in range(7));ctx=sha256(b"review native fixture").hexdigest()
    methods={}
    for arm in cfg["arms"]:
        if arm=="KD": continue
        block=d.teacher_block(b,keys,arm,1.75,ctx)
        fun=lambda x:d.relation(x,keys,block,arm,1.75,ctx)
        g,t=torch.autograd.grad(fun(a),(a,b),allow_unused=True)
        assert t is None and not block.target.requires_grad
        with torch.no_grad():
            fd=float((fun(a+1e-5*direction)-fun(a-1e-5*direction))/(2e-5))
        ad=float((g*direction).sum())
        assert math.isfinite(ad) and float(g.norm())>0 and abs(ad-fd)<1e-7
        methods[arm]={"gradient_norm":float(g.norm()),"ad_dot":ad,"fd":fd,"absolute_error":abs(ad-fd)}
    return {"registered_methods":len(cfg["arms"]),"tests":checks,"promotion_at_constant_gain_in_2048":axes,"equal_controls_each_veto":len(axis["comparators"]),"verified_own_gradients":methods,"corrected_mask_intersections":cross,"secondary_population":len(pos),"real_model_scores":0}
if __name__=="__main__":print(json.dumps(main(Path(sys.argv[1])),indent=2))
