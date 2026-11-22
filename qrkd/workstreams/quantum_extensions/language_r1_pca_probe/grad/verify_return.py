"""Read-only cross-check of the peer's compact per-parameter and fitting-geometry receipts."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

GEOM="840cdd06b9487b0f13e0594416811694e55de41d"
GEOM_PATH="handoff/language-minilm-v1/peer/w2-pca-r1-probe-v1/geometry.json"
RUNNER="57e3e4ddf0caf871ca9db4b14cf718ca580f2531392b0a67328e90270586c123"


def load(repo,ref,path):
    b=subprocess.check_output(["git","-C",str(repo),"show",ref+":"+path])
    return json.loads(b),hashlib.sha256(b).hexdigest()


def expected_shapes():
    h=384
    names={"transformer.wte.weight":50257*h,"transformer.wpe.weight":1024*h,
           "transformer.ln_f.weight":h,"transformer.ln_f.bias":h}
    for i in range(6):
        prefix=f"transformer.h.{i}."
        for k,n in {"ln_1.weight":h,"ln_1.bias":h,"ln_2.weight":h,"ln_2.bias":h,
                    "attn.c_attn.weight":3*h*h,"attn.c_attn.bias":3*h,"attn.c_proj.weight":h*h,
                    "attn.c_proj.bias":h,"mlp.c_fc.weight":4*h*h,"mlp.c_fc.bias":4*h,
                    "mlp.c_proj.weight":4*h*h,"mlp.c_proj.bias":h}.items(): names[prefix+k]=n
    assert sum(names.values())==30339456 and len(names)==76
    return names


def compose(rows):
    a=math.sqrt(math.fsum(r["reference_l2"]**2 for r in rows))
    b=math.sqrt(math.fsum(r["comparison_l2"]**2 for r in rows))
    d=math.fsum(r["signed_dot"] for r in rows)
    return dict(reference_l2=a,comparison_l2=b,ratio=b/a,cosine=d/(a*b),signed_dot=d)


def run(repo,ref,path):
    r,digest=load(repo,ref,path)
    g,gsha=load(repo,GEOM,GEOM_PATH)
    assert gsha=="b1977f939929faf9a0ee83b9389087f5cdefa86f5665086e4694818f4bb42f45"
    assert not r["smoke"] and r["runner_sha256"]==RUNNER and r["cpu_affinity"]==[8]
    assert r["unique_parameters"]==30339456 and r["unique_trainable_tensors"]==76 and r["tied_lm_head"]
    assert not r["cuda_initialized"] and r["parameter_updates"]==0 and r["model_forwards_per_role"]==12
    assert r["student_state_before_after"]=="c37f1f7dcb4958986f47ca58d9ac64b0b05e5b42990a5fbc1ecdfa60563cdd5d"
    assert set(r["cases"])=={"34","73","115"}
    names=expected_shapes()
    cases={}
    for n,row in r["cases"].items():
        measures=row["base_vs_lambda4"]
        per=measures["by_parameter"]
        assert {k:v["elements"] for k,v in per.items()}==names and row["owned"]==256
        totals=compose(per.values())
        for k,v in totals.items(): assert math.isclose(v,measures["all"][k],rel_tol=1e-10,abs_tol=1e-11)
        layers=defaultdict(list)
        for name,v in per.items():
            group=".".join(name.split(".")[:3 if name.startswith("transformer.h.") else 2])
            layers[group].append(v)
        for name,group in layers.items():
            calc=compose(group)
            for k,v in calc.items():assert math.isclose(v,measures["by_layer"][name][k],rel_tol=1e-10,abs_tol=1e-11)
        residue=row["auxiliary"]["student_minus_teacher"]
        assert math.isclose(sum(x*x for x in residue)*.5,row["weighted_relation"],rel_tol=3e-6)
        assert math.isclose(.5*(row["base_ce"]+row["base_temperature2_kd"]),row["base_loss"])
        for role in ("student","teacher"):
            actual=row["auxiliary"][role]
            expected=g["held"][n]["pca"]["roles"][role]
            assert max(abs(a-b) for a,b in zip(actual["scores"],expected["scores"],strict=True))<2e-5
            assert all(math.isfinite(x) for s in actual["signed_wire_derivatives"] for x in s)
        cases[n]=totals
    dense=r["cases"]["34"]["dense_check"]
    assert dense["pass"] and dense["score_max_abs"]<=3e-6 and dense["maximum_coordinate_difference"]<=3e-6
    assert dense["all"]["relative_difference"]<=3e-4 and dense["all"]["cosine"]>=.99999
    m=statistics.median(v["ratio"] for v in cases.values())
    assert math.isclose(m,r["median_norm_ratio"],rel_tol=1e-11)
    assert (.01<=m<=.10)==r["passes"]
    return dict(source=ref,path=path,sha256=digest,verified_unique_parameters=sum(names.values()),verified_tensors=len(names),
                independently_composed_cases=cases,median=m,within_fixed_gate=.01<=m<=.10,
                dense_first_batch_relative_difference=dense["all"]["relative_difference"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--repo",required=True,type=Path)
    p.add_argument("--return-commit",required=True)
    p.add_argument("--receipt",required=True)
    a=p.parse_args()
    print(json.dumps(run(a.repo,a.return_commit,a.receipt),indent=2,sort_keys=True))
