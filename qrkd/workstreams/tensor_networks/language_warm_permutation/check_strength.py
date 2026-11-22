"""Validate the four-anchor receiver with reconstructed vectors and synthetic donor values."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
from target_bank import TargetBank, make_plan
from inspect_targets import HERE, WITNESS, observe


def main():
    import torch
    torch.set_num_threads(1)
    grams_path=HERE.parent/"language_warm_teacher_identity"/"gram.json"
    data=grams_path.read_bytes()
    groups=json.loads(data)["anchors"]
    plan=make_plan(WITNESS)
    artificial={}
    for r in plan["rows"]:
        s=r["step"]
        vals=[s/512,((3*s)%507)/512,s/512,((7*s)%509)/512] if r["pair_occurrences"] else []
        artificial[s]=torch.tensor(vals,dtype=torch.float32)
    # Only the actual matched native CPU targets for these four origins are known locally.
    for g in groups:
        a,b,c=g["teacher"]
        artificial[g["anchor_step"]]=torch.tensor([a,b,a,c],dtype=torch.float32)
    bank=TargetBank.from_ordered(plan,artificial).receipt()
    checked=observe(json.dumps(bank).encode(),data,plan)
    errors={}
    for source,pr,cached in zip(groups,checked["rows"],bank["rows"][:4],strict=True):
        # Embed all four bases as explicit Euclidean vectors. Compute occurrence-level gradients directly.
        basis=np.linalg.cholesky(np.array(source["gram"]))
        idx=[0,1,0,2]
        def direct(target):
            dv=np.array(source["student"])[idx]-np.array(target)
            return sum(dv[i]*basis[j+1] for i,j in enumerate(idx))
        ga,gb=direct(cached["aligned_values"]),direct(cached["displaced_values"])
        cos=lambda a,b:float(np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b))
        expected={"norm":np.linalg.norm(gb),"weighted_relation_to_base":np.linalg.norm(gb)/np.linalg.norm(basis[0]),
                  "base_cosine":cos(gb,basis[0]),"strength":np.linalg.norm(gb)/np.linalg.norm(ga),"relation_cosine":cos(ga,gb)}
        result=pr["displaced_with_CPU_jacobians"]
        actual=[result["weighted_relation_l2"],result["ratio_to_ordinary"],result["signed_cosine_to_ordinary"],
                pr["displaced_to_aligned_norm_ratio"],pr["aligned_displaced_relation_cosine"]]
        for (name,want),observed in zip(expected.items(),actual,strict=True):
            errors[name]=max(errors.get(name,0.),abs(float(observed-want)))
    assert max(errors.values())<1e-11
    out={"scope":"actual fixed four fitting Grams, original aligned CPU teacher for these four, synthetic displaced targets",
         "plan_sha256":plan["plan_sha256"],"historical_gram_sha256":sha256(data).hexdigest(),
         "maximum_absolute_errors":errors,"test_donor_values_are_synthetic":True,"real_model_calls":0,"evaluations":0}
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open("xb") as f:f.write((json.dumps(out,indent=2)+"\n").encode())
    print(json.dumps(out))


if __name__=="__main__":
    main()
