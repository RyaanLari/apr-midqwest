"""Known-answer secondary-mask check using synthetic correctness flags only."""
import json
import os
from pathlib import Path
import psutil

psutil.Process().cpu_affinity([2])
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
from sensitivity import CFG,HERE,estimates,make


if __name__=="__main__":
    r=make()
    assert r==json.loads((HERE/"g2/sur_disjoint_mask.json").read_bytes())
    retain=r["subset_positions"][0]
    omit=next(i for i in range(2048) if i not in set(r["subset_positions"]))
    control=[False]*2048
    candidate=control.copy()
    candidate[retain]=True
    candidate[omit]=True
    chosen=CFG["contrasts"][0]["candidate"]
    panel={arm:{str(s):candidate if arm==chosen else control for s in CFG["seeds"]} for arm in CFG["arms"]}
    fake={"ordered_g2_row_indices":r["primary_ids"],"correct":panel}
    out=estimates(r,fake)
    assert out["secondary_numerators"][chosen]==[1]*8 and out["secondary_numerators"]["KD"]==[0]*8
    assert out["decision_authority"]=="none" and len(out["secondary_intervals"])==46
    fake["ordered_g2_row_indices"]=r["primary_ids"][::-1]
    try: estimates(r,fake)
    except ValueError: pass
    else: raise AssertionError("Reordered primary predictions passed")
    print("PASS. Synthetic two correct primary flags yield one secondary numerator; rejected reversed order.")
