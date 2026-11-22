"""Small outcome-free exact R2 and diversity boundary checks."""

import argparse
from pathlib import Path
import math
import os
import sys
from types import SimpleNamespace

import route
import run_r2


def state(i, cosine):
    return {"state_sha256":str(i)*64,"r1_grad_l2":.25,"r2_grad_l2":.125,"cosine":cosine}


def fail(function, message):
    try:
        function()
    except ValueError as exc:
        assert message in str(exc)
    else:
        raise AssertionError("Expected a strict input reject.")


def test_diversity():
    assert run_r2.diversity([state(1,.949),state(2,.95),state(3,.99)])==.95
    assert run_r2.diversity([state(1,-.1),state(2,.951),state(3,1.0)])>.95
    fail(lambda:run_r2.diversity([state(1,.1),state(1,.2),state(3,.3)]),"distinct historical")
    bad=state(3,.9)
    bad["r2_grad_l2"]=0.0
    fail(lambda:run_r2.diversity([state(1,.1),state(2,.2),bad]),"stationary")
    fail(lambda:run_r2.diversity([state(1,.1),state(2,.2),state(3,float("nan"))]),"nonfinite")


def test_actual_small_fixture(base, fixture):
    for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[name]="1"
    sys.path.insert(0,str(base/"src"))
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from qrkd import analytic,dense,comparative_language_train as native
    with np.load(fixture,allow_pickle=False) as f:
        s=torch.from_numpy(f["student"]).reshape(4,32,12).mean(-1)
        t=torch.from_numpy(f["teacher"]).reshape(4,32,24).mean(-1)
    pairs=torch.tensor([[0,1],[1,2],[0,1],[2,3]],dtype=torch.long)
    receipt=route.transfer_parity(SimpleNamespace(torch=torch),native,analytic,dense,s,t,pairs)
    prior=native.relations._values
    try:
        with route.backend(native,analytic) as calls:
            raw=native.relations._values(s,pairs,route.FAMILY,{},"student",{},4)
            assert len(raw)==4 and calls[0]["pair_occurrences"]==4
            assert raw[0].item()==raw[2].item()
            fail(lambda:native.relations._values(s,pairs,"trig_r1",{},"student",{},4),"Unexpected native family")
    finally:
        assert native.relations._values is prior
    assert not torch.cuda.is_initialized() and all(math.isfinite(row["max_signed_input_vjp_error"]) for row in receipt)
    return receipt


if __name__=="__main__":
    import json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-root",required=True,type=Path)
    p.add_argument("--fixture",required=True,type=Path)
    args=p.parse_args()
    test_diversity()
    print(json.dumps({"status":"complete","actual_known_fit_fixture_parity":
                      test_actual_small_fixture(args.base_root.resolve(),args.fixture),
                      "diversity_checks_passed":5,"optimizer_updates":0,"development_scores":0,"cuda":False}))
