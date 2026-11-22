"""Independent semantic pair to dense-fidelity check, using the pinned producer blob."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import types

import torch

PRODUCER = "d024f907172fffa132764d837ee3405e75328b29"
PATH = "src/qrkd/features.py"
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
DTYPE = torch.float64


def load_adapter():
    # Read the Git blob, so changes in a live producer worktree are irrelevant.
    blob = subprocess.check_output(["git", "show", f"{PRODUCER}:{PATH}"])
    mod = types.ModuleType("spec001_pinned_features")
    mod.__file__ = f"{PRODUCER}:{PATH}"
    sys.modules[mod.__name__] = mod
    exec(compile(blob, mod.__file__, "exec"), mod.__dict__)
    return mod, hashlib.sha256(blob).hexdigest()


def dense_relation(pair_tensor):
    """Two real Ry states and CNOT(0->1), MSB first, from each native row."""
    angles = pair_tensor.reshape(*pair_tensor.shape[:2], -1, 2).sum(2)
    one_wire = torch.stack((torch.cos(angles/2), torch.sin(angles/2)), dim=-1)
    state = torch.einsum("...i,...j->...ij", one_wire[...,0,:], one_wire[...,1,:])
    entangled = state.flatten(-2)[..., [0,1,3,2]]
    return (entangled[:,0]*entangled[:,1]).sum(-1).square()


def check():
    api, blob_hash = load_adapter()
    ids = {key:api.ImageKey(key,"crop-17") for key in "abcde"}
    groups = {"A":"ac", "B":"b", "C":"de"}
    t_order, s_order = "dbcea", "ecabd"
    t_groups, s_groups = "BCA", "CAB"
    t_units = {"a":(-.25,.25),"c":(.25,-.25),"b":(.5,0),
               "d":(.75,.125),"e":(1.25,-.125)}
    s_units = {"a":(0,.5,.5,0),"c":(.5,0,0,-.5),"b":(0,.25,0,.25),
               "d":(.5,-.25,0,.75),"e":(0,.75,.5,-.25)}

    def hidden(order, units):
        values = torch.tensor([units[k] for k in order],dtype=DTYPE)*math.pi
        return values[:,:,None,None].requires_grad_()

    def bank(tensor, order, plan, labels, layer):
        groups_in_order = [[labels[k] for k in groups[g][::-1]] for g in plan]
        return api.image_features(tensor, [labels[k] for k in order], groups_in_order,
                                  layer=layer, grid_id="one-cell-v1")

    teacher, student = hidden(t_order,t_units), hidden(s_order,s_units)
    tb = bank(teacher,t_order,t_groups,ids,"teacher-tap")
    sb = bank(student,s_order,s_groups,ids,"student-tap")
    catalog = [api.GroupKey(tuple(sorted(ids[k] for k in groups[g]))) for g in "ABC"]
    pairs = api.indexed_pairs(catalog, [(1,2),(0,1),(2,0),(0,1),(1,1)])
    paired = api.pair_features(tb,sb,pairs)
    assert paired.teacher.shape == (5,2,2) and paired.student.shape == (5,2,4)
    assert paired.teacher_indices.tolist()==[[0,1],[2,0],[1,2],[2,0],[0,0]]
    assert paired.student_indices.tolist()==[[2,0],[1,2],[0,1],[1,2],[2,2]]
    t_vals, s_vals = dense_relation(paired.teacher), dense_relation(paired.student)
    expected_t = torch.tensor([.5,.5,0,.5,1],dtype=DTYPE)
    expected_s = torch.tensor([.5,.25,.5,.25,1],dtype=DTYPE)
    coeff = torch.tensor([2,-1,-3,3,.5],dtype=DTYPE)
    (coeff*(s_vals-t_vals)).sum().backward()
    row_a, row_b, row_c = [-.25,-.5,-.25,-.5],[1.5,-.5,1.5,-.5],[-.5,.75,-.5,.75]
    expect_vjp = torch.tensor([row_c,row_a,row_a,row_b,row_c],dtype=DTYPE)
    student_vjp = student.grad[:,:,0,0]
    max_error = {"teacher_values":(t_vals-expected_t).abs().max().item(),
                 "student_values":(s_vals-expected_s).abs().max().item(),
                 "all_student_raw_vjp":(student_vjp-expect_vjp).abs().max().item()}
    assert max(max_error.values()) < 1e-13
    assert teacher.grad is None and not paired.teacher.requires_grad
    alt = dict(ids)
    alt["e"] = api.ImageKey("e","crop-18")
    wrong = bank(student,s_order,s_groups,alt,"student-tap")
    try:
        api.pair_features(tb,wrong,[pairs[-1]])
    except ValueError as exc:
        mismatch = str(exc)
        assert "semantic object sets differ" in mismatch
    else:
        raise AssertionError("Mismatched complete group catalogs must fail even for the shared B,B pair")
    return {"task":"SPEC-001","attempt":"SPEC-001-TN-001","producer":PRODUCER,
            "features_blob_sha256":blob_hash,"method":tb.method,"precision":str(DTYPE),
            "torch":torch.__version__,"python":sys.version,"cpu_threads":torch.get_num_threads(),
            "teacher_physical_order":list(t_order),"student_physical_order":list(s_order),
            "canonical_pair_labels":["BC","AB","CA","AB","BB"],"cotangents":coeff.tolist(),
            "teacher_indices":paired.teacher_indices.tolist(),"student_indices":paired.student_indices.tolist(),
            "teacher_values":t_vals.tolist(),"student_values":s_vals.detach().tolist(),
            "student_vjp":student_vjp.tolist(),"expected_student_vjp":expect_vjp.tolist(),
            "maximum_absolute_errors":max_error,"teacher_grad_is_none":teacher.grad is None,
            "forced_unselected_key_mismatch":mismatch}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
