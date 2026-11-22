"""Tiny CPU-only witnesses for tied parameters, AMP underflow and native objective ordering."""
import json
import math
import torch


def run():
    torch.set_num_threads(1)
    theta = torch.tensor([.25,-.5], dtype=torch.float32, requires_grad=True)
    grouped = torch.nn.Module()
    grouped.register_parameter("source",torch.nn.Parameter(theta))
    grouped.register_parameter("tied",grouped.source)
    assert len(tuple(grouped.named_parameters())) == 1
    assert len(tuple(grouped.named_parameters(remove_duplicate=False))) == 2
    th = grouped.source
    teacher = torch.tensor(.3, dtype=torch.float32)
    counts = (2,5,3,1)
    # A tied coordinate is used both by the feature map and the prediction head.
    def terms():
        base = sum(n*((th[0] * j + th[1]**2) - 1.)**2 for j,n in enumerate(counts,1))/sum(counts)
        student_rel = torch.cos((th[0]-th[1])/2)**2
        reference = torch.cos(teacher/2)**2
        auxiliary = .025 * .5 * (student_rel - reference.detach())**2
        return base, auxiliary

    base, auxiliary = terms()
    gb = torch.autograd.grad(base,th)[0]
    ga = torch.autograd.grad(auxiliary,th)[0]
    b, a = terms()
    gt = torch.autograd.grad(b+a,th)[0]
    assert teacher.grad is None and torch.allclose(gt,gb+ga,rtol=1e-6,atol=1e-7)
    b64, a64 = gb.double(), ga.double()
    b2, a2, prod = float(torch.dot(b64,b64)), float(torch.dot(a64,a64)), float(torch.dot(a64,b64))
    actual_norm = float(torch.linalg.vector_norm(gt.double()))
    assert abs(actual_norm-math.sqrt(b2+a2+2*prod)) < 1e-6
    assert 0 < a2/b2 < 1 and prod != 0
    # The FP16 intermediate's outgoing derivative rounds before it reaches the
    # FP32 master parameter. Native GradScaler changes this path even in a fixed forward.
    def half_adj(scale):
        owner = torch.tensor(1.,dtype=torch.float32,requires_grad=True)
        middle = owner.half().float()
        return float(torch.autograd.grad(scale*1e-10*middle,owner)[0]/scale)
    unscaled, scaled = half_adj(1.), half_adj(65536.)
    assert unscaled == 0. and math.isclose(scaled,1.e-10,rel_tol=.01)
    return {"cpu_torch":torch.__version__,"toy_owner_tensors":1,"toy_registered_aliases":2,
            "full_gradient_sum_abs_error":float((gt-(gb+ga)).abs().max()),
            "grad_base_aux_dot":prod,"norm_from_gram_error":abs(actual_norm-math.sqrt(b2+a2+2*prod)),
            "isolated_fp16_unscaled_derivative":unscaled,"isolated_fp16_scaled_then_unscaled_derivative":scaled,
            "known_true_derivative":1e-10,"new_model_fits":0,"cuda_access":0}


if __name__ == "__main__":
    print(json.dumps(run(),indent=2))
