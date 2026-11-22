"""Four-wire APX-002 live interventions on singleton image or binned token features."""
import torch

from . import dense, truncated_mps


SPECS = {"f2": dense.KernelSpec(4, 2, "fidelity"), "p1": dense.KernelSpec(4, 1, "first_wire_hs")}
MIX = {"dense": (0., 0.), "cap1": (1., 1.), "teacher_only": (0., 1.),
       "student_only": (1., 0.), "mix25": (.25, .25), "mix50": (.5, .5)}


class CutoffBoundary(RuntimeError):
    def __init__(self, row, cut, gap):
        self.row, self.cut, self.gap = row, cut, gap
        super().__init__(f"Unresolved leading Schmidt direction at row {row}, cut {cut}, relative gap {gap}")


def rank_one(features, pairs, spec, guard=1e-10):
    """Normalized leading singular product at every cut of the one active staircase."""
    if spec not in SPECS.values() or features.dtype != torch.float64 or features.device.type != "cpu":
        raise ValueError("Four-wire registered CPU fp64 relation required")
    dense._validate(features, pairs, spec, dense.BACKEND)
    if not len(pairs):
        return features[:0, 0]
    ids, inverse = torch.unique(pairs.flatten(), sorted=True, return_inverse=True)
    angles = features[ids].reshape(len(ids), -1, 4).sum(1)
    c, s = torch.cos(angles / 2), torch.sin(angles / 2)
    sites = list(torch.stack((c, s), -1).unbind(1))
    for cut in range(3):
        control, target = sites[cut:cut+2]
        matrix = torch.stack((control[:, :1] * target, control[:, 1:] * target.flip(1)), 1)
        gram = matrix @ matrix.mT
        d = gram[:, 0, 0] - gram[:, 1, 1]
        b = 2 * gram[:, 0, 1]
        gap = torch.hypot(d, b)
        relative = 2 * gap / (gram.diagonal(dim1=1, dim2=2).sum(1) + gap)
        bad = (~torch.isfinite(relative) | (relative <= guard)).nonzero()
        if len(bad):
            i = bad[0, 0].item()
            raise CutoffBoundary(ids[i].item(), cut, relative[i].item())
        # The larger column of the leading spectral projector selects a smooth nonzero chart.
        leading = torch.stack((torch.where(d >= 0, gap + d, b),
                               torch.where(d >= 0, b, gap - d)), 1)
        leading = leading / torch.linalg.vector_norm(leading, dim=1, keepdim=True)
        right = (matrix.mT @ leading.unsqueeze(2)).squeeze(2)
        sites[cut:cut+2] = leading, right / torch.linalg.vector_norm(right, dim=1, keepdim=True)
    left, right = inverse.reshape(-1, 2).unbind(1)
    if spec.measurement == "first_wire_hs":
        return (sites[0][left] * sites[0][right]).sum(1).square()
    a, b = torch.stack(sites, 1).unbind(-1)
    rotated = torch.stack((c*a - s*b, s*a + c*b), -1)
    return (rotated[left] * rotated[right]).sum(-1).prod(-1).square()


def side_values(features, pairs, kernel, arm, teacher=False, guard=1e-10):
    spec = SPECS[kernel]
    if arm == "cap2":
        return truncated_mps.pair_values(features, pairs, spec, truncated_mps.TruncationSpec(2)).values
    weight = MIX[arm][int(teacher)]
    if weight == 1:
        return rank_one(features, pairs, spec, guard)
    exact = dense.pair_values(features, pairs, spec).values
    return exact if weight == 0 else (1 - weight)*exact + weight*rank_one(features, pairs, spec, guard)


def relation(student, teacher, pairs, kernel, arm, guard=1e-10):
    if teacher.requires_grad or not student.requires_grad:
        raise ValueError("Expected connected student features and detached teacher targets")
    with torch.no_grad():
        t = side_values(teacher, pairs, kernel, arm, teacher=True, guard=guard)
    s = side_values(student, pairs, kernel, arm, guard=guard)
    return torch.nn.functional.huber_loss(s, t, delta=1.), s, t
