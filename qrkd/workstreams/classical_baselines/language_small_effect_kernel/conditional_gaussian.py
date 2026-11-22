"""Optional classical foil on the exact original normalized four-wire differences."""
import torch


def angle_difference(bins,pairs,objective):
    if pairs.ndim!=2 or pairs.shape[1]!=2 or pairs.dtype!=torch.long or pairs.device!=bins.device:
        raise ValueError("Expected semantic ordered role indices as [pairs,2]")
    z=objective.normalize_rows(bins)
    first,second=pairs.unbind(dim=1)
    diff=z.index_select(0,first)-z.index_select(0,second)
    return diff.reshape(len(pairs),8,4).sum(dim=1)


def pair_values(bins,pairs,objective):
    with torch.autocast(device_type=bins.device.type,enabled=False):
        d=angle_difference(bins,pairs,objective)
        return torch.exp(-.25*d.square().sum(dim=-1))


def relation_term(student_bins,teacher_bins,student_pairs,teacher_pairs,objective,baselines):
    if student_bins.shape[0]!=teacher_bins.shape[0]:
        raise ValueError("Same semantic endpoints must be jointly enrolled")
    with torch.autocast(device_type=student_bins.device.type,enabled=False):
        live=pair_values(student_bins,student_pairs,objective)
        fixed=pair_values(teacher_bins.detach(),teacher_pairs,objective)
        return baselines.relation_loss(live,fixed,delta=1.)
