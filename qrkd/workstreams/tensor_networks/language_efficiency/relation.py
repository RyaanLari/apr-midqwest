"""Exact global fidelities for an already aligned final-hidden LM token bank."""
from typing import NamedTuple

import torch
from qrkd import analytic, dense, mps
from qrkd.comparative_relations import prepare_rows
from qrkd.features import token_features


class RelationOutput(NamedTuple):
    student_values: torch.Tensor
    teacher_values: torch.Tensor
    weighted_huber: torch.Tensor


def prepared_scores(rows, pairs, repetitions=2, backend="transfer"):
    """Return a live [P] tensor for normalized [N,32] C01 bin features."""
    if rows.ndim!=2 or rows.shape[1]!=32:
        raise ValueError("Supply the C01 normalized 32-bin feature bank.")
    implementations={"transfer":analytic,"dense":dense,"mps":mps}
    if backend not in implementations:
        raise ValueError("backend must be transfer, dense or mps.")
    impl=implementations[backend]
    return impl.pair_values(rows,pairs,impl.KernelSpec(4,repetitions,"fidelity")).values


def _prepare(raw, keys, scale):
    if raw.ndim!=2 or raw.shape[0]!=len(keys):
        raise ValueError("Supply one semantic key per aligned raw hidden row.")
    raw=raw if raw.dtype==torch.float64 else raw.float()
    bank=token_features(raw.unsqueeze(0),[keys],layer="final.ln_f")
    return prepare_rows(bank.values,scale)


def relation(student,teacher,pairs,*,keys,repetitions=2,backend="transfer",scale=1.,coefficient=.025):
    """Use one common, unique key order for raw [N,384]/[N,768] taps and long [P,2] indices."""
    if student.shape[-1]!=384 or teacher.shape[-1]!=768 or len(set(keys))!=len(keys):
        raise ValueError("Expected unique aligned keys and the registered student/teacher widths.")
    s=prepared_scores(_prepare(student,keys,scale),pairs,repetitions,backend)
    with torch.no_grad():
        t=prepared_scores(_prepare(teacher.detach(),keys,scale),pairs,repetitions,backend)
    # In native training an empty relation contributes zero to the update.
    loss=torch.nn.functional.huber_loss(s,t,delta=1.) if s.numel() else s.sum()
    return RelationOutput(s,t,coefficient*loss)
