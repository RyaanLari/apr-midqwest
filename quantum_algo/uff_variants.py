"""Uff ablation: fixed identity and five trainable gate architectures."""
import torch
from torch import nn
from models import Quixer, paulis

VARIANTS = ('identity', 'local_ry', 'local_euler', 'ring_1', 'ring_2', 'ring_4')


def layout(variant):
    if variant == 'identity':
        return []
    if variant == 'local_ry':
        return [('ry', q, None) for q in range(3)]
    if variant == 'local_euler':
        return [(axis, q, None) for q in range(3) for axis in ('ry', 'rz', 'ry')]
    sweeps = int(variant.split('_')[1])
    return ([('ry', q, None) for q in range(3)] + [('crx', q, (q+1)%3) for q in range(3)]) * sweeps


class UffQuixer(Quixer):
    def __init__(self, variant, seed=42):
        if variant not in VARIANTS:
            raise ValueError(variant)
        # All non-Uff parameters are exactly matched within each seed.
        torch.manual_seed(seed)
        super().__init__()
        self.variant = variant
        gates = layout(variant)
        if variant != 'ring_2':
            generator = torch.Generator().manual_seed(seed + 10000)
            self.ff_angles = nn.Parameter(torch.randn(len(gates), generator=generator)*.1) if gates else None

    def final_unitary(self):
        eye = torch.eye(8,dtype=torch.complex64,device=self.observables.device)
        u = eye
        for angle, (gate,q,target) in zip(self.ff_angles if self.ff_angles is not None else [], layout(self.variant)):
            if gate in ('ry','rz'):
                generator = self.observables[3*q + (1 if gate=='ry' else 2)]
                g = torch.cos(angle/2)*eye - 1j*torch.sin(angle/2)*generator
            else:
                projector = (eye-self.observables[3*q+2])/2
                x = self.observables[3*target]
                g = eye-projector + torch.cos(angle/2)*projector - 1j*torch.sin(angle/2)*(projector@x)
            u = g@u
        return u

    def final_qiskit_circuit(self):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(3)
        for angle,(gate,q,target) in zip(self.ff_angles.detach().tolist() if self.ff_angles is not None else [],layout(self.variant)):
            if gate=='crx':
                qc.crx(angle,q,target)
            else:
                getattr(qc,gate)(angle,q)
        return qc
