"""Differentiable three-qubit matrix model; Qiskit little-endian ordering."""
import numpy as np
import torch
from torch import nn


def circuit(angles):
    """Two RY/controlled-RX sweeps: 12 angles, six gates of each kind."""
    eye = torch.eye(8, dtype=torch.complex64, device=angles.device)
    u = eye.expand(*angles.shape[:-1], 8, 8)
    k = 0
    for sweep in range(2):
        for q in range(3):
            a = angles[..., k] / 2
            k += 1
            # RY generator has entries [0,-1;1,0].
            g = torch.zeros_like(eye)
            for col in range(8):
                g[col ^ (1 << q), col] = 1 if not col & (1 << q) else -1
            gate = a.cos()[..., None, None] * eye + a.sin()[..., None, None] * g
            u = gate @ u
        for control in range(3):
            target = (control + 1) % 3
            a = angles[..., k] / 2
            k += 1
            p = torch.diag(torch.tensor([float(bool(i & (1 << control))) for i in range(8)], device=angles.device)).to(torch.complex64)
            x = torch.zeros_like(eye)
            for col in range(8):
                if col & (1 << control):
                    x[col ^ (1 << target), col] = 1
            gate = eye - p + a.cos()[..., None, None] * p - 1j * a.sin()[..., None, None] * x
            u = gate @ u
    return u


def paulis():
    ops = []
    for q in range(3):
        for kind in 'XYZ':
            op = torch.zeros(8, 8, dtype=torch.complex64)
            for col in range(8):
                bit = (col >> q) & 1
                row = col if kind == 'Z' else col ^ (1 << q)
                op[row, col] = (1 - 2 * bit) if kind == 'Z' else (1 if kind == 'X' else 1j * (1 - 2 * bit))
            ops.append(op)
    return torch.stack(ops)


class Quixer(nn.Module):
    def __init__(self, vocab=65, context=16):
        super().__init__()
        self.embedding = nn.Embedding(vocab, 16)
        self.projection = nn.Linear(16, 12, bias=False)
        self.magnitudes = nn.Parameter(torch.arange(context) * .1)
        self.phases = nn.Parameter(torch.zeros(context))
        self.coefficients = nn.Parameter(torch.tensor([.1, .5, .25, .15]))
        self.ff_angles = nn.Parameter(torch.randn(12) * .1)
        self.head = nn.Sequential(nn.Linear(9, 32), nn.ReLU(), nn.Linear(32, vocab))
        self.register_buffer('observables', paulis())

    def character_unitaries(self, angles):
        return circuit(angles)

    def character_qiskit(self, angles):
        return qiskit_circuit(angles)

    def final_unitary(self):
        return circuit(self.ff_angles)

    def final_qiskit_circuit(self):
        return qiskit_circuit(self.ff_angles.detach().numpy())

    def features(self, tokens):
        # Build each vocabulary unitary once per forward, retaining gradients.
        unitaries = self.character_unitaries(self.projection(self.embedding.weight))
        weights = self.magnitudes.softmax(0) * torch.exp(1j * self.phases)
        m = torch.einsum('l,blij->bij', weights, unitaries[tokens])
        eye = torch.eye(8, dtype=m.dtype, device=m.device)
        c = self.coefficients
        p = c[3] * eye
        for coefficient in reversed(c[:3]):
            p = p @ m + coefficient * eye
        v = p[..., 0]
        norms = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        if (norms < 1e-10).any():
            raise FloatingPointError('Polynomial produced a zero state')
        state = torch.einsum('ij,bj->bi', self.final_unitary(), v / norms)
        return torch.einsum('bi,kij,bj->bk', state.conj(), self.observables, state).real

    def forward(self, tokens):
        return self.head(self.features(tokens))


class Transformer(nn.Module):
    """Small decoder-style causal Transformer, trained on final-token loss."""
    def __init__(self, vocab=65, context=16, width=16):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width)
        self.position = nn.Parameter(torch.randn(context, width) * .02)
        self.block = nn.TransformerEncoderLayer(width, 2, dim_feedforward=32, dropout=0., activation='gelu', batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab)
        self.register_buffer('mask', torch.triu(torch.ones(context, context, dtype=torch.bool), diagonal=1))

    def forward(self, tokens):
        h = self.embedding(tokens) + self.position
        return self.head(self.norm(self.block(h, src_mask=self.mask))[:, -1])


def qiskit_circuit(angles):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(3)
    k = 0
    for sweep in range(2):
        for q in range(3):
            qc.ry(float(angles[k]), q)
            k += 1
        for q in range(3):
            qc.crx(float(angles[k]), q, (q + 1) % 3)
            k += 1
    return qc


def qiskit_features(model, tokens):
    from qiskit.quantum_info import Operator
    with torch.no_grad():
        angles = model.projection(model.embedding.weight).numpy()
        us = np.stack([Operator(model.character_qiskit(a)).data for a in angles])
        b = model.magnitudes.softmax(0).numpy() * np.exp(1j * model.phases.numpy())
        m = np.einsum('l,blij->bij', b, us[tokens.numpy()])
        c = model.coefficients.numpy()
        p = c[0] * np.eye(8) + c[1] * m + c[2] * (m @ m) + c[3] * (m @ m @ m)
        v = p[..., 0]
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        u = Operator(model.final_qiskit_circuit()).data
        state = np.einsum('ij,bj->bi', u, v)
        return np.einsum('bi,kij,bj->bk', state.conj(), model.observables.numpy(), state).real
