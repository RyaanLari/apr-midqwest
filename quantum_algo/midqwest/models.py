import torch
from torch import nn
from .circuits import ansatz, expectations, polynomial_mix, postselect, zero_state


class QuantumLM(nn.Module):
    def __init__(self, vocab_size, context=16, width=32, qubits=4, layers=1,
                 degree=3, mode="quixer", **_):
        super().__init__()
        if mode not in ("quixer", "basic"):
            raise ValueError(mode)
        self.mode, self.qubits, self.layers, self.context = mode, qubits, layers, context
        # Define shared modules before model-specific parameters for paired initialization.
        self.embedding = nn.Embedding(vocab_size, width)
        nn.init.xavier_uniform_(self.embedding.weight)
        self.to_angles = nn.Linear(width, 4 * qubits * layers)
        self.feedforward_angles = nn.Parameter(torch.rand(4 * qubits))
        self.head = nn.Sequential(nn.Linear(3 * qubits, width), nn.ReLU(),
                                  nn.Linear(width, vocab_size))
        if mode == "quixer":
            self.mix_weights = nn.Parameter(torch.rand(context, dtype=torch.complex64))
            self.polynomial = nn.Parameter(torch.rand(degree + 1))

    def forward(self, tokens):
        if tokens.shape[1] != self.context:
            raise ValueError(f"Expected context length {self.context}")
        angles = self.to_angles(self.embedding(tokens))
        state = zero_state((len(tokens),), self.qubits, tokens.device)
        if self.mode == "quixer":
            state = polynomial_mix(state, angles, self.mix_weights, self.polynomial,
                                   self.qubits, self.layers)
            state, probability = postselect(state)
        else:
            # Ordered data re-uploading: each context token applies its own unitary.
            for position in range(self.context):
                state = ansatz(state, angles[:, position], self.qubits, self.layers)
            probability = torch.ones(len(tokens), device=tokens.device)
        state = ansatz(state, self.feedforward_angles, self.qubits)
        return self.head(expectations(state, self.qubits)), probability


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, context=16, width=32, **_):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width)
        self.position = nn.Parameter(torch.randn(context, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, nhead=2, dim_feedforward=2 * width,
                                           dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Linear(width, vocab_size)

    def forward(self, tokens):
        length = tokens.shape[1]
        mask = torch.ones(length, length, device=tokens.device, dtype=torch.bool).triu(1)
        x = self.encoder(self.embedding(tokens) + self.position[:length], mask=mask)
        return self.head(x[:, -1]), torch.ones(len(tokens), device=tokens.device)


def make_model(name, vocab_size, **kwargs):
    if name == "transformer":
        return TransformerLM(vocab_size, **kwargs)
    return QuantumLM(vocab_size, mode=name, **kwargs)


def real_parameter_count(model):
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
