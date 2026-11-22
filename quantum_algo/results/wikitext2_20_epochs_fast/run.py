"""Run the repository's RY–CRX comparison with a fused CPU circuit."""

import copy
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'data' / 'benchmark_runtime'))

import numba
import numpy as np
import torch

import train_words
from word_model import WordQuixer


@numba.njit(inline='always')
def rotate(left, right, cosine, sine, controlled):
    if controlled:
        factor = np.complex64(-1j) * sine
        return cosine * left + factor * right, cosine * right + factor * left
    return cosine * left - sine * right, cosine * right + sine * left


@numba.njit(inline='always')
def gate_layout(gate, qubits):
    control = gate % qubits
    controlled = gate < 4 * qubits and gate % (2 * qubits) >= qubits
    target = (control + 1) % qubits if controlled else control
    return control, controlled, 1 << target


@numba.njit(parallel=True)
def evolve(states, cosines, sines, qubits):
    result = states.copy()
    for row in numba.prange(result.shape[0]):
        for gate in range(cosines.shape[1]):
            control, controlled, bit = gate_layout(gate, qubits)
            for block in range(0, states.shape[1], 2 * bit):
                for offset in range(bit):
                    left = block + offset
                    if controlled and not (left & (1 << control)):
                        continue
                    right = left + bit
                    result[row, left], result[row, right] = rotate(
                        result[row, left], result[row, right],
                        cosines[row, gate], sines[row, gate], controlled,
                    )
    return result


@numba.njit(parallel=True)
def differentiate(outputs, incoming, cosines, sines, qubits):
    states = outputs.copy()
    gradients = incoming.copy()
    angles = np.empty_like(cosines)
    for row in numba.prange(states.shape[0]):
        for gate in range(cosines.shape[1] - 1, -1, -1):
            control, controlled, bit = gate_layout(gate, qubits)
            cosine, inverse_sine = cosines[row, gate], -sines[row, gate]
            angle_gradient = 0.0
            for block in range(0, outputs.shape[1], 2 * bit):
                for offset in range(bit):
                    left = block + offset
                    if controlled and not (left & (1 << control)):
                        continue
                    right = left + bit
                    a, b = states[row, left], states[row, right]
                    ga, gb = gradients[row, left], gradients[row, right]
                    # dU/dtheta = G U. Use the output state to compute G U x.
                    if controlled:
                        angle_gradient += (
                            ga.real * b.imag - ga.imag * b.real
                            + gb.real * a.imag - gb.imag * a.real
                        )
                    else:
                        angle_gradient += (
                            gb.real * a.real + gb.imag * a.imag
                            - ga.real * b.real - ga.imag * b.imag
                        )
                    states[row, left], states[row, right] = rotate(
                        a, b, cosine, inverse_sine, controlled,
                    )
                    gradients[row, left], gradients[row, right] = rotate(
                        ga, gb, cosine, inverse_sine, controlled,
                    )
            angles[row, gate] = angle_gradient * 0.5
    return gradients, angles


class Circuit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, angles, qubits):
        half_angles = angles.reshape(-1, angles.shape[-1]) / 2
        cosines, sines = half_angles.cos(), half_angles.sin()
        outputs = torch.from_numpy(evolve(
            states.detach().reshape(-1, states.shape[-1]).numpy(), cosines.numpy(), sines.numpy(), qubits,
        ))
        ctx.save_for_backward(outputs, cosines, sines)
        ctx.angle_shape = angles.shape
        ctx.qubits = qubits
        return outputs.reshape_as(states)

    @staticmethod
    def backward(ctx, incoming):
        outputs, cosines, sines = ctx.saved_tensors
        states, angles = differentiate(
            outputs.numpy(), incoming.detach().resolve_conj().reshape_as(outputs).contiguous().numpy(),
            cosines.numpy(), sines.numpy(), ctx.qubits,
        )
        return torch.from_numpy(states).reshape_as(incoming), torch.from_numpy(angles).reshape(ctx.angle_shape), None


class FusedWordQuixer(WordQuixer):
    def mix(self, state, angles):
        expanded = state[:, None, :].expand(-1, self.context, -1)
        output = Circuit.apply(expanded, angles, self.qubits)
        weights = self.magnitudes.softmax(0) * torch.exp(1j * self.phases)
        return torch.einsum('l,bln->bn', weights, output)


def check_equivalence(final_ry=True, context=3, qubits=8):
    reference = WordQuixer(final_ry=final_ry, context=context, qubits=qubits)
    fused = FusedWordQuixer(final_ry=final_ry, context=context, qubits=qubits)
    fused.load_state_dict(copy.deepcopy(reference.state_dict()))
    tokens = torch.randint(8192, (32, context))
    targets = torch.randint(8192, (32,))
    for label, model in [('reference', reference), ('fused', fused)]:
        start = time.perf_counter()
        for _ in range(8):
            model.zero_grad(set_to_none=True)
            logits = model(tokens)
            torch.nn.functional.cross_entropy(logits, targets).backward()
        print(f'{label}: {(time.perf_counter() - start):.2f}s for eight forward/backward passes', flush=True)
        if label == 'reference':
            expected_logits = logits.detach()
        else:
            torch.testing.assert_close(logits, expected_logits, atol=2e-6, rtol=2e-5)
    for (name, expected), (_, actual) in zip(reference.named_parameters(), fused.named_parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, atol=2e-6, rtol=2e-4, msg=name)
    print('Reference logits and all parameter gradients agree within tolerance.', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    numba.set_num_threads(2)
    if '--check' in sys.argv:
        check_equivalence()
    else:
        train_words.VARIANTS = ('ry_crx',)
        train_words.WordQuixer = FusedWordQuixer
        train_words.main()
