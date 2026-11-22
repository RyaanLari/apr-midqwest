import math
import pytest
import torch
from midqwest.circuits import (ansatz, expectations, lcu, polynomial_mix,
                               postselect, rotate, zero_state)
from midqwest.models import make_model


def test_known_states_and_control():
    zero = zero_state((1,), 2, dtype=torch.complex128)
    angle = torch.tensor([math.pi], dtype=torch.float64)
    one = rotate(zero, angle, 0, "y")
    assert torch.allclose(one, torch.tensor([[0, 1, 0, 0]], dtype=torch.complex128), atol=1e-12)
    assert torch.allclose(rotate(zero, angle, 1, "x", 0), zero)
    eleven = rotate(one, angle, 1, "x", 0)
    assert torch.allclose(eleven, torch.tensor([[0, 0, 0, -1j]], dtype=torch.complex128), atol=1e-12)


def test_pauli_expectations_plus_y():
    state = torch.tensor([[1, 1j]], dtype=torch.complex128) / math.sqrt(2)
    assert torch.allclose(expectations(state, 1), torch.tensor([[0., 1., 0.]], dtype=torch.float64), atol=1e-12)


def dense_ansatz(angles, qubits):
    # Independent reference: construct each full matrix entry explicitly.
    gates = [("y", q, None) for q in range(qubits)]
    gates += [("x", (q + 1) % qubits, q) for q in range(qubits - 1, -1, -1)]
    gates += [("y", q, None) for q in range(qubits)]
    gates += [("x", (q - 1) % qubits, q) for q in [qubits - 1, *range(qubits - 1)]]
    unitary = torch.eye(2**qubits, dtype=torch.complex128)
    for theta, (axis, target, control) in zip(angles, gates):
        gate = torch.zeros_like(unitary)
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        for source in range(2**qubits):
            if control is not None and not (source >> control) & 1:
                gate[source, source] = 1
            else:
                gate[source, source] = c
                gate[source ^ (1 << target), source] = (-1j * s if axis == "x"
                                                        else s * (1 - 2 * ((source >> target) & 1)))
        unitary = gate @ unitary
    return unitary


def test_lcu_polynomial_against_independent_dense_matrices():
    torch.manual_seed(4)
    angles = torch.randn(2, 3, 8, dtype=torch.float64)
    weights = torch.tensor([1 + 2j, -2j, .5], dtype=torch.complex128)
    polynomial = torch.tensor([.2, -.3, .5], dtype=torch.float64)
    initial = zero_state((2,), 2, dtype=torch.complex128)
    actual = polynomial_mix(initial, angles, weights, polynomial, 2, 1)
    for batch in range(2):
        unitaries = [dense_ansatz(a, 2) for a in angles[batch]]
        for u in unitaries:
            assert torch.allclose(u.mH @ u, torch.eye(4, dtype=u.dtype), atol=1e-12)
        matrix = sum(w * u for w, u in zip(weights / weights.abs().sum(), unitaries))
        expected = (.2 * torch.eye(4) - .3 * matrix + .5 * matrix @ matrix) @ initial[batch]
        assert torch.allclose(actual[batch], expected, atol=1e-12)
    normalized, probability = postselect(actual)
    assert torch.allclose(normalized.abs().square().sum(-1), torch.ones(2, dtype=torch.float64))
    assert bool(((probability > 0) & (probability <= 1)).all())


def test_postselection_is_squared_norm_and_zero_rejected():
    _, probability = postselect(torch.tensor([[.3 + 0j, .4 + 0j]]))
    assert probability.item() == pytest.approx(.25)
    with pytest.raises(FloatingPointError):
        postselect(torch.zeros(1, 2, dtype=torch.complex64))


def test_complex_circuit_gradcheck():
    torch.manual_seed(2)
    angles = torch.randn(1, 2, 8, dtype=torch.float64, requires_grad=True)
    weights = torch.randn(2, dtype=torch.complex128, requires_grad=True)
    coeffs = torch.tensor([.3, .6, -.1], dtype=torch.float64, requires_grad=True)
    initial = zero_state((1,), 2, dtype=torch.complex128)

    def circuit(a, w, c):
        state, _ = postselect(polynomial_mix(initial, a, w, c, 2, 1))
        return expectations(state, 2)

    assert torch.autograd.gradcheck(circuit, (angles, weights, coeffs), atol=1e-5)


@pytest.mark.parametrize("name", ["quixer", "basic", "transformer"])
def test_models_train_with_finite_nonzero_gradients(name):
    torch.manual_seed(0)
    model = make_model(name, 7, context=3, width=8, qubits=2, layers=2, degree=2)
    x, y = torch.randint(7, (4, 3)), torch.randint(7, (4,))
    optimizer = torch.optim.Adam(model.parameters(), lr=.02)
    losses = []
    for _ in range(12):
        optimizer.zero_grad()
        logits, probability = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        losses.append(loss.item())
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.embedding.weight.grad.abs().sum() > 0
        optimizer.step()
        assert probability.max() <= 1 + 1e-5
    assert losses[-1] < losses[0]


def test_shared_quantum_initialization_and_order_sensitivity():
    torch.manual_seed(9)
    quixer = make_model("quixer", 8, context=3, width=8, qubits=2)
    torch.manual_seed(9)
    basic = make_model("basic", 8, context=3, width=8, qubits=2)
    for name, value in basic.state_dict().items():
        assert torch.equal(value, quixer.state_dict()[name])
    for model in (basic, quixer):
        first, _ = model(torch.tensor([[1, 2, 3]]))
        second, _ = model(torch.tensor([[3, 2, 1]]))
        assert not torch.allclose(first, second, atol=1e-6)
