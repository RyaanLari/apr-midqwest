"""Independent BASE-001 value, derivative and single-step audit at frozen inputs.

Run from any repository worktree with producer and tensor-network commits in
the local object database. Importing the target from its pinned blob avoids
writing to a producer checkout. No evaluation data or tunable parameters enter.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import types

import numpy as np
import torch

PRODUCER = "0a7e8967439b50a626d58200def4c23ceb4d94d7"
ORACLE = "640eb8b0d8de3f64acad610876d1a66ddd0bbdad"
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_default_dtype(torch.float64)


def blob(commit, path):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"])


def tensor(data, **kwargs):
    return torch.tensor(data, dtype=torch.float64, **kwargs)


def error(actual, expected, tolerance):
    array = actual.detach().numpy() if isinstance(actual, torch.Tensor) else np.asarray(actual)
    difference = float(np.max(np.abs(array - expected)))
    if not np.isfinite(difference) or difference > tolerance:
        raise AssertionError(f"Maximum error {difference} exceeds {tolerance}")
    return difference


def signed_pair_pullbacks(target):
    folder = "workstreams/tensor_networks/base001/"
    fixture = json.loads(blob(ORACLE, folder + "fixture.json"))
    expected = json.loads(blob(ORACLE, folder + "metrics.json"))["kernels"]
    pairs = torch.tensor(fixture["pairs"])
    weights = tensor(fixture["cotangents"])
    results = {}
    aliases = {"gram_row_l2": "gram_row", "grouped_cos2": "trig_r1"}
    for name, ref in expected.items():
        features = tensor(fixture["features"])
        if name == "grouped_cos2":
            # The target requires complete groups. The zero coordinate in
            # group 1 preserves values and its derivative repeats coordinate 1.
            features = torch.column_stack((features, torch.zeros(features.shape[0])))
        features.requires_grad_()
        spec = target.KernelSpec(aliases.get(name, name),
                                 gamma=fixture["rbf_gamma"] if name == "rbf" else fixture["poly_gamma"],
                                 offset=fixture["poly_offset"], degree=fixture["poly_degree"], n_qubits=2)
        values = target.kernel_values(features, pairs, spec)
        derivative, = torch.autograd.grad(weights @ values, features)
        grad_ref = np.array(ref["input_vjp"])
        if name == "grouped_cos2":
            grad_ref = np.column_stack((grad_ref, grad_ref[:, 1]))
        results[name] = {
            "value_max_abs": error(values, np.array(ref["pair_values"]), fixture["absolute_tolerance"]),
            "vjp_max_abs": error(derivative, grad_ref, fixture["absolute_tolerance"]),
            "partials": int(grad_ref.size),
        }
    return results


def positive_root(squared):
    # Bilinear extension for complex-step differentiation at real nonzero edges.
    return np.sqrt(np.sum(squared * squared, axis=1))


def weighted_huber(student, teacher, weight, delta):
    residual = student - teacher
    positive = residual.real >= 0
    signed = np.where(positive, residual, -residual)
    value = np.where(signed.real <= delta, 0.5 * residual**2, delta * (signed - 0.5 * delta))
    return (weight @ value) / weight.sum()


def potentials(x, pairs, triplets, weight):
    i, j = pairs.T
    distances = positive_root(x[i] - x[j])
    distances = distances * weight.sum() / (weight @ distances)
    a, center, b = triplets.T
    left, right = x[a] - x[center], x[b] - x[center]
    angles = (left * right).sum(axis=1) / (positive_root(left) * positive_root(right))
    return distances, angles


def complex_step(fn, x):
    result = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        y = x.astype(np.complex128)
        y[index] += 1e-24j
        result[index] = fn(y).imag / 1e-24
    return result


def independent_losses(target):
    # Two active rows with distinct labels; the invalid target and extreme
    # logits on the middle row must disappear from sums and denominator.
    scores = np.array([[0.75, -0.25, 1.125], [711., -715., 20.], [1.5, -0.5, 0.25]])
    teacher_scores = np.array([[1.25, 0.5, -1.0], [-300., 107., -906.], [-1., 0.125, 0.625]])
    z = tensor(scores, requires_grad=True)
    tz = tensor(teacher_scores, requires_grad=True)
    valid = torch.tensor([True, False, True])
    labels = torch.tensor([2, -999, 0])
    temperature = 2.375

    def probabilities(rows):
        exp = np.exp(rows - rows.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    active = np.array([0, 2])
    lab = [2, 0]
    p = probabilities(scores[active])
    ps = probabilities(scores[active] / temperature)
    pt = probabilities(teacher_scores[active] / temperature)
    task_ref = -np.log(p[np.arange(2), lab]).mean()
    kd_ref = temperature**2 * np.sum(pt * np.log(pt / ps), axis=1).mean()
    task_grad, kd_grad = np.zeros_like(scores), np.zeros_like(scores)
    task_grad[active] = (p - np.eye(3)[lab]) / len(active)
    kd_grad[active] = temperature * (ps - pt) / len(active)
    task = target.task_cross_entropy(z, labels, valid)
    kd = target.output_kd(z, tz, temperature=temperature, valid_mask=valid)
    terms = {"task": task, "output_kd": kd}
    metrics = {}
    for key, ref_loss, ref_grad in (("task", task_ref, task_grad), ("output_kd", kd_ref, kd_grad)):
        grad, = torch.autograd.grad(terms[key], z, retain_graph=True)
        metrics[key] = {"value_abs": error(terms[key], ref_loss, 2e-13),
                        "vjp_max_abs": error(grad, ref_grad, 2e-13)}

    features = np.array([[0.25, -0.75], [1.375, 0.125], [-0.375, 1.125], [0.75, 0.25]])
    teacher = np.array([[-1.0, -0.25, 0.875], [0.5, 0.75, 1.25],
                        [0.125, -0.125, 0.], [0.625, 1.5, -0.5]])
    pairs = np.array([[0, 1], [3, 1], [2, 3], [1, 0], [0, 1]])
    triplets = np.array([[0, 1, 2], [3, 0, 1], [3, 2, 0], [1, 0, 3], [2, 1, 0]])
    weights = np.array([0.25, 1.25, 0.5, 0.75, 1.375])
    delta = 0.1875
    x = tensor(features, requires_grad=True)
    t = tensor(teacher, requires_grad=True)
    wt = tensor(weights, requires_grad=True)
    target_potentials = potentials(teacher, pairs, triplets, weights)
    relation_grads = {}
    for index, (key, fn, tuples) in enumerate([
        ("rkd_distance", target.rkd_distance, pairs), ("rkd_angle", target.rkd_angle, triplets),
    ]):
        def reference(arg):
            return weighted_huber(potentials(arg, pairs, triplets, weights)[index],
                                  target_potentials[index], weights, delta)
        relation_grads[key] = complex_step(reference, features)
        value = fn(x, t, torch.tensor(tuples, dtype=torch.long), weights=wt, delta=delta)
        terms[key] = value
        g, = torch.autograd.grad(value, x, retain_graph=True)
        # Scaling all student features cannot change the RKD potentials.
        metrics[key] = {"value_abs": error(value, reference(features), 2e-13),
                        "vjp_max_abs": error(g, relation_grads[key], 2e-13),
                        "scaling_direction_abs": error((g*x).sum(), 0., 2e-13)}
    coefficients = {"task": 0.375, "output_kd": 0.6875, "rkd_distance": 0.3125, "rkd_angle": 1.125}
    loss = target.combine_losses(terms, coefficients)
    alpha = 0.075
    optimizer = torch.optim.SGD([x, z], lr=alpha)
    loss.backward()
    optimizer.step()
    assert t.grad is None and tz.grad is None and wt.grad is None
    correct_x = features - alpha * sum(coefficients[k] * g for k, g in relation_grads.items())
    correct_z = scores - alpha * (coefficients["task"]*task_grad + coefficients["output_kd"]*kd_grad)
    metrics["combined_sgd"] = {"feature_max_abs": error(x, correct_x, 2e-13),
                               "logit_max_abs": error(z, correct_z, 2e-13),
                               "teacher_and_weight_gradients_absent": True}
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--producer-ref", default=PRODUCER)
    args = parser.parse_args()
    source = blob(args.producer_ref, "src/qrkd/baselines.py")
    target = types.ModuleType("reviewed_baselines")
    sys.modules[target.__name__] = target
    exec(compile(source, f"{args.producer_ref}:src/qrkd/baselines.py", "exec"), target.__dict__)
    print(json.dumps({"producer_code_ref": args.producer_ref, "source_sha256": hashlib.sha256(source).hexdigest(),
                      "independent_pair_fixture_commit": ORACLE, "torch": torch.__version__,
                      "numpy": np.__version__, "pair_families": signed_pair_pullbacks(target),
                      "losses": independent_losses(target)}, indent=2, sort_keys=True))
