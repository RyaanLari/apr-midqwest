"""Independent known-answer and finite-difference checks for BASE-001."""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import unittest
from importlib.metadata import PackageNotFoundError, version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qrkd.numerics import fidelity_kernel

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None
else:
    from qrkd.baselines import (
        KernelSpec, combine_losses, kernel_loss, kernel_values, output_kd,
        relation_loss, rkd_angle, rkd_distance, task_cross_entropy,
    )

CONFIG_PATH = ROOT / "configs/experiments/base_001_reference.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
FORWARD = CONFIG["tolerances"]["forward"]
FD_TOL = CONFIG["tolerances"]["finite_difference"]
METRICS = {}


def dot(left, right):
    return math.fsum(a * b for a, b in zip(left, right))


def cosine(left, right):
    norms = math.hypot(*left) * math.hypot(*right)
    return dot(left, right) / norms if norms else 0.0


def weighted_mean(values, weights):
    normalization = math.fsum(weights)
    if normalization == 0:
        return 0.0
    return math.fsum(value * weight for value, weight in zip(values, weights)) / normalization


def distances(features, pairs, weights):
    raw = [math.dist(features[i], features[j]) for i, j in pairs]
    mean = weighted_mean(raw, weights)
    return [value / mean if mean else 0.0 for value in raw]


def angle(features, triplet):
    left, center, right = (features[index] for index in triplet)
    return cosine(
        [value - base for value, base in zip(left, center)],
        [value - base for value, base in zip(right, center)],
    )


def relation(features, pair, family):
    i, j = pair
    left, right = features[i], features[j]
    name = family["name"]
    if name == "linear":
        return dot(left, right)
    if name == "gram_row":
        row = [dot(left, other) for other in features]
        return row[j] / math.hypot(*row) if any(row) else 0.0
    if name == "cosine":
        return cosine(left, right)
    if name == "rbf":
        return math.exp(-family["gamma"] * math.dist(left, right) ** 2)
    if name == "polynomial":
        return (family["gamma"] * dot(left, right) + family["offset"]) ** family["degree"]
    if name == "trig_r1":
        return fidelity_kernel(left, right, family["n_qubits"], repetitions=1)
    raise AssertionError(name)


def discrepancy(left, right, name, delta):
    residual = abs(left - right)
    if name == "squared":
        return residual * residual
    return residual**2 / 2 if residual <= delta else delta * (residual - delta / 2)


def log_probabilities(values, temperature):
    maximum = max(values)
    shifted = [(value - maximum) / temperature for value in values]
    log_partition = math.log(math.fsum(math.exp(value) for value in shifted))
    return [value - log_partition for value in shifted]


def scalar_ce(logits):
    valid = [
        -log_probabilities(prediction, 1)[label]
        for rows, labels, mask in zip(logits, CONFIG["labels"], CONFIG["valid_mask"])
        for prediction, label, keep in zip(rows, labels, mask) if keep
    ]
    return math.fsum(valid) / len(valid)


def scalar_unscaled_kl(student, teacher, temperature):
    per_prediction = []
    for source, target, mask in zip(student, teacher, CONFIG["valid_mask"]):
        for student_row, teacher_row, keep in zip(source, target, mask):
            if keep:
                a = log_probabilities(teacher_row, temperature)
                b = log_probabilities(student_row, temperature)
                per_prediction.append(math.fsum(math.exp(p) * (p - q) for p, q in zip(a, b)))
    return math.fsum(per_prediction) / len(per_prediction)


def point_gradient(function, point):
    shape = point.shape
    values = point.detach().flatten().tolist()
    step = CONFIG["fd_step"]
    expected = []
    for index in range(len(values)):
        lower, upper = values.copy(), values.copy()
        lower[index] -= step
        upper[index] += step
        low = torch.tensor(lower, dtype=torch.float64).reshape(shape).tolist()
        high = torch.tensor(upper, dtype=torch.float64).reshape(shape).tolist()
        expected.append((function(high) - function(low)) / (2 * step))
    return expected


@unittest.skipIf(torch is None, "BASE-001 numerical checks require optional CPU PyTorch")
class BaselineReferences(unittest.TestCase):
    def setUp(self):
        self.student = self.tensor("student_features", requires_grad=True)
        self.teacher = self.tensor("teacher_features", requires_grad=True)
        self.logits = self.tensor("student_logits", requires_grad=True)
        self.teacher_logits = self.tensor("teacher_logits", requires_grad=True)
        self.labels = self.tensor("labels", dtype=torch.long)
        self.mask = self.tensor("valid_mask", dtype=torch.bool)
        self.pairs = self.tensor("pairs", dtype=torch.long)
        self.weights = self.tensor("pair_weights", requires_grad=True)
        self.delta = CONFIG["delta"]

    @staticmethod
    def tensor(key, *, requires_grad=False, dtype=None):
        return torch.tensor(
            CONFIG[key], dtype=dtype or torch.float64, requires_grad=requires_grad,
        )

    def compare(self, name, actual, expected, tolerance=FORWARD):
        actual = torch.as_tensor(actual, dtype=torch.float64).detach().flatten()
        expected = torch.as_tensor(expected, dtype=torch.float64).detach().flatten()
        self.assertEqual(actual.shape, expected.shape, name)
        error = (actual - expected).abs()
        METRICS[name] = {
            "actual": [value if math.isfinite(value) else str(value) for value in actual.tolist()],
            "reference": expected.tolist(),
            "max_abs_error": error.max().item() if error.numel() and error.isfinite().all() else None,
            "atol": tolerance,
            "rtol": tolerance,
        }
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance, msg=name)

    def check_loss(self, name, loss, point, reference, *fixed):
        self.compare(f"{name}_value", loss, reference(point.tolist()))
        grads = torch.autograd.grad(loss, (point, *fixed), allow_unused=True)
        self.assertTrue(all(gradient is None for gradient in grads[1:]), name)
        self.compare(f"{name}_gradient", grads[0], point_gradient(reference, point), FD_TOL)
        self.assertGreater(grads[0].abs().max().item(), 1e-6, name)

    def test_prediction_terms_and_masks(self):
        temperature = CONFIG["temperature"]
        self.check_loss("task", task_cross_entropy(self.logits, self.labels, self.mask), self.logits, scalar_ce)
        teacher = self.teacher_logits.tolist()

        def ref(student):
            return temperature**2 * scalar_unscaled_kl(student, teacher, temperature)

        kd = output_kd(self.logits, self.teacher_logits, temperature=temperature, valid_mask=self.mask)
        self.check_loss("output_kd", kd, self.logits, ref, self.teacher_logits)
        for loss in (
            task_cross_entropy(self.logits, self.labels, torch.zeros_like(self.mask)),
            output_kd(self.logits, self.teacher_logits, temperature=temperature, valid_mask=torch.zeros_like(self.mask)),
        ):
            self.assertEqual(loss.item(), 0.0)
            self.assertTrue((torch.autograd.grad(loss, self.logits)[0] == 0).all())
        ignored = self.logits.detach().clone()
        ignored[~self.mask] = math.nan
        self.compare("task_ignores_nonfinite_padding", task_cross_entropy(ignored, self.labels, self.mask), scalar_ce(self.logits.tolist()))
        self.compare("kd_ignores_nonfinite_padding", output_kd(
            ignored, self.teacher_logits, temperature=temperature, valid_mask=self.mask,
        ), ref(self.logits.tolist()))
        with self.assertRaisesRegex(ValueError, "Every valid label"):
            task_cross_entropy(self.logits, self.labels)

    def test_saturated_logits_float32(self):
        student = torch.tensor([[10000.0, -10000.0]], requires_grad=True)
        teacher = torch.tensor([[-10000.0, 10000.0]], requires_grad=True)
        ce = task_cross_entropy(student, torch.tensor([1]))
        kd = output_kd(student, teacher, temperature=2.0)
        tol = CONFIG["tolerances"]["float32"]
        self.compare("float32_saturated_ce", ce, 20000.0, tol)
        self.compare("float32_saturated_ce_gradient", torch.autograd.grad(ce, student)[0], [1.0, -1.0], tol)
        self.compare("float32_saturated_kd", kd, 40000.0, tol)
        grad, fixed = torch.autograd.grad(kd, (student, teacher), allow_unused=True)
        self.compare("float32_saturated_kd_gradient", grad, [2.0, -2.0], tol)
        self.assertIsNone(fixed)

    def test_kernel_values_vjps_losses_and_permutations(self):
        pairs = CONFIG["pairs"]
        weights = CONFIG["pair_weights"]
        perm = torch.tensor([2, 0, 3, 1])
        remapped = torch.argsort(perm)[self.pairs]
        cotangent = self.tensor("pair_cotangents")
        for family in CONFIG["kernels"]:
            name = family["name"]
            with self.subTest(name=name):
                spec = KernelSpec(**family)
                values = kernel_values(self.student, self.pairs, spec)
                self.compare(f"{name}_ordered_values", values, [relation(self.student.tolist(), pair, family) for pair in pairs])
                gradient = torch.autograd.grad(values, self.student, cotangent)[0]

                def scalar_projection(features):
                    return dot([relation(features, pair, family) for pair in pairs], CONFIG["pair_cotangents"])

                self.compare(f"{name}_vjp", gradient, point_gradient(scalar_projection, self.student), FD_TOL)
                self.compare(f"{name}_common_row_permutation",
                             kernel_values(self.student[perm], remapped, spec), values)
                self.assertEqual(values[0].item(), values[2].item())
                method = "squared" if name == "gram_row" else "huber"
                reference_teacher = [relation(self.teacher.tolist(), pair, family) for pair in pairs]

                def scalar_loss(features):
                    return weighted_mean([
                        discrepancy(relation(features, pair, family), target, method, self.delta)
                        for pair, target in zip(pairs, reference_teacher)
                    ], weights)

                loss = kernel_loss(self.student, self.teacher, self.pairs, spec, weights=self.weights,
                                   discrepancy=method, delta=self.delta)
                self.check_loss(f"{name}_alignment", loss, self.student, scalar_loss, self.teacher, self.weights)
                self.compare(f"{name}_loss_common_row_permutation",
                             kernel_loss(self.student[perm], self.teacher[perm], remapped, spec,
                                         weights=self.weights, discrepancy=method, delta=self.delta), loss)

    def test_kernel_invariants_and_full_gram_context(self):
        pairs = torch.cartesian_prod(torch.arange(4), torch.arange(4))
        matrices = {}
        for family in CONFIG["kernels"]:
            name = family["name"]
            matrix = kernel_values(self.student, pairs, KernelSpec(**family)).reshape(4, 4)
            matrices[name] = matrix
            if name != "gram_row":
                self.compare(f"{name}_symmetric", matrix, matrix.T)
                minimum = torch.linalg.eigvalsh(matrix).min().item()
                METRICS[f"{name}_min_eigenvalue"] = minimum
                self.assertGreaterEqual(minimum, -FORWARD)
        for name in ("cosine", "rbf", "trig_r1"):
            self.compare(f"{name}_unit_diagonal", matrices[name].diagonal(), [1.0] * 4)
        self.assertFalse(torch.allclose(matrices["gram_row"], matrices["gram_row"].T))
        full_gram = kernel_values(self.student, torch.tensor([[0, 1]]), KernelSpec("gram_row"))
        full_grad = torch.autograd.grad(full_gram.sum(), self.student)[0]
        METRICS["gram_unselected_row_grad"] = full_grad[2].tolist()
        self.assertGreater(full_grad[2].abs().max().item(), 1e-6)
        changed = self.student.detach().clone()
        changed[0, 0] += 0.75
        changed[0, 2] -= 0.75
        self.compare("trig_grouped_shift_invariance", kernel_values(changed, pairs, KernelSpec("trig_r1", n_qubits=2)),
                     matrices["trig_r1"])
        single = torch.tensor([[0.0], [math.pi / 2], [math.pi]], dtype=torch.float64, requires_grad=True)
        values = kernel_values(single, torch.tensor([[1, 0], [2, 0]]), KernelSpec("trig_r1", n_qubits=1))
        self.compare("trig_one_qubit_known_values", values, [0.5, 0.0])
        grad = torch.autograd.grad(values[0], single)[0]
        self.compare("trig_one_qubit_known_gradient", grad, [0.5, -0.5, 0.0])

    def rkd_checks(self):
        student_features, teacher_features = self.student, self.teacher
        cases = (
            ("rkd_distance", rkd_distance, "distance_pairs", "distance_weights"),
            ("rkd_angle", rkd_angle, "triplets", "triplet_weights"),
        )
        for name, implementation, tuple_key, weight_key in cases:
            tuples = self.tensor(tuple_key, dtype=torch.long)
            weights = self.tensor(weight_key, requires_grad=True)
            tuple_list, weight_list = CONFIG[tuple_key], CONFIG[weight_key]

            def potential(features, name=name, tuple_list=tuple_list, weight_list=weight_list):
                if name == "rkd_distance":
                    return distances(features, tuple_list, weight_list)
                return [angle(features, triple) for triple in tuple_list]

            target = potential(teacher_features.tolist())

            def reference(features, potential=potential, target=target, weight_list=weight_list):
                return weighted_mean([
                    discrepancy(a, b, "huber", self.delta)
                    for a, b in zip(potential(features), target)
                ], weight_list)

            loss = implementation(student_features, teacher_features, tuples, weights=weights, delta=self.delta)
            yield name, loss, reference, weights, implementation, tuples

    def test_rkd_loss_and_normalization_gradients(self):
        permutation = torch.tensor([1, 3, 2, 0])
        for name, loss, reference, weights, implementation, tuples in self.rkd_checks():
            self.check_loss(name, loss, self.student, reference, self.teacher, weights)
            mapped = torch.argsort(permutation)[tuples]
            permuted = implementation(self.student[permutation], self.teacher[permutation], mapped,
                                      weights=weights, delta=self.delta)
            self.compare(f"{name}_common_row_permutation", permuted, loss)
            scaled = implementation(2.7 * self.student, self.teacher, tuples, weights=weights, delta=self.delta)
            self.compare(f"{name}_positive_scale_invariance", scaled, loss)

    def test_zero_representations_duplicates_and_empty_pairs(self):
        zero = torch.zeros_like(self.student, requires_grad=True)
        nonzero = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=torch.float64, requires_grad=True)
        fixed = torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, 0.0]], dtype=torch.float64, requires_grad=True)
        pairs = torch.tensor([[0, 1], [0, 2], [1, 2]])
        triplet = torch.tensor([[0, 1, 2]])
        cosine_value = kernel_values(nonzero, pairs, KernelSpec("cosine"))
        self.compare("zero_cosine", cosine_value, [0.0] * 3)
        self.compare("zero_cosine_gradient", torch.autograd.grad(cosine_value.sum(), nonzero)[0], [0.0] * 6)
        angle_loss = rkd_angle(nonzero, fixed, triplet)
        self.compare("duplicate_angle_loss", angle_loss, 0.25)
        self.compare("duplicate_angle_gradient", torch.autograd.grad(angle_loss, nonzero)[0], [0.0] * 6)
        distance_loss = rkd_distance(nonzero, fixed, pairs)
        expected_distances = distances(fixed.tolist(), pairs.tolist(), [1.0] * 3)
        expect = weighted_mean([discrepancy(a, b, "huber", 1.0) for a, b in zip([0.0, 1.5, 1.5], expected_distances)], [1.0] * 3)
        self.compare("duplicate_distance_included_in_mean", distance_loss, expect)
        self.assertTrue(torch.autograd.grad(distance_loss, nonzero)[0].isfinite().all())
        for name, loss in (
            ("all_collapsed_distance", rkd_distance(zero, self.teacher, self.pairs[self.pairs[:, 0] != self.pairs[:, 1]])),
            ("all_collapsed_angle", rkd_angle(zero, self.teacher, triplet)),
            ("all_zero_weights", kernel_loss(zero, self.teacher, self.pairs, KernelSpec("rbf"), weights=torch.zeros_like(self.weights))),
            ("empty_distance", rkd_distance(zero, self.teacher, self.pairs[:0])),
            ("empty_angle", rkd_angle(zero, self.teacher, triplet[:0])),
            ("empty_trig", kernel_loss(zero, self.teacher, self.pairs[:0], KernelSpec("trig_r1", n_qubits=2))),
        ):
            self.assertTrue(math.isfinite(loss.item()), name)
            if name.startswith("empty") or name == "all_zero_weights":
                self.assertEqual(loss.item(), 0.0, name)
            self.compare(f"{name}_gradient", torch.autograd.grad(loss, zero)[0], [0.0] * zero.numel())
        with self.assertRaisesRegex(ValueError, "distinct"):
            rkd_angle(zero, self.teacher, torch.tensor([[0, 1, 1]]))
        with self.assertRaisesRegex(ValueError, "distinct"):
            rkd_distance(zero, self.teacher, torch.tensor([[0, 0]]))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            relation_loss(torch.ones(1), torch.zeros(1), weights=torch.tensor([-1.0]))
        with self.assertRaisesRegex(ValueError, "divisible"):
            kernel_values(self.student, self.pairs, KernelSpec("trig_r1", n_qubits=3))

    def test_effective_coefficients_and_optimizer_update(self):
        temperature = CONFIG["temperature"]
        coefficients = CONFIG["coefficients"]
        method = next(family for family in CONFIG["kernels"] if family["name"] == "rbf")
        target = [relation(self.teacher.tolist(), p, method) for p in CONFIG["pairs"]]
        kd_teacher = self.teacher_logits.tolist()

        def reference_kd(logits):
            return CONFIG["expected_raw_kl_coefficient"] * scalar_unscaled_kl(logits, kd_teacher, temperature)

        def reference_relation(features):
            values = [relation(features, pair, method) for pair in CONFIG["pairs"]]
            return weighted_mean([
                discrepancy(a, b, "huber", self.delta) for a, b in zip(values, target)
            ], CONFIG["pair_weights"])

        rkd = {name: (loss, reference) for name, loss, reference, *_ in self.rkd_checks()}
        terms = {
            "task": task_cross_entropy(self.logits, self.labels, self.mask),
            "output_kd": output_kd(self.logits, self.teacher_logits, temperature=temperature, valid_mask=self.mask),
            "rkd_distance": rkd["rkd_distance"][0],
            "rkd_angle": rkd["rkd_angle"][0],
            "relation": kernel_loss(self.student, self.teacher, self.pairs, KernelSpec(**method),
                                    weights=self.weights, delta=self.delta),
        }

        def reference_on_logits(logits):
            return coefficients["task"] * scalar_ce(logits) + reference_kd(logits)

        def reference_on_features(features):
            return math.fsum(
                coefficients[name] * fn(features)
                for name, fn in (
                    ("rkd_distance", rkd["rkd_distance"][1]),
                    ("rkd_angle", rkd["rkd_angle"][1]),
                    ("relation", reference_relation),
                )
            )

        combined = combine_losses(terms, coefficients)
        self.compare("combined_objective", combined, reference_on_logits(self.logits.tolist()) + reference_on_features(self.student.tolist()))
        self.compare("raw_kl_multiplier", coefficients["output_kd"] * temperature**2, CONFIG["expected_raw_kl_coefficient"])
        lr = CONFIG["step_size"]
        expected = {}
        for name, parameter, fn in (
            ("logits", self.logits, reference_on_logits), ("features", self.student, reference_on_features),
        ):
            derivative = point_gradient(fn, parameter)
            expected[name] = [
                value - lr * gradient for value, gradient in zip(parameter.detach().flatten().tolist(), derivative)
            ]
        optimizer = torch.optim.SGD([self.logits, self.student], lr=lr)
        combined.backward()
        optimizer.step()
        self.assertIsNone(self.teacher.grad)
        self.assertIsNone(self.teacher_logits.grad)
        self.assertIsNone(self.weights.grad)
        self.compare("sgd_logits", self.logits, expected["logits"], FD_TOL)
        self.compare("sgd_features", self.student, expected["features"], FD_TOL)

    def test_detached_negative_control_and_zero_coefficient(self):
        relation_term = kernel_loss(self.student, self.teacher, self.pairs, KernelSpec("linear"))
        live = torch.autograd.grad(relation_term, self.student)[0]
        detached = relation_term.detach().requires_grad_()
        unused = torch.autograd.grad(detached, self.student, allow_unused=True)[0]
        METRICS["detached_negative_control"] = {"live_gradient_norm": live.norm().item(), "detached_has_gradient": unused is not None}
        self.assertGreater(live.norm().item(), 1e-6)
        self.assertIsNone(unused)
        task = self.logits.sum()
        inactive = torch.tensor(float("nan"), requires_grad=True)
        total = combine_losses({"task": task, "relation": inactive}, {"task": 1.0, "relation": 0.0})
        self.compare("zero_coefficient_omits_inactive_term", total, task)
        self.assertIsNone(torch.autograd.grad(total, inactive, allow_unused=True)[0])
        with self.assertRaisesRegex(ValueError, "Active coefficient"):
            combine_losses({"task": task}, {"relation": 0.5})
        with self.assertRaisesRegex(ValueError, "Loss keys"):
            combine_losses({"task": task}, {"task": 1.0, "not_a_loss": 0.2})


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def git(*arguments):
    return subprocess.check_output(["git", *arguments], cwd=ROOT, text=True).strip()


def environment():
    packages = {}
    for name in ("torch", "numpy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "interpreter": sys.executable,
        "python": sys.version,
        "packages": packages,
        "torch_runtime": torch.__version__,
        "host": platform.platform(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
        "torch_intraop_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "execution_device": "cpu",
    }


def run_evidence(directory):
    if torch is None:
        raise RuntimeError("An evidence run requires CPU PyTorch")
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(1)
    directory.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    commit = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(BaselineReferences)
    )
    wall_seconds = time.perf_counter() - wall_start
    cpu_seconds = time.process_time() - cpu_start
    finished = datetime.now(timezone.utc).isoformat()
    print(stream.getvalue(), end="")
    (directory / "checks.txt").write_text(stream.getvalue(), encoding="utf-8")
    write_json(directory / "metrics.json", METRICS)
    write_json(directory / "environment.json", environment())
    inputs = [CONFIG_PATH, ROOT / "tests/test_baselines.py", ROOT / "src/qrkd/baselines.py",
              ROOT / "src/qrkd/numerics.py", ROOT / "research/protocols/BASE-001_v1.md"]
    artifact_names = ("checks.txt", "metrics.json", "environment.json")
    correctness_passed = result.wasSuccessful() and not result.skipped
    write_json(directory / "manifest.json", {
        "schema_version": "1.0",
        "run_id": directory.name,
        "task_id": "BASE-001",
        "question_ids": ["C01", "C02"],
        "attempt_id": CONFIG["attempt_id"],
        "protocol_id": CONFIG["protocol_id"],
        "phase": "numerical_correctness",
        "evidence_category": "numerical check",
        "code_commit": commit,
        "dirty_status": dirty or None,
        "inputs_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in inputs},
        "fixture_id": "base_001_reference",
        "dataset_tokenizer_and_models": None,
        "seeds": [],
        "precision": CONFIG["dtype"],
        "float32_exceptions": ["saturated_logits"],
        "command": [sys.executable, "-X", "utf8", *sys.argv],
        "cwd": str(Path.cwd()),
        "artifact_sha256": {name: file_hash(directory / name) for name in artifact_names},
        "execution": {
            "started_at": started,
            "finished_at": finished,
            "pid": os.getpid(),
            "status": "passed" if correctness_passed else "failed",
            "exit_status": 0 if correctness_passed else 1,
            "tests_run": result.testsRun,
            "skipped": len(result.skipped),
            "failures": len(result.failures),
            "errors": len(result.errors),
            "wall_seconds": wall_seconds,
            "process_cpu_seconds": cpu_seconds,
            "peak_memory_bytes": None,
        },
        "resources": {"device": "cpu", "torch_intraop_threads": CONFIG["threads"], "torch_interop_threads": 1},
        "scope": "Synthetic deterministic baseline value, gradient and single optimizer-step verification",
    })
    return 0 if correctness_passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    raise SystemExit(run_evidence(parser.parse_args().evidence_dir.resolve()))
