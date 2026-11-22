"""Typed identity and target operators for the frozen C03 preparation."""

from dataclasses import dataclass
from itertools import combinations_with_replacement, permutations
import random

import torch

from qrkd import dense, features
from qrkd.comparative_design import seed_for
from qrkd.comparative_relations import prepare_rows


CONTROL_NAMES = ("true_teacher", "permuted_item", "training_mean", "fixed_random_teacher", "matched_gaussian")
SemanticKey = features.GroupKey | features.TokenKey


@dataclass(frozen=True)
class PairTape:
    keys: tuple[SemanticKey, ...]
    indices: tuple[tuple[int, int], ...]

    def __post_init__(self):
        n = len(self.keys)
        if not n or len(set(self.keys)) != n or any(
                not isinstance(k, (features.GroupKey, features.TokenKey)) for k in self.keys):
            raise ValueError("Expected unique typed semantic item keys")
        features.indexed_pairs(self.keys, self.indices)
        if not self.indices:
            raise ValueError("Require at least one registered ordered pair occurrence")

    @property
    def endpoints(self):
        return features.indexed_pairs(self.keys, self.indices)

    @property
    def canonical_support(self):
        return tuple(combinations_with_replacement(range(len(self.keys)), 2))

    def project(self, pairs=None):
        support = {pair: offset for offset, pair in enumerate(self.canonical_support)}
        return tuple(support[tuple(sorted(edge))] for edge in (self.indices if pairs is None else pairs))


@dataclass(frozen=True)
class FittedTargets:
    items: int
    collapsed: float
    mean: torch.Tensor
    covariance: torch.Tensor
    factor: torch.Tensor
    eigenvalues: torch.Tensor
    raw_eigenvalues: torch.Tensor


def fit_targets(bank, drawn, *, items, eigen_floor):
    """Fit a sample covariance preserving actual deterministic directions."""
    width = items * (items + 1) // 2
    if (bank.device.type != "cpu" or bank.dtype != torch.float64 or bank.ndim != 2
            or bank.shape[0] < 2 or bank.shape[1] != width or drawn.ndim != 2
            or drawn.shape[0] != len(bank) or drawn.shape[1] < 1
            or not torch.isfinite(bank).all() or not torch.isfinite(drawn).all()):
        raise ValueError("Expected paired finite FP64 training vectors and realized tuple values")
    constant = (bank == bank[:1]).all(0)
    mean = bank.mean(0)
    mean[constant] = bank[0, constant]
    centered = bank - mean
    covariance = centered.T @ centered / (len(bank)-1)
    values, eigenvectors = torch.linalg.eigh(covariance)
    if values.min().item() < -eigen_floor:
        raise ArithmeticError("Training covariance falls outside the expected PSD numerical tolerance")
    retained = torch.where(values > eigen_floor, values, torch.zeros_like(values))
    factor = eigenvectors * retained.sqrt().unsqueeze(0)
    factor[constant, :] = 0.0
    return FittedTargets(items, drawn.mean().item(), mean, covariance, factor, retained, values)


def derange(tape, study, paired_seed, optimizer_step, stream):
    n = len(tape.keys)
    if n == 1:
        return (0,)
    if n > 4:
        raise ValueError("The frozen item derangement is scoped to at most four native relation items")
    candidates = [p for p in permutations(range(n)) if all(index != value for index, value in enumerate(p))]
    generator = random.Random(seed_for(study, paired_seed, stream, optimizer_step))
    return generator.choice(candidates)


def gaussian_vector(fit, *, stream_seed):
    generator = torch.Generator(device="cpu").manual_seed(stream_seed)
    normals = torch.randn(fit.mean.shape, dtype=torch.float64, generator=generator)
    return fit.mean + fit.factor @ normals


@dataclass(frozen=True)
class Target:
    values: torch.Tensor
    source_order_indices: tuple[tuple[int, int], ...]
    metadata: dict


def _kernel(values, pairs, config, scale):
    options = dense.KernelSpec(config["n_qubits"], 1, "fidelity")
    index = torch.tensor(pairs, dtype=torch.long, device=values.device)
    return dense.pair_values(prepare_rows(values, scale), index, options)


@torch.no_grad()
def target_for(control, tape, true_bank, relation_bank, fit, cfg, *, seed, step, kernel_settings=None):
    """Build a fresh detached relation target from the named recipe."""
    if control not in CONTROL_NAMES:
        raise ValueError(f"Unknown frozen control: {control}")
    if tuple(true_bank.keys) != tape.keys or tuple(relation_bank.keys) != tape.keys:
        raise ValueError("A relation target bank differs from the typed item tape")
    config = cfg["mnist"] if kernel_settings is None else kernel_settings
    scale = config["input_scale"]
    source = tape.indices
    detail = {"teacher_relation_forward": 0, "teacher_relation_pairs": 0,
              "gaussian_coordinates_drawn": 0, "uses_true_teacher_batch_relations": False}
    if control == "training_mean":
        values = true_bank.values.new_full((len(source),), fit.collapsed)
    elif control == "matched_gaussian":
        if len(tape.keys) != fit.items:
            raise ValueError("Fit covariance basis cannot be reused with a different item count")
        stream = cfg["controls"][control]["seed_stream"]
        stream_seed = seed_for(cfg["packet"], seed, stream, step)
        raw = gaussian_vector(fit, stream_seed=stream_seed)
        values = raw[list(tape.project())].to(true_bank.values)
        detail.update({"gaussian_coordinates_drawn": len(raw), "stream_seed": stream_seed,
                       "canonical_support": tape.canonical_support, "raw_canonical_values": raw.tolist(),
                       "out_of_unit_interval_occurrences": int(((values < 0) | (values > 1)).sum().item())})
    else:
        bank = relation_bank if control == "fixed_random_teacher" else true_bank
        if control == "permuted_item":
            stream = cfg["controls"][control]["seed_stream"]
            p = derange(tape, cfg["packet"], seed, step, stream)
            source = tuple((p[i], p[j]) for i, j in tape.indices)
            detail.update({"item_permutation": p, "item_fixed_points": sum(i == j for i, j in enumerate(p)),
                           "unordered_retained_pair_occurrences": sum(
                               tuple(sorted(a)) == tuple(sorted(b)) for a, b in zip(tape.indices, source))})
        result = _kernel(bank.values.detach(), source, config, scale)
        values = result.values
        detail.update({"teacher_relation_forward": int(control == "fixed_random_teacher"),
                       "teacher_relation_pairs": len(source), "dense": result.metadata,
                       "uses_true_teacher_batch_relations": control != "fixed_random_teacher"})
    if values.shape != (len(tape.indices),) or values.requires_grad or not torch.isfinite(values).all():
        raise RuntimeError("Expected finite detached teacher targets for every ordered pair occurrence")
    return Target(values, source, detail)


def student_relation_values(bank, tape, config):
    if tuple(bank.keys) != tape.keys:
        raise ValueError("Live student feature correspondence differs from fixed typed endpoints")
    return _kernel(bank.values, tape.indices, config, config["input_scale"])


@torch.no_grad()
def canonical_teacher_vector(bank, tape, config):
    support = tape.canonical_support
    exact = _kernel(bank.values.double(), support, config, config["input_scale"]).values
    diagonal = torch.tensor([i == j for i, j in support], dtype=torch.bool, device=exact.device)
    gap = (exact[diagonal] - 1).abs().max().item()
    if gap > 1e-12:
        raise ArithmeticError("Fit-only R1 diagonal violates exact unit fidelity")
    exact[diagonal] = 1
    return exact, gap
