"""Check compact vision models using only pinned training files and an audited upstream model."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import struct
import subprocess

import numpy as np
import torch
from torch.nn import functional as F
from qrkd.features import ImageKey, image_features, indexed_pairs, pair_features
from qrkd.vision_models import build_vision_model


SEED = 20261122
DATA_HASHES = {
    "MNIST/raw/train-images-idx3-ubyte": "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
    "MNIST/raw/train-labels-idx1-ubyte": "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5",
    "cifar-10-batches-py/data_batch_1": "54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd",
}
MODEL_HASH = "dad90b32ed6886ee4aa1fbdb0647c2392e4f9ca4b08b8dcb3866c4cd6d3fa679"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pinned_file(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Digest mismatch for {path}")
    return data


def training_inputs(data_root):
    images, labels, cifar = [pinned_file(data_root / key, value) for key, value in DATA_HASHES.items()]
    assert struct.unpack(">4I", images[:16]) == (2051, 60000, 28, 28)
    assert struct.unpack(">2I", labels[:8]) == (2049, 60000)
    # CIFAR's distribution format is pickle. Deserialize only after checking the trusted digest.
    batch = pickle.loads(cifar, encoding="bytes")
    return {
        "mnist": (np.frombuffer(images, np.uint8, count=8*784, offset=16).reshape(8, 1, 28, 28),
                  np.frombuffer(labels, np.uint8, count=8, offset=8)),
        "cifar10": (batch[b"data"][:8].reshape(8, 3, 32, 32), batch[b"labels"][:8]),
    }


def upstream_models(root):
    path = root / "lib/models.py"
    pinned_file(path, MODEL_HASH)
    spec = importlib.util.spec_from_file_location("pinned_third_party_vision", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {"teacher": module.TeacherCNN, "student": module.StudentCNN}


def tensor_digest(tensor):
    return digest(tensor.detach().cpu().contiguous().numpy().tobytes())


def model_check(dataset, role, inputs, labels, upstream):
    torch.manual_seed(SEED)
    model = build_vision_model(dataset, role)
    logits, spatial = model.forward_features(inputs)
    weights = dict(model.named_parameters())
    count = sum(p.numel() for p in weights.values())
    targets = {"mnist": {"teacher": 6690, "student": 1725}, "cifar10": {"teacher": 277610, "student": 79946}}
    assert count == targets[dataset][role]
    assert tuple(logits.shape) == (8, 10) and tuple(spatial.shape) == (8, *model.feature_shape)
    class_grads = torch.autograd.grad(F.cross_entropy(logits, labels), list(weights.values()), retain_graph=True)
    tap_grads = torch.autograd.grad(spatial.square().mean(), list(weights.values()), allow_unused=True)
    class_norms = {key: float(grad.norm()) for key, grad in zip(weights, class_grads)}
    tap_norms = {key: None if grad is None else float(grad.norm()) for key, grad in zip(weights, tap_grads)}
    assert all(np.isfinite(norm) and norm > 0 for norm in class_norms.values())
    for key, norm in tap_norms.items():
        if key.startswith("trunk."):
            assert norm is not None and np.isfinite(norm) and norm > 0
        else:
            assert norm is None
    result = {
        "architecture_id": model.architecture_id, "feature_layer": model.feature_layer,
        "grid_id": model.grid_id, "input_chw": model.input_shape, "tap_nchw": list(spatial.shape),
        "trainable_count": count, "tensor_counts": {key: p.numel() for key, p in weights.items()},
        "tensor_sha256": {key: tensor_digest(p) for key, p in weights.items()},
        "logit_sha256": tensor_digest(logits), "feature_sha256": tensor_digest(spatial),
        "ce_grad_norms": class_norms, "tap_grad_norms": tap_norms,
    }
    torch.manual_seed(SEED)
    public = upstream[role](in_channels=1 if dataset == "mnist" else 3)
    result["third_party_parameter_count"] = sum(p.numel() for p in public.parameters())
    if dataset == "mnist":
        public_logits, dense = public(inputs)
        result["public_dense_feature_shape"] = list(dense.shape)
        result["third_party_max_logit_difference"] = float((public_logits - logits).abs().max().detach())
        assert torch.equal(public_logits, logits)
    return model, result


def pair_check(models, inputs, dataset, spatial_mode):
    keys = [ImageKey(f"{dataset}/train/{i}", "base") for i in range(8)]
    groups = [keys[i:i+2] for i in range(0, 8, 2)]
    def bank(role, rows, ids, partitions):
        model = models[role]
        values = model.forward_features(rows)[1]
        return image_features(values, ids, partitions, layer=model.feature_layer, grid_id=model.grid_id,
                              spatial=spatial_mode)
    teacher = bank("teacher", inputs, keys, groups)
    source = bank("student", inputs, keys, groups)
    reversed_bank = bank("student", inputs.flip(0), keys[::-1], groups[::-1])
    count = len(teacher.keys)
    pairs = indexed_pairs(teacher.keys, [(0, count-1), (count//3, count//2), (0, 0)])
    reference = pair_features(teacher, source, pairs)
    observed = pair_features(teacher, reversed_bank, pairs)
    assert torch.equal(reference.student, observed.student)
    assert observed.student.requires_grad and not observed.teacher.requires_grad
    gradient = torch.autograd.grad(observed.student.square().sum(), next(models["student"].trunk.parameters()))[0]
    assert torch.isfinite(gradient).all() and gradient.norm() > 0
    return {"eligible_objects": count, "pair_tensor_shape": list(observed.student.shape),
            "pair_tensor_sha256": tensor_digest(observed.student), "first_conv_grad_norm": float(gradient.norm()),
            "permuted_max_difference": float((reference.student - observed.student).abs().max().detach()),
            "teacher_requires_grad": observed.teacher.requires_grad}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    public = upstream_models(args.upstream)
    result = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "tracked_status": subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True),
        "torch": str(torch.__version__), "numpy": np.__version__, "device": "cpu", "seed": SEED,
        "train_rows": list(range(8)), "data_hashes": DATA_HASHES, "data_root": str(args.data),
        "upstream_root": str(args.upstream), "upstream_model_sha256": MODEL_HASH, "datasets": {},
        "local_module_git_blob_sha256": digest(subprocess.check_output(["git", "show", "HEAD:src/qrkd/vision_models.py"])),
    }
    tracked = json.loads(Path("workstreams/quantum_extensions/src001_sources.json").read_text(encoding="utf-8"))
    result["upstream_files"] = {}
    for artifact in ("lib/models.py", "tests/test_models.py", "configs/defaults.json"):
        expected = next(item["sha256"] for item in tracked["sources"] if item["path"] == "merlin/" + artifact)
        result["upstream_files"][artifact] = digest(pinned_file(args.upstream / artifact, expected))
    for dataset, (raw_images, raw_labels) in training_inputs(args.data).items():
        images = torch.tensor(raw_images.copy()).float().div_(255)
        labels = torch.tensor(np.array(raw_labels, copy=True), dtype=torch.long)
        models, details = {}, {}
        for role in ("teacher", "student"):
            models[role], details[role] = model_check(dataset, role, images, labels, public)
        details["group"] = pair_check(models, images, dataset, False)
        details["spatial"] = pair_check(models, images, dataset, True)
        result["datasets"][dataset] = details
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
