import csv
import json
import math
import platform
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import batch_at, evaluation_starts, load_data
from .models import make_model, real_parameter_count


@dataclass
class Config:
    data: str = "data/tinyshakespeare.txt"
    out: str = "runs/benchmark"
    models: tuple = ("quixer", "basic", "transformer")
    seeds: tuple = (0, 1, 2)
    steps: int = 1000
    batch_size: int = 32
    context: int = 16
    width: int = 32
    qubits: int = 4
    layers: int = 1
    degree: int = 3
    lr: float = 0.003
    eval_every: int = 100
    eval_windows: int = 1024
    device: str = "cpu"
    threads: int = 1

    def validate(self):
        for key in ("steps", "batch_size", "context", "width", "layers", "degree", "eval_every", "threads"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        if not 2 <= self.qubits <= 12:
            raise ValueError("qubits must be between 2 and 12 for this statevector benchmark")
        if self.eval_windows < 0 or not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("eval_windows must be nonnegative and lr must be positive and finite")
        if "transformer" in self.models and self.width % 2:
            raise ValueError("Transformer width must be divisible by 2")
        if not self.models or len(set(self.models)) != len(self.models):
            raise ValueError("Provide distinct model names")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or min(self.seeds) < 0:
            raise ValueError("Provide distinct, nonnegative seeds")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("Use cpu or cuda; MPS complex-state operations are not supported")


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, data, config):
    model.eval()
    starts = evaluation_starts(data, config.context, config.eval_windows)
    loss_sum = correct = probability_sum = inverse_probability_sum = 0.0
    minimum_probability = 1.0
    sync(config.device)
    begin = time.perf_counter()
    for offset in range(0, len(starts), config.batch_size):
        x, y = batch_at(data, starts[offset:offset + config.batch_size], config.context, config.device)
        logits, probability = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(-1) == y).sum().item()
        probability_sum += probability.sum().item()
        inverse_probability_sum += probability.reciprocal().sum().item()
        minimum_probability = min(minimum_probability, probability.min().item())
    sync(config.device)
    elapsed = time.perf_counter() - begin
    nll = loss_sum / len(starts)
    if not math.isfinite(nll):
        raise FloatingPointError("Nonfinite evaluation loss")
    return {"nll": nll, "perplexity": math.exp(nll), "bits_per_character": nll / math.log(2),
            "accuracy": correct / len(starts), "windows": len(starts),
            "mean_success_probability": probability_sum / len(starts),
            "min_success_probability": minimum_probability,
            "mean_inverse_success_probability": inverse_probability_sum / len(starts),
            "eval_seconds": elapsed, "predictions_per_second": len(starts) / elapsed}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run_one(name, seed, config, splits, metadata, destination):
    seed_all(seed)
    model = make_model(name, len(metadata["vocabulary"]), **{
        key: getattr(config, key) for key in ("context", "width", "qubits", "layers", "degree")
    }).to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.01)
    # A separate generator ensures identical training windows despite model-specific RNG use.
    generator = torch.Generator().manual_seed(seed + 100_000)
    folder = destination / f"{name}-seed{seed}"
    folder.mkdir()
    history = []
    initial = evaluate(model, splits["val"], config)
    best_nll, best_step = initial["nll"], 0

    def checkpoint(step):
        torch.save({"model": model.state_dict(), "model_name": name, "seed": seed,
                    "step": step, "config": asdict(config), "data": metadata}, folder / "best.pt")

    checkpoint(0)
    history.append({"step": 0, "train_nll": None, "val": initial})
    training_seconds = 0.0
    interval_loss = 0.0
    interval_count = 0
    for step in range(1, config.steps + 1):
        model.train()
        sync(config.device)
        begin = time.perf_counter()
        starts = torch.randint(len(splits["train"]) - config.context,
                               (config.batch_size,), generator=generator)
        x, y = batch_at(splits["train"], starts, config.context, config.device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss in {name}, seed {seed}, step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        sync(config.device)
        training_seconds += time.perf_counter() - begin
        interval_loss += loss.item()
        interval_count += 1
        if step % config.eval_every == 0 or step == config.steps:
            validation = evaluate(model, splits["val"], config)
            history.append({"step": step, "train_nll": interval_loss / interval_count, "val": validation})
            interval_loss = 0.0
            interval_count = 0
            if validation["nll"] < best_nll:
                best_nll, best_step = validation["nll"], step
                checkpoint(step)
            write_json(folder / "history.json", history)
            print(f"{name:11} seed={seed} step={step:5} val BPC={validation['bits_per_character']:.4f} "
                  f"p_success={validation['mean_success_probability']:.4f}", flush=True)
    saved = torch.load(folder / "best.pt", map_location=config.device, weights_only=True)
    model.load_state_dict(saved["model"])
    test = evaluate(model, splits["test"], config)
    result = {"model": name, "seed": seed, "parameters_real": real_parameter_count(model),
              "best_step": best_step, "best_val_nll": best_nll, "test": test,
              "training_seconds": training_seconds,
              "training_predictions_per_second": config.steps * config.batch_size / training_seconds,
              "training_targets_seen": config.steps * config.batch_size,
              "training_context_characters_seen": config.steps * config.batch_size * config.context}
    write_json(folder / "result.json", result)
    return result


def summarize(results):
    summary = {}
    for name in dict.fromkeys(r["model"] for r in results):
        rows = [r for r in results if r["model"] == name]
        summary[name] = {"seeds": len(rows), "parameters_real": rows[0]["parameters_real"]}
        for key in ("nll", "perplexity", "bits_per_character", "accuracy", "mean_success_probability"):
            values = [r["test"][key] for r in rows]
            summary[name][key] = {"mean": statistics.mean(values),
                                   "sample_std": statistics.stdev(values) if len(values) > 1 else None}
    return summary


def plot_results(destination, results):
    # Keep matplotlib caches inside the run directory on restricted machines.
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(destination / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name in dict.fromkeys(r["model"] for r in results):
        histories = [json.loads((destination / f"{name}-seed{r['seed']}" / "history.json").read_text())
                     for r in results if r["model"] == name]
        values = np.array([[h["val"]["bits_per_character"] for h in history] for history in histories])
        steps = [h["step"] for h in histories[0]]
        mean, std = values.mean(0), values.std(0, ddof=1) if len(values) > 1 else np.zeros(len(steps))
        line, = axes[0].plot(steps, mean, label=name)
        if len(values) > 1:
            axes[0].fill_between(steps, mean - std, mean + std, alpha=.15, color=line.get_color())
        rows = [r for r in results if r["model"] == name]
        axes[1].scatter([r["training_seconds"] for r in rows],
                        [r["test"]["bits_per_character"] for r in rows], label=name)
    axes[0].set(xlabel="Optimizer steps", ylabel="Validation bits / character", title="Mean ± sample standard deviation")
    axes[1].set(xlabel="Training seconds (excludes evaluation)", ylabel="Test bits / character", title="Best validation checkpoint; lower is better")
    for axis in axes:
        axis.legend()
        axis.grid(alpha=.2)
    fig.savefig(destination / "benchmark.png", dpi=160)
    plt.close(fig)


def run(config):
    config.validate()
    destination = Path(config.out)
    # Never combine a new run with an old run's checkpoints or metrics.
    destination.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    splits, metadata = load_data(config.data, config.context)
    write_json(destination / "config.json", asdict(config))
    write_json(destination / "data.json", metadata)
    write_json(destination / "environment.json", {"python": platform.python_version(),
               "torch": str(torch.__version__), "numpy": np.__version__, "platform": platform.platform(),
               "device": config.device, "threads": config.threads})
    results = []
    for seed in config.seeds:
        for name in config.models:
            results.append(run_one(name, seed, config, splits, metadata, destination))
            write_json(destination / "results.json", results)
    write_json(destination / "summary.json", summarize(results))
    flat = [{**{k: v for k, v in row.items() if k != "test"},
             **{f"test_{k}": v for k, v in row["test"].items()}} for row in results]
    with (destination / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    plot_results(destination, results)
    print(f"Results saved to {destination.resolve()}", flush=True)
    return results


@torch.no_grad()
def generate(checkpoint, prompt, length, temperature, seed):
    if not prompt or length < 0 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Provide a nonempty prompt, nonnegative length, and positive temperature")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    vocab = saved["data"]["vocabulary"]
    model = make_model(saved["model_name"], len(vocab), **{
        key: config[key] for key in ("context", "width", "qubits", "layers", "degree")
    })
    model.load_state_dict(saved["model"])
    model.eval()
    torch.set_num_threads(config["threads"])
    seed_all(seed)
    lookup = {char: i for i, char in enumerate(vocab)}
    tokens = [lookup.get(char, 0) for char in prompt]
    padding = lookup.get("\n", 0)
    output = prompt
    for _ in range(length):
        window = ([padding] * config["context"] + tokens)[-config["context"]:]
        logits, _ = model(torch.tensor([window]))
        sampled = torch.multinomial(torch.softmax(logits[0] / temperature, -1), 1).item()
        tokens.append(sampled)
        output += vocab[sampled]
    return output
