"""Render the one-seed WikiText-2 utility effects from signed Git blobs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


INPUTS = {
    "sparse": (
        "53aaead23eac5b2c068d1f78c8cc2def0c04fc6c",
        "workstreams/reviewer/language_efficiency/utility_return.json",
        "b0660f01743f37202f509cdbc2d0c6e41901d2ae9450eec15049ef39cd7fe7ae",
    ),
    "minilm": (
        "8c7ddfbf9b6031b9923e29f71f9a49760b0b4acd",
        "workstreams/reviewer/language_minilm/recovery_terminal_results.json",
        "be96b16bbe8febd5dcc1688f62458065ef03059933531b17098db5ebf5b7ffad",
    ),
    "coverage": (
        "26341190db6ae8e6d563e3fb894665825ae4655d",
        "workstreams/reviewer/language_coverage/results.json",
        "a318fae347d3b5980acc640c889abf7a5196671150339d5611ad06004bdc3f95",
    ),
}


def signed_json(root, name):
    commit, path, expected = INPUTS[name]
    raw = subprocess.check_output(
        ["git", "-C", str(root), "show", f"{commit}:{path}"]
    )
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected signed input bytes: {path}")
    return json.loads(raw)


def effects(root):
    sparse = signed_json(root, "sparse")["article_statistics"]
    minilm = signed_json(root, "minilm")["statistics"]
    coverage = signed_json(root, "coverage")["article_statistics"]
    if sparse["seed"] != 209837 or minilm["seed"] != 209837:
        raise ValueError("The signed sparse and MiniLM seed must be 209837")
    checks = [
        (
            "Sparse trig R1, λ=0.025",
            sparse["contrasts"]["registered_trig_r1 minus ordinary_kd"]["primary_population"],
        ),
        (
            "Sparse trig R1, λ=4",
            sparse["contrasts"]["candidate_trig_r1 minus ordinary_kd"]["primary_population"],
        ),
        (
            "All-window trig R1, λ=4",
            coverage["differences_expanded_minus_control"]["ordinary_kd"]["primary"],
        ),
        (
            "Causal MiniLMv2-style",
            minilm["contrasts"]["minilm minus ordinary_kd"]["primary_population"],
        ),
    ]
    rows = [("Ordinary KD", 0.0, None)]
    for label, record in checks:
        if (record["articles"], record["owned"]) != (28, 118080):
            raise ValueError(f"Unexpected primary population: {label}")
        delta = record["delta_nats_per_target"]
        low, high = record["descriptive_article_bootstrap_95"]
        if not low <= delta <= high:
            raise ValueError(f"Unexpected bootstrap ordering: {label}")
        rows.append((label, delta, (low, high)))
    return rows


def render(rows, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": True})
    fig, ax = plt.subplots(figsize=(8.4, 3.65))
    fig.subplots_adjust(left=0.285, right=0.875, bottom=0.22, top=0.78)
    fig.text(0.055, 0.935, "WikiText-2 development effects vs ordinary KD",
             color="#1d2935", fontsize=15, fontweight="bold", va="top")
    fig.text(0.055, 0.854, "Seed 209837 · 28 articles · 118,080 owned targets per arm",
             color="#4a5662", fontsize=9, va="top")
    fig.text(0.895, 0.80, "Δ NLL", color="#4a5662", fontsize=9, va="center")
    ax.axvspan(-0.02, 0.02, color="#e0edf4", zorder=0)
    ax.axvline(0, color="#30465b", linestyle="--", linewidth=1.1, zorder=2)
    ax.set_axisbelow(True)
    ax.xaxis.grid(color="#d8dde2", linewidth=0.6)
    for index, (_, delta, interval) in enumerate(rows):
        color = "#657586" if interval is None else "#0b6981"
        if interval is not None:
            low, high = interval
            ax.errorbar(delta, index, xerr=[[delta - low], [high - delta]],
                        fmt="none", color=color, linewidth=1.5, capsize=3, zorder=3)
        ax.scatter(delta, index, color=color, marker="s" if interval is None else "o",
                   s=32, zorder=4)
        label = "reference" if interval is None else f"{delta:+.5f}"
        ax.text(1.035, index, label, transform=ax.get_yaxis_transform(), clip_on=False,
                color="#30465b", fontsize=9, va="center")
    ax.set_yticks(range(len(rows)), [label for label, _, _ in rows])
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_xlim(-0.064, 0.064)
    ax.set_xticks([-0.06, -0.04, -0.02, 0, 0.02, 0.04, 0.06])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel("Candidate minus KD (nats/token) · lower is better", fontsize=9, labelpad=7)
    ax.tick_params(axis="both", labelsize=8.5, color="#a6b3be", labelcolor="#30465b")
    ax.tick_params(axis="y", length=0, pad=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#b7c1cb")
    fig.text(0.055, 0.05,
             "Band: ±0.02 nats/token. Bars: descriptive 95% whole-article bootstrap, one seed.",
             color="#4a5662", fontsize=8.4)
    fig.savefig(output, dpi=155, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="Git checkout with the signed source commits")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".png"))
    args = parser.parse_args()
    render(effects(args.root), args.output)


if __name__ == "__main__":
    main()
