"""Plot completed paired optimizer runs without rerunning model training.

Requires matplotlib. Input is the directory containing adam.json and adamw.json
written by compare_optimizers.py. All labels and exported figures are in English.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = (
    ("train_loss", "Training loss", "Cross-entropy (nats / token)"),
    ("val_loss", "Validation loss", "Cross-entropy (nats / token)"),
    ("val_perplexity", "Validation perplexity", "Perplexity"),
)
COLORS = {"Adam": "#155eaa", "AdamW": "#c65814"}


def load_pair(directory: Path) -> tuple[dict, dict]:
    runs = []
    for name in ("adam", "adamw"):
        with (directory / f"{name}.json").open(encoding="utf-8") as stream:
            result = json.load(stream)
        if result.get("status") != "complete":
            raise ValueError(f"{name}: the experiment has not finished")
        rows = result["evaluations"]
        steps = [row["step"] for row in rows]
        if not rows or steps != sorted(set(steps)) or steps[0] != 0:
            raise ValueError(f"{name}: invalid evaluation step sequence")
        if steps[-1] != result["settings"]["steps"]:
            raise ValueError(f"{name}: final evaluation is missing")
        if not all(math.isfinite(row[key]) for row in rows for key, _, _ in METRICS):
            raise ValueError(f"{name}: metrics must be finite")
        for row in rows:
            if not math.isclose(row["val_perplexity"], math.exp(row["val_loss"]), rel_tol=1e-10):
                raise ValueError(f"{name}: perplexity is inconsistent with cross-entropy")
        runs.append(result)
    adam, adamw = runs
    if (adam["optimizer"], adamw["optimizer"]) != ("Adam", "AdamW"):
        raise ValueError("Expected Adam and AdamW results, in that order")
    if adam["initial_model_sha256"] != adamw["initial_model_sha256"]:
        raise ValueError("The runs started from different model parameters")
    if [row["step"] for row in adam["evaluations"]] != [row["step"] for row in adamw["evaluations"]]:
        raise ValueError("The runs use different evaluation steps")
    if adam["evaluations"][0] != adamw["evaluations"][0]:
        raise ValueError("The runs have different initial evaluation metrics")
    for key, value in adam["settings"].items():
        if key != "matrix_weight_decay" and value != adamw["settings"].get(key):
            raise ValueError(f"The runs use different settings: {key}")
    return adam, adamw


def style_axis(axis, title: str, ylabel: str) -> None:
    axis.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=12)
    axis.set_xlabel("Optimizer step", labelpad=8)
    axis.set_ylabel(ylabel, labelpad=8)
    axis.grid(axis="both", color="#dbe1e8", alpha=0.8, linewidth=0.6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#b4beca")
    axis.tick_params(colors="#384454")


def save_figure(figure, path: Path) -> None:
    figure.savefig(path.with_suffix(".png"), dpi=180, facecolor="white")
    figure.savefig(path.with_suffix(".svg"), facecolor="white", metadata={"Date": None})
    plt.close(figure)


def plot_pair(adam: dict, adamw: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelcolor": "#384454", "text.color": "#192534",
        "axes.facecolor": "white", "svg.fonttype": "none",
    })
    settings = adam["settings"]
    detail = (
        f"Peak LR {settings['peak_learning_rate']:.0e}  |  "
        f"{settings['warmup_steps']} warmup steps + cosine decay  |  "
        f"batch {settings['batch_size']} x {settings['block_size']} tokens  |  "
        f"seed {settings['seed']}"
    )
    note = (
        "Repeated toy corpus; validation content overlaps training content. "
        "One paired run does not establish generalization.\n"
        "Losses use fixed evaluation batches with dropout disabled. "
        "Perplexity = exp(mean token cross-entropy)."
    )
    steps = [row["step"] for row in adam["evaluations"]]
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    figure.subplots_adjust(left=0.06, right=0.985, bottom=0.24, top=0.70, wspace=0.31)
    figure.suptitle("GPT-2: Adam vs AdamW", x=0.06, y=0.955,
                   ha="left", fontsize=21, fontweight="bold")
    figure.text(0.06, 0.875, detail, fontsize=10.5, color="#526174")
    for axis, (metric, title, ylabel) in zip(axes, METRICS):
        for result in (adam, adamw):
            name = result["optimizer"]
            decay = result["settings"]["matrix_weight_decay"]
            values = [row[metric] for row in result["evaluations"]]
            axis.plot(steps, values, label=f"{name}, decay={decay:g}", color=COLORS[name],
                      linewidth=2.0, linestyle="-" if name == "Adam" else "--",
                      marker="o" if name == "Adam" else "s", markersize=3)
        style_axis(axis, title, ylabel)
        axis.set_xlim(steps[0], steps[-1])
        axis.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.055, 0.835),
                  ncol=2, frameon=False, handlelength=3)
    figure.text(0.06, 0.07, note, fontsize=9.5, color="#526174", linespacing=1.6)
    save_figure(figure, output / "optimizer_comparison")

    figure, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    figure.subplots_adjust(left=0.075, right=0.985, bottom=0.25, top=0.71, wspace=0.40)
    figure.suptitle("Paired differences: AdamW minus Adam", x=0.075, y=0.955,
                   ha="left", fontsize=20, fontweight="bold")
    figure.text(0.075, 0.875, "Below zero: lower metric for AdamW. Above zero: lower metric for Adam.",
                fontsize=10.5, color="#526174")
    for axis, (metric, title, ylabel) in zip(axes, METRICS):
        differences = [right[metric] - left[metric]
                       for left, right in zip(adam["evaluations"], adamw["evaluations"])]
        axis.axhline(0, color="#738090", linewidth=1, linestyle="--")
        axis.plot(steps, differences, color="#6c47a5", linewidth=2, marker="o", markersize=3)
        style_axis(axis, title, f"Difference in {ylabel.lower()}")
        axis.set_xlim(steps[0], steps[-1])
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)
        axis.text(0.02, 0.96, f"Final difference: {differences[-1]:+.6g}",
                  transform=axis.transAxes, fontsize=9, color="#6c47a5", va="top",
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 3})
    figure.text(0.075, 0.07, note, fontsize=9.5, color="#526174", linespacing=1.6)
    save_figure(figure, output / "optimizer_differences")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Directory containing completed adam.json and adamw.json")
    parser.add_argument("--output", type=Path, help="Figure directory; defaults to --input")
    args = parser.parse_args()
    try:
        adam, adamw = load_pair(args.input)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    output = args.output or args.input
    plot_pair(adam, adamw, output)
    print(f"Saved comparison and difference figures (PNG + SVG) to {output.resolve()}")


if __name__ == "__main__":
    main()
