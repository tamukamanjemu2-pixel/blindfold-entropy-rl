"""Generate publication-style figures for blindfold-entropy-rl."""

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.train import CONDITIONS

# Colorblind-friendly palette (Okabe-Ito inspired) and consistent labels.
STYLE: Dict[str, Dict[str, str]] = {
    "baseline": {
        "label": "Baseline (PPO)",
        "color": "#4C566A",
        "marker": "o",
        "linestyle": "--",
    },
    "blindfold": {
        "label": "Blindfold",
        "color": "#0072B2",
        "marker": "s",
        "linestyle": "-",
    },
    "blindfold_entropy": {
        "label": "Blindfold + State Entropy",
        "color": "#D55E00",
        "marker": "^",
        "linestyle": "-",
    },
}


def _configure_axes(ax: plt.Axes, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=10, loc="best")


def plot_training_curves(
    results_dir: Path, figures_dir: Path, env_name: str, seed: int
) -> Path:
    fig, ax = plt.subplots(figsize=(6.8, 4.4))

    for condition in CONDITIONS:
        metrics_path = results_dir / f"{env_name}_{condition}_s{seed}" / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing metrics file: {metrics_path}")
        with metrics_path.open("r") as f:
            data = json.load(f)

        steps_m = np.asarray(data["steps"], dtype=np.float64) / 1e6
        mean = np.asarray(data["eval_reward"], dtype=np.float64)
        std = np.asarray(data["eval_reward_std"], dtype=np.float64)
        style = STYLE[condition]

        ax.plot(
            steps_m,
            mean,
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=4.5,
            linewidth=2.0,
        )
        ax.fill_between(
            steps_m,
            mean - std,
            mean + std,
            color=style["color"],
            alpha=0.16,
            linewidth=0,
        )

    _configure_axes(
        ax,
        xlabel="Environment steps (millions)",
        ylabel="Evaluation return",
        title=f"In-Distribution Learning Curves ({env_name}, seed {seed})",
    )
    fig.tight_layout()
    out_path = figures_dir / "training_curves.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ood_noise_shift(results_dir: Path, figures_dir: Path) -> Path:
    summary_path = results_dir / "eval_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing evaluation summary: {summary_path}")
    with summary_path.open("r") as f:
        summary = json.load(f)

    noise_levels = np.asarray(summary["noise_levels"], dtype=np.float64)
    env_name = summary.get("env", "halfcheetah")
    seed = summary.get("seed", 0)
    num_episodes = summary.get("num_episodes", 16)

    fig, ax = plt.subplots(figsize=(6.8, 4.4))

    for condition in CONDITIONS:
        if condition not in summary["conditions"]:
            continue
        cond_data = summary["conditions"][condition]
        mean = np.asarray(cond_data["mean"], dtype=np.float64)
        std = np.asarray(cond_data["std"], dtype=np.float64)
        style = STYLE[condition]

        ax.plot(
            noise_levels,
            mean,
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=5.5,
            linewidth=2.0,
        )
        ax.fill_between(
            noise_levels,
            mean - std,
            mean + std,
            color=style["color"],
            alpha=0.16,
            linewidth=0,
        )

    _configure_axes(
        ax,
        xlabel="Test-time sensor noise std ($\\sigma$)",
        ylabel="Zero-shot evaluation return",
        title=f"Zero-Shot Robustness to Sensor Noise ({env_name}, n={num_episodes}, seed {seed})",
    )
    fig.tight_layout()
    out_path = figures_dir / "ood_noise_shift.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot training curves and OOD noise robustness figures."
    )
    parser.add_argument("--env", type=str, default="halfcheetah")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--figures_dir", type=str, default="figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train_fig = plot_training_curves(results_dir, figures_dir, args.env, args.seed)
    ood_fig = plot_ood_noise_shift(results_dir, figures_dir)
    print(f"Saved figures:\n  - {train_fig}\n  - {ood_fig}")


if __name__ == "__main__":
    main()
