"""Generate publication-style figures for blindfold-entropy-rl."""

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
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


def animate_ood_noise_shift(
    results_dir: Path, figures_dir: Path, fps: float = 2.0
) -> Path:
    """Animated GIF: zero-shot return vs sensor noise (README hero)."""
    summary_path = results_dir / "eval_summary.json"
    with summary_path.open("r") as f:
        summary = json.load(f)

    noise_levels = np.asarray(summary["noise_levels"], dtype=np.float64)
    env_name = summary.get("env", "halfcheetah")
    seed = summary.get("seed", 0)
    n = len(noise_levels)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_xlim(float(noise_levels.min()) - 0.02, float(noise_levels.max()) + 0.02)
    y_vals = [
        np.asarray(summary["conditions"][c]["mean"], dtype=np.float64)
        for c in CONDITIONS
        if c in summary["conditions"]
    ]
    y_max = max(float(np.max(v)) for v in y_vals) * 1.08
    ax.set_ylim(0.0, y_max)
    ax.set_xlabel("Test-time sensor noise σ", fontsize=11)
    ax.set_ylabel("Zero-shot return", fontsize=11)
    ax.set_title(
        f"Robustness under corrupted sensing ({env_name}, seed {seed})",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    artists = {}
    for condition in CONDITIONS:
        if condition not in summary["conditions"]:
            continue
        style = STYLE[condition]
        (line,) = ax.plot(
            [],
            [],
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=6,
            linewidth=2.4,
        )
        artists[condition] = (line, np.asarray(summary["conditions"][condition]["mean"]))

    ax.legend(frameon=False, fontsize=10, loc="best")

    def _update(frame: int):
        idx = frame + 1
        for condition, (line, mean) in artists.items():
            line.set_data(noise_levels[:idx], mean[:idx])
        return [line for line, _ in artists.values()]

    anim = FuncAnimation(fig, _update, frames=n, interval=int(1000 / fps), blit=True)
    out_path = figures_dir / "ood_robustness.gif"
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out_path


def animate_training_curves(
    results_dir: Path,
    figures_dir: Path,
    env_name: str,
    seed: int,
    fps: float = 2.5,
) -> Path:
    """Animated GIF: PPO eval return over environment steps."""
    series = {}
    y_max = 0.0
    for condition in CONDITIONS:
        metrics_path = results_dir / f"{env_name}_{condition}_s{seed}" / "metrics.json"
        with metrics_path.open("r") as f:
            data = json.load(f)
        steps_m = np.asarray(data["steps"], dtype=np.float64) / 1e6
        mean = np.asarray(data["eval_reward"], dtype=np.float64)
        series[condition] = (steps_m, mean)
        y_max = max(y_max, float(np.max(mean)))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_xlim(0.0, max(steps_m.max() for steps_m, _ in series.values()) * 1.02)
    ax.set_ylim(0.0, y_max * 1.08)
    ax.set_xlabel("Environment steps (millions)", fontsize=11)
    ax.set_ylabel("Evaluation return", fontsize=11)
    ax.set_title(
        f"Learning dynamics ({env_name}, seed {seed})",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    artists = {}
    n_frames = min(len(steps) for steps, _ in series.values())
    for condition, (steps_m, mean) in series.items():
        style = STYLE[condition]
        (line,) = ax.plot(
            [],
            [],
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=5,
            linewidth=2.2,
        )
        artists[condition] = (line, steps_m, mean)

    ax.legend(frameon=False, fontsize=10, loc="best")

    def _update(frame: int):
        idx = frame + 1
        for condition, (line, steps_m, mean) in artists.items():
            line.set_data(steps_m[:idx], mean[:idx])
        return [line for line, _, _ in artists.values()]

    anim = FuncAnimation(
        fig, _update, frames=n_frames, interval=int(1000 / fps), blit=True
    )
    out_path = figures_dir / "training_dynamics.gif"
    anim.save(out_path, writer=PillowWriter(fps=fps))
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
    parser.add_argument(
        "--gifs",
        action="store_true",
        help="Also render README animations (requires local metrics + eval_summary).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train_fig = plot_training_curves(results_dir, figures_dir, args.env, args.seed)
    ood_fig = plot_ood_noise_shift(results_dir, figures_dir)
    outputs = [train_fig, ood_fig]
    if args.gifs:
        try:
            outputs.append(
                animate_ood_noise_shift(results_dir, figures_dir)
            )
            outputs.append(
                animate_training_curves(
                    results_dir, figures_dir, args.env, args.seed
                )
            )
        except FileNotFoundError as exc:
            raise SystemExit(
                f"--gifs needs results/eval_summary.json and per-condition metrics.json: {exc}"
            ) from exc
    print("Saved figures:\n  - " + "\n  - ".join(str(p) for p in outputs))


if __name__ == "__main__":
    main()
