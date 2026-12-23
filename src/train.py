"""Train PPO agents on Brax HalfCheetah for blindfold-entropy-rl."""

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Sequence

import src.jax_compat  # noqa: F401 — patch JAX before Brax PPO import
import jax
from brax import envs
from brax.envs.wrappers import training
from brax.training.agents.ppo import train as ppo

from src.wrappers import BlindfoldWrapper, StateEntropyBonusWrapper

CONDITIONS = ("baseline", "blindfold", "blindfold_entropy")
DEFAULT_MASK_INDICES: Dict[str, List[int]] = {
    # Targets the last 3 high-frequency joint velocity channels on halfcheetah (obs_size=17).
    "halfcheetah": [14, 15, 16],
}

# Fixed PPO hyperparameters across all conditions for controlled comparisons.
NUM_EVALS = 10
EPISODE_LENGTH = 1000
ACTION_REPEAT = 1
BATCH_SIZE = 256
UNROLL_LENGTH = 10
NUM_MINIBATCHES = 8
NUM_UPDATES_PER_BATCH = 4
LEARNING_RATE = 3e-4
DISCOUNTING = 0.99
ENTROPY_COST = 1e-2
REWARD_SCALING = 1.0
KNN_K = 5


def get_mask_indices(env_name: str, obs_size: int) -> List[int]:
    """Return default blindfold mask indices validated against obs_size."""
    if env_name in DEFAULT_MASK_INDICES:
        return [idx for idx in DEFAULT_MASK_INDICES[env_name] if idx < obs_size]
    # Fallback: mask the trailing 3 observation dimensions.
    return list(range(max(0, obs_size - 3), obs_size))


def build_base_env(env_name: str) -> envs.Env:
    """Create a Brax environment (obs_size=17 on default halfcheetah)."""
    return envs.get_environment(env_name=env_name)


def build_envs(
    env_name: str,
    condition: str,
    entropy_coef: float,
    mask_indices: Sequence[int],
):
    """Build wrapped training and clean evaluation environments.

    Training wraps ``BlindfoldWrapper`` inside ``VmapWrapper`` (via
    ``training.wrap``) and applies ``StateEntropyBonusWrapper`` *outside*
    ``training.wrap`` so k-NN distances are computed across vectorized envs.
    ``eval_env`` never includes the state-entropy bonus so evaluation returns
    reflect the true task reward across all conditions.
    """
    base_train = build_base_env(env_name)
    base_eval = build_base_env(env_name)

    if condition in ("blindfold", "blindfold_entropy"):
        train_inner = BlindfoldWrapper(base_train, mask_indices=mask_indices)
        eval_inner = BlindfoldWrapper(base_eval, mask_indices=mask_indices)
    else:
        train_inner = base_train
        eval_inner = base_eval

    train_env = training.wrap(
        train_inner,
        episode_length=EPISODE_LENGTH,
        action_repeat=ACTION_REPEAT,
    )
    if condition == "blindfold_entropy":
        train_env = StateEntropyBonusWrapper(
            train_env,
            coef=entropy_coef,
            k=KNN_K,
        )

    eval_env = training.wrap(
        eval_inner,
        episode_length=EPISODE_LENGTH,
        action_repeat=ACTION_REPEAT,
    )
    return train_env, eval_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Brax PPO for blindfold-entropy-rl."
    )
    parser.add_argument("--env", type=str, default="halfcheetah")
    parser.add_argument("--condition", type=str, choices=CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--num_envs", type=int, default=512)
    parser.add_argument("--entropy_coef", type=float, default=0.05)
    parser.add_argument("--out_dir", type=str, default="results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    probe_env = build_base_env(args.env)
    obs_size = int(probe_env.observation_size)
    act_size = int(probe_env.action_size)
    mask_indices = (
        get_mask_indices(args.env, obs_size)
        if args.condition in ("blindfold", "blindfold_entropy")
        else []
    )

    run_dir = Path(args.out_dir) / f"{args.env}_{args.condition}_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_env, eval_env = build_envs(
        env_name=args.env,
        condition=args.condition,
        entropy_coef=args.entropy_coef,
        mask_indices=mask_indices,
    )

    print(
        f"Training env={args.env} (obs_size={obs_size}, act_size={act_size}) | "
        f"condition={args.condition} | seed={args.seed} | "
        f"timesteps={args.timesteps:,} | num_envs={args.num_envs} | "
        f"mask_indices={mask_indices} | "
        f"entropy_coef={args.entropy_coef if args.condition == 'blindfold_entropy' else 0.0} | "
        f"devices={jax.devices()}"
    )

    history: Dict[str, List[float]] = {
        "steps": [],
        "eval_reward": [],
        "eval_reward_std": [],
    }
    start_time = time.time()

    def progress_fn(num_steps: int, metrics: Dict[str, float]) -> None:
        reward = float(metrics.get("eval/episode_reward", 0.0))
        reward_std = float(metrics.get("eval/episode_reward_std", 0.0))
        history["steps"].append(int(num_steps))
        history["eval_reward"].append(reward)
        history["eval_reward_std"].append(reward_std)
        elapsed = time.time() - start_time
        print(
            f"  [step {int(num_steps):>9,}] "
            f"eval_reward={reward:8.2f} +/- {reward_std:6.2f} | "
            f"elapsed={elapsed:5.1f}s",
            flush=True,
        )

    _, params, _ = ppo.train(
        environment=train_env,
        eval_env=eval_env,
        wrap_env=False,
        num_timesteps=args.timesteps,
        num_evals=NUM_EVALS,
        episode_length=EPISODE_LENGTH,
        action_repeat=ACTION_REPEAT,
        normalize_observations=True,
        num_envs=args.num_envs,
        batch_size=BATCH_SIZE,
        unroll_length=UNROLL_LENGTH,
        num_minibatches=NUM_MINIBATCHES,
        num_updates_per_batch=NUM_UPDATES_PER_BATCH,
        learning_rate=LEARNING_RATE,
        discounting=DISCOUNTING,
        entropy_cost=ENTROPY_COST,
        reward_scaling=REWARD_SCALING,
        deterministic_eval=True,
        seed=args.seed,
        progress_fn=progress_fn,
    )

    host_params = jax.device_get(params)
    params_path = run_dir / "params.pkl"
    with params_path.open("wb") as f:
        pickle.dump(host_params, f)

    elapsed_total = time.time() - start_time
    payload = {
        "env": args.env,
        "condition": args.condition,
        "seed": args.seed,
        "timesteps": args.timesteps,
        "num_envs": args.num_envs,
        "entropy_coef": args.entropy_coef
        if args.condition == "blindfold_entropy"
        else 0.0,
        "knn_k": KNN_K if args.condition == "blindfold_entropy" else None,
        "obs_size": obs_size,
        "act_size": act_size,
        "mask_indices": mask_indices,
        "elapsed_seconds": round(elapsed_total, 2),
        **history,
    }
    metrics_path = run_dir / "metrics.json"
    with metrics_path.open("w") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved weights to {params_path} and metrics to {metrics_path}")


if __name__ == "__main__":
    main()
