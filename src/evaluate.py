"""Zero-shot evaluation under test-time sensor noise for blindfold-entropy-rl."""

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Sequence

import jax
import jax.numpy as jnp
from brax import envs
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from src.train import CONDITIONS, EPISODE_LENGTH, get_mask_indices
from src.wrappers import BlindfoldWrapper, SensorNoiseWrapper

NOISE_LEVELS: List[float] = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
NUM_EPISODES = 16


def load_policy_fn(params, obs_size: int, act_size: int):
    """Reconstruct a deterministic Brax PPO inference function from saved params."""
    ppo_network = ppo_networks.make_ppo_networks(
        observation_size=obs_size,
        action_size=act_size,
        preprocess_observations_fn=running_statistics.normalize,
    )
    make_policy = ppo_networks.make_inference_fn(ppo_network)
    # Brax PPO returns (normalizer_params, policy_params[, value_params]);
    # make_policy consumes (normalizer_params, policy_params).
    policy_params = params[:2] if isinstance(params, tuple) and len(params) >= 2 else params
    return make_policy(policy_params, deterministic=True)


def build_eval_env(
    env_name: str,
    condition: str,
    noise_std: float,
    mask_indices: Sequence[int],
) -> envs.Env:
    """Build test-time env with sensor noise applied before any blindfold mask."""
    env = envs.get_environment(env_name=env_name)
    env = SensorNoiseWrapper(env, noise_std=noise_std)
    if condition in ("blindfold", "blindfold_entropy"):
        env = BlindfoldWrapper(env, mask_indices=mask_indices)
    return env


def make_rollout_return_fn(env: envs.Env, policy_fn, episode_length: int):
    """Create a JIT-compiled, vectorized episode return evaluator.

    Masks out rewards accrued after the first ``done`` signal per episode.
    """

    def _single_episode(rng: jax.Array) -> jax.Array:
        reset_rng, act_rng = jax.random.split(rng)
        state = env.reset(reset_rng)
        init_carry = (
            state,
            act_rng,
            jnp.float32(0.0),
            jnp.float32(1.0),
        )

        def _scan_step(carry, _):
            curr_state, rng, total_reward, alive = carry
            rng, step_rng = jax.random.split(rng)
            action, _ = policy_fn(curr_state.obs, step_rng)
            next_state = env.step(curr_state, action)
            total_reward = total_reward + alive * next_state.reward
            alive = alive * (1.0 - next_state.done.astype(jnp.float32))
            return (next_state, rng, total_reward, alive), None

        (_, _, total_reward, _), _ = jax.lax.scan(
            _scan_step, init_carry, None, length=episode_length
        )
        return total_reward

    return jax.jit(jax.vmap(_single_episode))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained blindfold-entropy-rl policies under sensor noise."
    )
    parser.add_argument("--env", type=str, default="halfcheetah")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_episodes", type=int, default=NUM_EPISODES)
    parser.add_argument("--episode_length", type=int, default=EPISODE_LENGTH)
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--eval_seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    base_env = envs.get_environment(env_name=args.env)
    obs_size = int(base_env.observation_size)
    act_size = int(base_env.action_size)

    # Use identical RNG keys across conditions and noise levels for paired evaluation.
    episode_rngs = jax.random.split(
        jax.random.PRNGKey(args.eval_seed), args.num_episodes
    )

    summary: Dict[str, object] = {
        "env": args.env,
        "seed": args.seed,
        "num_episodes": args.num_episodes,
        "episode_length": args.episode_length,
        "eval_seed": args.eval_seed,
        "noise_levels": NOISE_LEVELS,
        "conditions": {},
    }

    for condition in CONDITIONS:
        run_dir = results_dir / f"{args.env}_{condition}_s{args.seed}"
        params_path = run_dir / "params.pkl"
        if not params_path.exists():
            raise FileNotFoundError(
                f"Missing trained weights for condition='{condition}': {params_path}"
            )

        with params_path.open("rb") as f:
            params = pickle.load(f)

        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            with metrics_path.open("r") as f:
                mask_indices = json.load(f).get(
                    "mask_indices",
                    get_mask_indices(args.env, obs_size)
                    if condition in ("blindfold", "blindfold_entropy")
                    else [],
                )
        else:
            mask_indices = (
                get_mask_indices(args.env, obs_size)
                if condition in ("blindfold", "blindfold_entropy")
                else []
            )

        policy_fn = load_policy_fn(params, obs_size=obs_size, act_size=act_size)

        means: List[float] = []
        stds: List[float] = []
        print(f"\nEvaluating condition={condition} (mask_indices={mask_indices})")
        for noise_std in NOISE_LEVELS:
            eval_env = build_eval_env(
                env_name=args.env,
                condition=condition,
                noise_std=noise_std,
                mask_indices=mask_indices,
            )
            rollout_return = make_rollout_return_fn(
                eval_env, policy_fn, episode_length=args.episode_length
            )
            returns = jax.device_get(rollout_return(episode_rngs))
            mean_ret = float(returns.mean())
            std_ret = float(returns.std())
            means.append(mean_ret)
            stds.append(std_ret)
            print(
                f"  noise_std={noise_std:4.2f} -> "
                f"return={mean_ret:8.2f} +/- {std_ret:6.2f}",
                flush=True,
            )

        summary["conditions"][condition] = {
            "mask_indices": mask_indices,
            "mean": means,
            "std": stds,
        }

    out_path = results_dir / "eval_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved evaluation summary to {out_path}")


if __name__ == "__main__":
    main()
