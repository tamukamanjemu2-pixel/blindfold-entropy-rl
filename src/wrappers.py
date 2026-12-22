"""Custom JAX/Brax wrappers for blindfolding, state-entropy bonuses, and sensor noise."""

from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from brax import envs
from brax.envs.base import Wrapper


class BlindfoldWrapper(Wrapper):
    """Zeroes out selected observation dimensions in reset and step.

    Implements the observation-masking idea from Mutti et al.,
    "Blindfolded Experts Generalize Better: Insights from Robotic Manipulation
    and Videogames" (NeurIPS 2025 Oral).
    """

    def __init__(self, env: envs.Env, mask_indices: Sequence[int]):
        super().__init__(env)
        obs_size = int(self.env.observation_size)
        self.mask_indices = tuple(int(i) for i in mask_indices)
        for idx in self.mask_indices:
            if idx < 0 or idx >= obs_size:
                raise ValueError(
                    f"mask index {idx} is out of bounds for observation_size={obs_size}."
                )
        mask = np.ones((obs_size,), dtype=np.float32)
        if self.mask_indices:
            mask[list(self.mask_indices)] = 0.0
        self._mask_np = mask

    def _apply_mask(self, obs: jax.Array) -> jax.Array:
        return obs * jnp.asarray(self._mask_np, dtype=obs.dtype)

    def reset(self, rng: jax.Array) -> envs.State:
        state = self.env.reset(rng)
        return state.replace(obs=self._apply_mask(state.obs))

    def step(self, state: envs.State, action: jax.Array) -> envs.State:
        next_state = self.env.step(state, action)
        return next_state.replace(obs=self._apply_mask(next_state.obs))


class StateEntropyBonusWrapper(Wrapper):
    """Adds a batched k-NN state-entropy reward bonus across vectorized envs.

    Computes ``coef * log(1 + d_k)`` where ``d_k`` is each environment's
    Euclidean distance to its k-th nearest neighbor observation in the batch,
    using ``jax.lax.top_k``. Falls back to 0 when observations are unbatched
    or ``batch_size <= k``.

    Note: Wrap *outside* ``brax.envs.wrappers.training.wrap`` (i.e. outside
    ``VmapWrapper``) so ``next_state.obs`` carries the batch dimension.
    """

    def __init__(
        self,
        env: envs.Env,
        coef: float = 0.05,
        k: int = 5,
        eps: float = 1e-6,
    ):
        super().__init__(env)
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        self.coef = float(coef)
        self.k = int(k)
        self.eps = float(eps)

    def _entropy_bonus(self, obs: jax.Array, reward: jax.Array) -> jax.Array:
        if obs.ndim < 2 or obs.shape[0] <= self.k:
            return jnp.zeros_like(reward)

        batch_size = obs.shape[0]
        flat = obs.reshape((batch_size, -1)).astype(jnp.float32)

        # Memory-efficient squared pairwise distances via Gram matrix.
        norms = jnp.sum(flat * flat, axis=-1, keepdims=True)
        sq_dist = jnp.maximum(norms + norms.T - 2.0 * (flat @ flat.T), 0.0)
        dist = jnp.sqrt(sq_dist + self.eps)

        # Exclude self-distances on the diagonal so self is never a neighbor.
        eye = jnp.eye(batch_size, dtype=jnp.bool_)
        dist = jnp.where(eye, jnp.float32(1e9), dist)

        # top_k returns largest values; negate to find k smallest distances.
        neg_topk, _ = jax.lax.top_k(-dist, self.k)
        d_k = -neg_topk[:, -1]
        bonus = self.coef * jnp.log1p(d_k)
        return jax.lax.stop_gradient(bonus.astype(reward.dtype))

    def step(self, state: envs.State, action: jax.Array) -> envs.State:
        next_state = self.env.step(state, action)
        bonus = self._entropy_bonus(next_state.obs, next_state.reward)
        return next_state.replace(reward=next_state.reward + bonus)


class SensorNoiseWrapper(Wrapper):
    """Test-time wrapper injecting i.i.d. Gaussian noise into observations.

    Uses ``jax.random.fold_in`` on the step index for reproducible, stateless,
    JIT-safe zero-shot evaluation under sensor noise shift.
    """

    def __init__(self, env: envs.Env, noise_std: float = 0.0):
        super().__init__(env)
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}.")
        self.noise_std = float(noise_std)

    def _add_noise(
        self, obs: jax.Array, base_rng: jax.Array, step_idx: jax.Array
    ) -> jax.Array:
        if self.noise_std == 0.0:
            return obs
        step_rng = jax.random.fold_in(base_rng, step_idx)
        noise = jax.random.normal(step_rng, shape=obs.shape, dtype=obs.dtype)
        return obs + self.noise_std * noise

    def reset(self, rng: jax.Array) -> envs.State:
        env_rng, noise_rng = jax.random.split(rng)
        state = self.env.reset(env_rng)
        step_idx = jnp.int32(0)
        noisy_obs = self._add_noise(state.obs, noise_rng, step_idx)
        info = dict(state.info)
        info["noise_rng"] = noise_rng
        info["noise_step"] = step_idx
        return state.replace(obs=noisy_obs, info=info)

    def step(self, state: envs.State, action: jax.Array) -> envs.State:
        noise_rng = state.info["noise_rng"]
        step_idx = state.info["noise_step"] + jnp.int32(1)
        next_state = self.env.step(state, action)
        noisy_obs = self._add_noise(next_state.obs, noise_rng, step_idx)
        info = dict(next_state.info)
        info["noise_rng"] = noise_rng
        info["noise_step"] = step_idx
        return next_state.replace(obs=noisy_obs, info=info)
