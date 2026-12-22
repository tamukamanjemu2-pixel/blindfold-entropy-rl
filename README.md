# blindfold-entropy-rl

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tamukamanjemu2-pixel/blindfold-entropy-rl/blob/main/colab_runner.ipynb)

A compact, reproducible JAX/Brax experiment combining two ideas from Mirco Mutti's 2025 work on generalization and robustness in reinforcement learning:

1. **Observation masking ("blindfolding")** — *"Blindfolded Experts Generalize Better: Insights from Robotic Manipulation and Videogames"* (NeurIPS 2025 Oral): zeroing out selected observation dimensions during training to discourage overfitting to brittle or high-frequency sensory channels.
2. **State-entropy regularization** — *"State Entropy Regularization for Robust Reinforcement Learning"* (2025): adding a lightweight batched k-NN state-entropy bonus $r_{\text{bonus}} = \beta \log(1 + d_k)$ across vectorized environments to encourage broader trajectory coverage.

> **Status:** Complete runnable experiment scaffold designed for a Google Colab free T4 GPU. Results below are placeholders pending completed runs.

## Hypothesis

Masking high-frequency joint velocity channels (`[14, 15, 16]` on `halfcheetah`, `obs_size=17`) should reduce reliance on brittle signals under test-time observation noise, while adding a lightweight k-NN state-entropy bonus across parallel environments should broaden state coverage and further improve zero-shot robustness without substantially harming in-distribution return.

## Setup

| Component | Value |
| --- | --- |
| Environment | Brax `halfcheetah` (`obs_size=17`, `episode_length=1000`) |
| Conditions | `baseline`, `blindfold`, `blindfold_entropy` |
| Blindfold mask | Indices `[14, 15, 16]` (zeroed in `reset` and `step`) |
| State-entropy bonus | `coef=0.05`, `k=5`, `eps=1e-6`, `r += coef * log(1 + d_k)` across `num_envs=512` |
| Algorithm | Brax PPO (`num_timesteps=2_000_000`, `num_evals=10`, `batch_size=256`, `unroll_length=10`, `num_minibatches=8`, `num_updates_per_batch=4`, `lr=3e-4`, `gamma=0.99`, `entropy_cost=1e-2`, `reward_scaling=1.0`, `normalize_observations=True`) |
| Evaluation | Deterministic zero-shot rollouts (`num_episodes=16`, `episode_length=1000`) with i.i.d. Gaussian sensor noise `std ∈ {0.0, 0.05, 0.1, 0.2, 0.3, 0.5}` applied before any blindfold mask |
| Hardware target | Single Google Colab free T4 GPU |

**Reproducibility note:** All evaluation rollouts use clean `eval_env` instances (without the state-entropy bonus) so reported returns reflect true environment reward across conditions. Current default run uses a single seed (`seed=0`) as a fast pilot experiment; multi-seed replication (≥3–5 seeds) is recommended before drawing strong statistical conclusions.

## Repository Layout

- `src/wrappers.py` — `BlindfoldWrapper`, `StateEntropyBonusWrapper`, `SensorNoiseWrapper`
- `src/train.py` — Brax PPO training script saving `params.pkl` and `metrics.json`
- `src/evaluate.py` — JIT-compiled vectorized zero-shot evaluation under sensor noise (`results/eval_summary.json`)
- `src/plot.py` — Publication-style matplotlib plotting (`figures/training_curves.png`, `figures/ood_noise_shift.png`)
- `colab_runner.ipynb` — End-to-end Google Colab T4 runner notebook

## Running the Experiment

```bash
pip install -r requirements.txt

python -m src.train --env halfcheetah --condition baseline --seed 0
python -m src.train --env halfcheetah --condition blindfold --seed 0
python -m src.train --env halfcheetah --condition blindfold_entropy --seed 0

python -m src.evaluate
python -m src.plot
```

## Results

### In-Distribution Learning Curves

![In-distribution learning curves](figures/training_curves.png)

### Zero-Shot Robustness Under Sensor Noise

![Out-of-distribution sensor noise shift](figures/ood_noise_shift.png)

## Key Takeaways

*(Populate after completing the pilot run; include honest negative or inconclusive findings.)*

1. **[Takeaway 1 — In-distribution tradeoff]:** *(e.g., How much clean return did `blindfold` and `blindfold_entropy` gain or sacrifice relative to `baseline` at 2M steps?)*
2. **[Takeaway 2 — Noise robustness]:** *(e.g., Did masking velocity channels improve, match, or degrade return as sensor noise σ increased from 0.0 to 0.5?)*
3. **[Takeaway 3 — State-entropy bonus / limitations]:** *(e.g., Did the k-NN bonus help coverage and OOD transfer, or did `coef=0.05` over-regularize? Note single-seed variance and compute budget constraints.)*
