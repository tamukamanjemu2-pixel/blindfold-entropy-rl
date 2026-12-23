<p align="center">
  <strong>blindfold-entropy-rl</strong><br/>
  <sub>Robust HalfCheetah policies under corrupted sensing · JAX / Brax / PPO</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/tamukamanjemu2-pixel/blindfold-entropy-rl/blob/main/colab_runner.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/>
  </a>
  <a href="https://github.com/tamukamanjemu2-pixel/blindfold-entropy-rl">
    <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python"/>
  </a>
  <a href="https://github.com/google/brax">
    <img src="https://img.shields.io/badge/Brax-0.14.2-1f6feb" alt="Brax"/>
  </a>
  <img src="https://img.shields.io/badge/JAX-0.10-9B59B6" alt="JAX"/>
  <img src="https://img.shields.io/badge/Env-HalfCheetah-success" alt="HalfCheetah"/>
</p>

<p align="center">
  <img src="figures/ood_robustness.gif" width="760" alt="Animation: zero-shot return vs test-time sensor noise for baseline, blindfold, and blindfold+entropy"/>
</p>

<p align="center">
  <em>Seed&nbsp;0 pilot · 2M steps · three training conditions · Gaussian observation noise at test time</em>
</p>

---

## Problem

Locomotion policies often lean on **high-frequency velocity cues** that look strong in simulation yet **fail under sensor noise**. This repo asks a narrow, testable question:

> If you **blindfold** brittle observation channels during training—and optionally reward **diverse parallel rollouts**—does PPO retain more return when observations are corrupted at **test time**, without paying a large penalty on clean performance?

This is a **compact research pilot**, not a full reproduction of either reference paper. It is designed to be **re-run in one Colab session** or locally on CPU.

---

## Approach

Two ideas from [Mirco Mutti](https://muttimirco.github.io/)’s work on generalization and robust RL, combined in one controlled Brax stack:

| Mechanism | Idea | Implementation |
|-----------|------|----------------|
| **Blindfold** | *Blindfolded Experts Generalize Better* (NeurIPS 2025 Oral) | Zero obs indices `[14, 15, 16]` (velocity-like channels) on `halfcheetah` |
| **State-entropy bonus** | *State Entropy Regularization for Robust RL* (2025) | Batched k-NN bonus \(r \mathrel{+}= \beta \log(1 + d_k)\) across `num_envs` parallel envs |

**Three conditions** share identical PPO hyperparameters; only training-time observations / reward shaping change.

```mermaid
flowchart LR
  subgraph train["Training"]
    E[Brax HalfCheetah]
    B[BlindfoldWrapper]
    V[Vmap + episode wrap]
    S[StateEntropyBonus?]
    P[PPO]
    E --> B --> V --> S --> P
  end
  subgraph test["Zero-shot eval"]
    E2[HalfCheetah]
    N[SensorNoise σ]
    B2[Blindfold?]
    π[Frozen policy]
    E2 --> N --> B2 --> π
  end
```

Entropy bonus is applied **only** on the training environment. Reported returns use the **true** task reward (clean eval env + `evaluate.py`).

---

## Evidence

<p align="center">
  <img src="figures/training_dynamics.gif" width="760" alt="Animation: PPO evaluation return vs environment steps"/>
</p>

<details>
<summary><strong>Static high-resolution figures</strong></summary>

| In-distribution learning | Robustness vs noise σ |
|--------------------------|------------------------|
| ![Training curves](figures/training_curves.png) | ![OOD noise shift](figures/ood_noise_shift.png) |

</details>

### Headline numbers (zero-shot rollouts, σ=0)

| Condition | Clean return | σ=0.05 | σ=0.20 | σ=0.50 |
|-----------|-------------:|-------:|-------:|-------:|
| Baseline | 7543 | 7042 | 3116 | 316 |
| Blindfold | **7876** | **7844** | 3505 | **869** |
| Blindfold + entropy | 7459 | 6519 | **4438** | 723 |

Full table: [`results/eval_summary.json`](results/eval_summary.json).

### Takeaways (single seed — directional only)

1. **Clean performance:** Blindfold did not collapse in-distribution; in this pilot it **matched or edged** baseline at σ=0.
2. **Noise:** Blindfold **degraded more slowly** as σ grew (largest gaps at σ∈{0.05, 0.5}).
3. **Entropy bonus:** Best **mid-noise** behavior at σ=0.2; higher run-to-run variance—`entropy_coef` and multi-seed replication are open work.

---

## Engineering spec

| | |
|---|---|
| **Environment** | Brax `halfcheetah`, `obs_size=17`, `episode_length=1000` |
| **Algorithm** | PPO (`2M` steps, `512` envs, normalized obs, deterministic eval) |
| **Blindfold mask** | `[14, 15, 16]` |
| **Entropy bonus** | `coef=0.05`, `k=5`, batched k-NN on parallel observations |
| **OOD eval** | 16 episodes, noise σ ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5} before masking |
| **GPU path** | Colab T4 · `requirements.txt` |
| **CPU path** | `requirements-cpu.txt` + `src/jax_compat.py` (Brax 0.14 / JAX 0.10) |

---

## Repository map

```
src/wrappers.py   BlindfoldWrapper · StateEntropyBonusWrapper · SensorNoiseWrapper
src/train.py      Brax PPO training → results/{env}_{condition}_s{seed}/
src/evaluate.py   JIT vectorized zero-shot eval → results/eval_summary.json
src/plot.py       Figures + optional README GIFs (--gifs)
colab_runner.ipynb
scripts/run_experiment.sh
```

---

## Run it

**Colab (recommended)** — open the notebook, enable T4 GPU, run all cells.

**Local**

```bash
pip install -r requirements-cpu.txt   # or requirements.txt on CUDA
python -m src.train --env halfcheetah --condition baseline --seed 0
python -m src.train --env halfcheetah --condition blindfold --seed 0
python -m src.train --env halfcheetah --condition blindfold_entropy --seed 0
python -m src.evaluate
python -m src.plot --gifs
```

One-shot (training, eval, figures, and GIFs):

```bash
bash scripts/run_experiment.sh
```

Checkpoints (`*.pkl`) stay local by default; the repo ships **figures**, **GIFs**, and **`eval_summary.json`** for reproducible numbers.

---

## References

- Mutti et al., *Blindfolded Experts Generalize Better: Insights from Robotic Manipulation and Videogames* (NeurIPS 2025 Oral).
- Mutti et al., *State Entropy Regularization for Robust Reinforcement Learning* (2025).

---

## Status

Pilot **complete** for `seed=0`. Next steps for stronger claims: multi-seed runs, sweep `entropy_coef`, and closer alignment with each paper’s evaluation protocol.

<p align="center">
  <sub>Open experiment · issues and replication notes welcome</sub>
</p>