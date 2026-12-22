# blindfold-entropy-rl

Reinforcement learning experiment scaffold built with JAX, Brax, MuJoCo/MJX, Flax, and Optax.

> **Status:** Initial project scaffold — source modules are currently empty placeholders.

## Structure

```text
blindfold-entropy-rl/
├── colab_runner.ipynb # Starter Google Colab GPU notebook
├── requirements.txt   # JAX/CUDA, Brax, MuJoCo/MJX, Optax, Flax, Matplotlib, NumPy
├── src/
│   ├── __init__.py
│   ├── wrappers.py    # Environment wrappers
│   ├── train.py       # Training entrypoint
│   ├── evaluate.py    # Evaluation entrypoint
│   └── plot.py        # Plotting utilities
├── results/           # Experiment outputs (ignored by git)
└── figures/           # Generated plots (ignored by git)
```

## Setup

### Google Colab

Open `colab_runner.ipynb` in Colab with a GPU runtime. Because the repository is private, add a fine-grained GitHub token under Colab **Secrets** as `GITHUB_TOKEN` (or make the repo public) before running the clone cell. Outputs under `results/` and `figures/` are symlinked to `MyDrive/blindfold-entropy-rl/` for persistence.

### Local

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Note: `requirements.txt` specifies `jax[cuda12]`, which targets Linux environments with NVIDIA GPUs.
