# blindfold-entropy-rl

Reinforcement learning experiment scaffold built with JAX, Brax, MuJoCo/MJX, Flax, and Optax.

> **Status:** Initial project scaffold — source modules are currently empty placeholders.

## Structure

```text
blindfold-entropy-rl/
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

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Note: `requirements.txt` specifies `jax[cuda12]`, which targets Linux environments with NVIDIA GPUs.
