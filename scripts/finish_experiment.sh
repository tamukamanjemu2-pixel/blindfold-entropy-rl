#!/usr/bin/env bash
# Run after baseline completes, or from repo root for blindfold + blindfold_entropy + eval + plot.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"

for condition in blindfold blindfold_entropy; do
  echo "=== Training: ${condition} ==="
  PYTHONUNBUFFERED=1 "${PYTHON}" -u -m src.train \
    --env halfcheetah \
    --condition "${condition}" \
    --seed 0 \
    --timesteps 2000000 \
    --num_envs 512
done

PYTHONUNBUFFERED=1 "${PYTHON}" -u -m src.evaluate
PYTHONUNBUFFERED=1 "${PYTHON}" -u -m src.plot --gifs
echo "Done. See results/eval_summary.json and figures/*.png"