#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"

for condition in baseline blindfold blindfold_entropy; do
  echo "=== Training: ${condition} ==="
  "${PYTHON}" -m src.train \
    --env halfcheetah \
    --condition "${condition}" \
    --seed 0 \
    --timesteps 2000000 \
    --num_envs 512
done

"${PYTHON}" -m src.evaluate
"${PYTHON}" -m src.plot --gifs