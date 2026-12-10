#!/usr/bin/env bash
set -euo pipefail
cd ~/overcooked-agent
PY="$HOME/overcooked-agent/.venv_a100/bin/python"

mkdir -p logs_a100
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Detach into new session with setsid so coder ssh exit NEVER sends SIGHUP/SIGTERM to process group
# Full-power 14 CPU workers x 8 = 112 parallel kitchens -> GPU 0 (a100_v3_primitives_scale32m: +16M -> 32M total)
setsid -f "$PY" -u oc2_rl/train.py --config oc2_rl/configs/a100_v3_primitives_scale32m.yaml > logs_a100/gpu0_v3_primitives_scale32m.log 2>&1 < /dev/null

sleep 3
pgrep -af "oc2_rl/train.py" || true
