#!/usr/bin/env bash
set -euo pipefail
project=/2025233210/lmx/paper_reproduction_2607_08877
robo=/2025233210/lmx/RoboTwin
cd "$robo"
export CUDA_VISIBLE_DEVICES=${FLOWDAGGER_MODEL_GPU:-2}
export XLA_PYTHON_CLIENT_MEM_FRACTION=${FLOWDAGGER_MODEL_MEM_FRACTION:-0.45}
export WANDB_MODE=disabled
export PYTHONPATH="$robo:$robo/XPolicyLab/policy/Pi_05/openpi/src"
"$robo/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python" "$project/robotwin_flowdagger/model_server.py" --socket "${FLOWDAGGER_SOCKET:-$project/model.sock}" --output "$project/artifacts" 2>&1 | tee "${FLOWDAGGER_SERVER_LOG:-$project/server.log}"
