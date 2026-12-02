#!/usr/bin/env bash
set -euo pipefail
root=/2025233210/lmx/Flora-source
project=/2025233210/lmx/paper_reproduction_2607_08877
cd "$root"
export CUDA_VISIBLE_DEVICES=${FLOWDAGGER_REWARD_GPU:?}
export HF_HOME="$root/cache/huggingface"
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS=4
export PATH="$root/.venv-rewarder/lib/python3.12/site-packages/nvidia/cu13/bin:/2025233210/lmx/conda_envs/robotwin-eval/bin:$PATH"
export CUDA_HOME="$root/.venv-rewarder/lib/python3.12/site-packages/nvidia/cu13"
export LD_LIBRARY_PATH="$root/runtime/cuda13/usr/local/cuda-13.0/compat:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec .venv-rewarder/bin/python -u "$project/robotwin_flowdagger/reward_server.py" --socket "$FLOWDAGGER_REWARD_SOCKET"
