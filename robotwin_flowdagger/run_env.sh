#!/usr/bin/env bash
set -euo pipefail
project=/2025233210/lmx/paper_reproduction_2607_08877
robo=/2025233210/lmx/RoboTwin
envdir=/2025233210/lmx/conda_envs/robotwin-eval
cd "$robo"
export PATH="$envdir/bin:$PATH"
export PYTHONPATH="$robo/eval_logs/numpy126:$robo/eval_logs/python_deps:$robo:$robo/envs/curobo/src"
export LD_LIBRARY_PATH=/2025233210/lmx/.runtime/nvidia-gl-550.144.03/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export __EGL_VENDOR_LIBRARY_FILENAMES=/2025233210/lmx/.runtime/nvidia-gl-550.144.03/icd/10_nvidia.json
export VK_ICD_FILENAMES=/2025233210/lmx/.runtime/nvidia-gl-550.144.03/icd/nvidia_icd.json
export CUDA_HOME="$envdir"
export CPATH="$envdir/targets/x86_64-linux/include"
export TORCH_CUDA_ARCH_LIST=9.0
export CUDA_VISIBLE_DEVICES=${FLOWDAGGER_ENV_GPU:-3}
export PYTHONFAULTHANDLER=1
exec "$envdir/bin/python" -u "$project/robotwin_flowdagger/collect.py" "$@"
