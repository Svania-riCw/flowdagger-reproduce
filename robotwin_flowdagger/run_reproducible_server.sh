#!/usr/bin/env bash
set -euo pipefail
project=/2025233210/lmx/paper_reproduction_2607_08877
# Opt-in numerical protocol. Keep separate sockets/results from legacy autotuned runs.
if [[ -n "${XLA_FLAGS:-}" ]]; then
    echo 'Start this reproducible launcher with XLA_FLAGS unset; it owns the compiler protocol.' >&2
    exit 2
fi
export XLA_FLAGS=--xla_gpu_autotune_level=0
export FLOWDAGGER_SOCKET=${FLOWDAGGER_SOCKET:-$project/parallel_runtime/repro_gpu${FLOWDAGGER_MODEL_GPU:?Set FLOWDAGGER_MODEL_GPU}.sock}
export FLOWDAGGER_SERVER_LOG=${FLOWDAGGER_SERVER_LOG:-$project/parallel_runtime/repro_gpu${FLOWDAGGER_MODEL_GPU}.log}
exec bash "$project/robotwin_flowdagger/run_server.sh"
