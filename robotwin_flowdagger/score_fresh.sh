#!/usr/bin/env bash
set -euo pipefail
root=/2025233210/lmx/Flora-source
project=/2025233210/lmx/paper_reproduction_2607_08877
source_dir=$1
cd "$root"
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$root/cache/huggingface"
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH="$root/.venv-rewarder/lib/python3.12/site-packages/nvidia/cu13/bin:/2025233210/lmx/conda_envs/robotwin-eval/bin:$PATH"
export CUDA_HOME="$root/.venv-rewarder/lib/python3.12/site-packages/nvidia/cu13"
export LD_LIBRARY_PATH="$root/runtime/cuda13/usr/local/cuda-13.0/compat:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
model="$root/cache/huggingface/hub/models--nvidia--Flora-Rewarder/snapshots/a58b675874982043ba3e6c2e9d006bc74a7efce4"
.venv-annotation/bin/python - "$source_dir" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);meta=json.loads((p/'metadata.json').read_text())
job={'id':'fresh_rollout','task':meta['instruction'],'videos':[str(p/'fresh_rollout.mp4')]}
(p/'rewarder_job.jsonl').write_text(json.dumps(job)+'\n')
PY
.venv-rewarder/bin/python -m rewarder.batch_utils.dense_reward --model "$model" --jobs "$source_dir/rewarder_job.jsonl" --output "$source_dir/dry_run.jsonl" --dry-run > "$source_dir/rewarder_dry_run.log" 2>&1
.venv-rewarder/bin/python -m rewarder.batch_utils.dense_reward --model "$model" --jobs "$source_dir/rewarder_job.jsonl" --output "$source_dir/dense_scores.jsonl" --frame-scores --max-num-seqs 8 --gpu-memory-utilization 0.88 2>&1 | tee "$source_dir/rewarder.log"
