# FlowDAgger reproduction on RoboTwin

RoboTwin `blocks_ranking_rgb` experiments comparing a frozen task-specific π0.5 policy, noise-space adaptation, and full-model SFT with expert recovery data.

This repository contains the actual local experiment scripts and a pinned snapshot of Microsoft's reference implementation. It is a **task-transfer study**, not a reproduction of the paper's MetaWorld benchmark. The official-module experiment replays historical data rather than collecting fresh on-policy data under each trained controller.

## Completed results

All entries below use the same two held-out scene sets: seeds `200025–200074` (50 scenes) and `300000–300099` (100 scenes), fixed prompt and policy seed 42. Evaluation has no expert assistance.

| Method | 50 scenes | 100 scenes |
|---|---:|---:|
| Frozen task-specific π0.5 | 40% | 31% |
| Original local noise head, training seed 42 | 42% | 43% |
| Official-module fixed-data replay, training seeds 42/43/44 averaged | 34.7% | 40.7% |
| Original-50-only SFT, newer matched recipe | 62% | 59% |
| Original 50 + full-rearrangement 29 corrections, SFT without EMA | 74% | 74% |
| Same mixed SFT with EMA 0.99 | **80%** | **80%** |
| Original 50 + matched prefix-preserving 23 corrections, SFT without EMA | 76% | 64% |
| Original 50 + matched full-rearrangement 23 corrections, SFT without EMA | 70% | 67% |

These are comparisons of complete training recipes, not a single-variable proof that SFT is universally better. Most SFT runs have one training seed. The original-only historical checkpoint differs from the newer recipe in EMA and learning-rate scheduling. Official-module replay also changes architecture, noise representation, update budget and buffer contents versus the earlier local head. Image-exact paired cohorts are reported separately from physical-state-matched cohorts.

See [experiment summary (Chinese)](EXPERIMENT_SUMMARY.md), [issue draft for the authors](GITHUB_ISSUE_DRAFT.md), and [final official-module results](results/official_replay_controls_20261126/REPORT.md).

## Layout

- `robotwin_flowdagger/`: RoboTwin collection/recovery interfaces, inversion, local and official-module training, SFT, evaluation, scheduling and analysis.
- `official/`: upstream source snapshot at [`3426f246510fd67a9e39c3c08bd5b02d586ad688`](https://github.com/microsoft/FlowDAgger/tree/3426f246510fd67a9e39c3c08bd5b02d586ad688). This includes its original MIT license. The upstream OpenPI submodule is not included.
- `results/`: selected final configurations, per-episode outcomes, statistical analyses and reports. These are **archived evidence**, not live queue state or sufficient training data.
- `SOURCE_PROVENANCE.json`: SHA256 hashes of exported source files and upstream revision.
- `scripts/relocate_local_paths.py`: relocate the scripts' historical absolute paths to a new workspace without changing the upstream snapshot.
- `TOOLS_AND_ENGINEERING_VALIDATION.md`: simulator/GPU/compiler verification notes.

Weights, observation/action trajectories, videos, private runtime files and installed environments are excluded. Paths in archived JSON identify the original local files; their presence does not imply that those files are published here. Some older report links refer to historical evidence that is not included in this export.

## Environment and data prerequisites

The recorded experiments used NVIDIA H20 GPUs, JAX/JAXlib 0.5.3, Flax 0.10.2, Optax 0.2.4 and Orbax 0.11.13. The official snapshot declares a different dependency stack; see [environment notes](ENVIRONMENT.md). RoboTwin simulation and π0.5 inference use separate Python environments.

The runtime expects a workspace with these siblings:

```text
<workspace>/
  flowdagger-reproduce/                 # this checkout
  RoboTwin/                            # task assets, simulator and π0.5 integration
  Flora-source/                        # failure scoring, if collecting new labels
  conda_envs/robotwin-eval/              # simulator environment used by run_env.sh
  .runtime/nvidia-gl-550.144.03/         # rendering paths used in original setup
```

Several launchers reflect the original machine setup. Install RoboTwin/OpenPI and adjust rendering/library paths to your machine before using them. Existing configurations do not create a simulator environment, download checkpoints, or regenerate missing data automatically.

Required external artifacts include:

1. The task-specific π0.5 checkpoint trained on the original 50 demonstrations and its normalization statistics.
2. Original task demonstrations for SFT, and generic `pi05_base` weights under `pretrained/pi05_base/` with `verification.json` as recorded by the trainer.
3. The historical rollouts, expert recovery suffixes and reference audits under `artifacts/` for fixed-data replay or paired evaluation. These are not included. Use the archived manifests to identify the expected layout and content hashes.

To relocate paths after cloning:

```bash
python3 scripts/relocate_local_paths.py --workspace /path/to/workspace
# Review the proposed changes, then apply them:
python3 scripts/relocate_local_paths.py --workspace /path/to/workspace --apply
```

The relocation tool changes only local adapter/launcher code and `experiment_config.json`. It does not rewrite `official/`, archived results, source hashes or raw data manifests.

## Main entry points

Use the configured OpenPI Python environment. Commands below are entry points for an installation with the external data restored; they are not a standalone zero-data benchmark.

```bash
# Mixed full-model SFT. Default expert source is the original successful all-rearrange29 set.
python robotwin_flowdagger/train_pretrained_mixed_sft.py \
  --output artifacts/my_mixed_sft --steps 10000 --batch-size 64 --seed 42

# Same recipe with EMA. The published experiment also verifies the earlier dataset manifest.
python robotwin_flowdagger/train_pretrained_mixed_sft.py \
  --output artifacts/my_mixed_sft_ema --steps 10000 --batch-size 64 --seed 42 \
  --ema-decay 0.99

# Official modules on a prepared, fixed historical dataset, retaining optimizer state.
python robotwin_flowdagger/train_official_replay.py \
  --dataset artifacts/official_replay_controls_20261126/dataset_index.json \
  --output artifacts/my_official_seed42 --seed 42 --updates 4000
```

Use `--original-only` for the original-demonstration SFT control, or `--recovery-manifest <selection.json>` for paired expert variants. `run_prefix_sft_experiments.py`, `run_ema_mixed_sft.py` and `run_official_replay_queue.py` document the exact historical stage order. They are persisted, GPU-using queues tied to the recorded source paths and stages; inspect their plans before launching a new run. The official replay queue originally waits for the EMA experiment to complete.

The official replay wrapper supplies the data source and RoboTwin evaluation/I/O to unmodified upstream training modules. Final exported heads were restored from the upstream `checkpoint4000` after fixing a duplicate final-save call; see the recovery record in `results/official_replay_controls_20261126/evaluation_recovery.json`.

## References and attribution

- [FlowDAgger paper](https://arxiv.org/abs/2607.08877)
- [Microsoft's upstream implementation](https://github.com/microsoft/FlowDAgger)
- [Upstream snapshot attribution](THIRD_PARTY.md)

This repository is an independent reproduction/transfer project, not the official Microsoft implementation.
