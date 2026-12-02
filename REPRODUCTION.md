# FlowDAgger on RoboTwin: implementation and experiment record

Sources: [paper](https://arxiv.org/abs/2607.08877), [project](https://microsoft.github.io/FlowDAgger/), [official code](https://github.com/microsoft/FlowDAgger).
Downloaded sources are preserved as `paper.pdf`, `paper.txt`, `abstract.html`, `project.html`, and `official/`.

## Method to reproduce

- Frozen existing pi0.5 10k checkpoint; no base-weight training.
- Invert expert action chunks with the official `FlowMatchingInverter(method='perstep_fp', num_denoise_steps=10, fp_per_step=5)`.
- Use OpenPI's own input/action transforms and 1→0 noise/action time convention. Never invert raw unnormalized joint values.
- Reconstruct every target with the frozen decoder and retain error/latent statistics; reject nonfinite or inaccurate targets before training.
- A separate observation-conditioned noise MLP learns by MSE. It predicts full H×D noise deterministically at evaluation.
- Keep intervention targets and noises from successful, fully autonomous rollouts in distinct buffers, sample 50/50 in training.
- Aggregate fresh on-policy corrections after deploying each adapted round.
- Evaluate without expert help or FLORA-based stopping. Report task success from the simulator, with interventions excluded from autonomous success rates.

## Explicit differences from paper

The paper's main simulation benchmark is MetaWorld; this experiment uses RoboTwin `blocks_ranking_rgb`, the local Aloha-AgileX pi0.5 checkpoint, and a RoboTwin scripted expert rather than a human. The authors' public examples also support scripted experts, but this task/platform migration does not reproduce their reported numeric tables.
FLORA dense retrospective labels select intervention points offline and can see future frames. This is not a causal online detector, nor is its score a training reward or a ground-truth expert action.
An initial failure candidate requires score=1 for at least 1 second; this selection parameter is a local variant, not a paper hyperparameter.

## Existing artifacts and data limitation

Original eval: `/2025233210/lmx/RoboTwin/eval_result/blocks_ranking_rgb/Pi_05/demo_clean/blocks_ranking_rgb/2026-11-19_16-28-25_336120`, 17/50 successes.
Existing 50 rollouts retain videos and final task results, but no per-action observation/action/noise trace or PhysX state snapshot. Thus they cannot directly supply DAgger supervision, and a video's failed timestamp cannot restore a physical state. `intervention_candidates.jsonl` enumerates first sustained failure spans from all 33 failed videos; same seeds alone do not ensure identical policy trajectories.
Fresh rollouts must save observations, executed commands, the actual noise, control/video timestamps, and PhysX snapshots before interventions. Fresh video must be scored, then the same saved state restored before expert recovery. No initial-state expert demonstrations may be mislabeled as failure-state corrections.

## Evaluation protocol

Keep adaptation seeds and evaluation seeds disjoint. Paired frozen-vs-adapted evaluation uses the same initial seeds and instruction protocol, and records all outcomes, not only recoveries. A pilot is an integration test, not a paper-scale result. Paper protocol: normally 50 additional rollouts, three training seeds, 25 evaluation rollouts per seed; matched-budget SFT, LoRA/Residual-DAgger and DSRL are baselines. Any subset or absent baseline must be labeled.

## Local implementation details

`robotwin_flowdagger/` provides separate Python 3.10 SAPIEN and Python 3.11 JAX processes, connected via a local Unix socket. The official inverter is imported without edits. The base checkpoint is never written to. The latent MLP uses frozen VLM-prefix pooled features plus normalized robot proprioception, full 50×32 noise, 3×256 ReLU hidden layers and a linear output. This is a task-specific implementation of the paper formulation, not the public MetaWorld example's reduced-noise, bounded-output default.

`run_env.sh` uses project-local NumPy 1.26 for MPLib compatibility. `collect.py` saves pre-action PhysX state and joint drive targets, noise and observations. Recovery additionally saves the expert's post-takeover trajectory at the native demonstration sampling interval of 15 physics steps. The full recovery video is not counted as autonomous policy success.

Pilot `pilot_fresh`: a newly sampled 80-second trajectory for seed 100000. FLORA found **no score-1 failure in this prefix**, so strict failure gating correctly rejected it. The optional pilot fallback uses the first sustained score-2 span (20–40s, slow red-block placement); this is explicitly labeled suboptimal-state takeover. Subsequent strict failure experiments must wait for an actual score-1 label on fresh recorded trajectories.

Inversion sanity check on a real base-policy chunk passed: normalized reconstruction MSE 8.58e-6, raw action MSE 2.27e-5, recovered noise RMS 0.853. This validates the transform/sign interface on one chunk; expert-chunk inversion and downstream task evaluation remain separate checks.

## Continuing experiment

`continue_after_pilot.py` waits for the paired expert-free pilot (held-out seeds 200000–200001). It then runs `adapt_rounds.py`: 48 further fresh adaptation rollouts, strict score-1 failure gating, expert-recovery collection, five-episode dataset-aggregation/training rounds, and 25 paired held-out evaluation seeds (200025–200049). Pilot recovery and autonomous data seed the two buffers, so this first run includes one score-2 pilot takeover and 50 initial/further adaptation rollouts in total. It is a single-training-seed task migration; it does not claim the paper's three-seed baseline comparison. Full trajectories scored before branching and extra expert-recovery interactions must be reported separately from rollout counts.

The first latent head (`artifacts/latent_policy_seed42.pkl`) was trained on 15 accurate expert targets plus 14 recorded successful-autonomous noises, balanced 1:1 per minibatch. Two thousand Adam updates reduced training loss 0.811 → 7.21e-5. A fixed observation/noise decoder-output test verified **exactly zero** base-policy action change after head training. These are implementation/pilot checks, not evidence of improved held-out task success.

### Observation/action alignment correction

The v2 pilot sampled proprioceptive drive targets after the expert issued the next command, although the RGB still depicted the state before physics. It is preserved as diagnostic data only. `pilot_recovery_v3_aligned` explicitly captures the previous drive state as proprioception before associating it with the newly issued command. Its HDF5, inversion dataset, latent policy and paired evaluation are saved under distinct `aligned_*` paths. The preliminary v2 paired evaluation yielded 1/2 successes for both methods and is not used to claim improvement. The formal continuation waits for the aligned pilot completion marker and uses the aligned checkpoint. Precollection under the old diagnostic policy still logs actual observations/noises and is eligible only after its own fresh-video failure gating and aligned expert correction.

### First verified score-1 recovery and aggregated head

A fresh rollout from initial seed 100003 under the diagnostic latent policy failed after the full 1200-step limit. FLORA scored it (all clips parseable) and marked 70–100s score 1, rationale “the robot failed to pick up the red block”. The recovery restored its own saved state at 69.860s (step 208) with zero block-position error, then executed a scripted expert to task success. It saved 419 correctly aligned triplets of RGB cameras, state and commands plus video/HDF5 under `artifacts/adaptation_seed42/recovery_100003/`.

Its 15 inversion targets and the prior 15 aligned pilot targets, together with 14 successful-autonomous noise examples, trained `artifacts/latent_policy_strict_seed42.pkl`. Training loss after 2000 updates is 0.03293; frozen decoder output maximum change is zero. The two-episode v2 debug pilot scored 1/2 for both methods. Aligned and final strict-head autonomous evaluations remain distinct experiments; none of the recovery success counts is an autonomous success rate.
