# RoboTwin transfer: clarification on dual buffers, noise parameterization, and SFT comparisons

Hi, thanks for releasing FlowDAgger and the reference implementation.

We are adapting FlowDAgger to RoboTwin's `blocks_ranking_rgb` task with a π0.5 base policy. In our experiments, full-model SFT on demonstrations plus intervention data performs substantially better than noise-policy adaptation. We would appreciate guidance on the intended recipe and the most informative next control.

Reproduction code, configurations, and archived results: [Svania-riCw/flowdagger-reproduce](https://github.com/Svania-riCw/flowdagger-reproduce). The [official-module replay report](https://github.com/Svania-riCw/flowdagger-reproduce/blob/main/results/official_replay_controls_20261126/REPORT.md) contains the per-seed results and input-audited paired comparisons.

**This is a task transfer and a fixed-data diagnostic, not an exact reproduction of the paper's online experiments.** In particular, our SFT baseline and data-collection protocol differ from those in the paper. We are not interpreting the results below as a contradiction of the reported benchmarks.

## Setup and results

- Reference code: [`3426f246510fd67a9e39c3c08bd5b02d586ad688`](https://github.com/microsoft/FlowDAgger/tree/3426f246510fd67a9e39c3c08bd5b02d586ad688).
- Environment: RoboTwin, Aloha-AgileX bimanual robot, three RGB cameras, 14-D joint/gripper actions. The π0.5 internal action/noise shape is `50 × 32`.
- Frozen base: task-specific π0.5 checkpoint trained from `pi05_base` on 50 original demonstrations for 10,000 updates.
- Corrections: restore saved failure states and let a scripted expert complete the task. Takeover times were selected retrospectively from failure annotations. The main results below use the expert that rearranges all three blocks.
- Evaluation: two fixed held-out scene sets, with 50 and 100 scenes respectively; fixed prompt, policy noise seed 42, the same GPU assignment per scene, and RoboTwin's official success criterion. Each episode is capped at 1,200 actions / 500 simulated seconds. No expert intervenes during evaluation.

| Method | Held-out 50 scenes | Held-out 100 scenes |
|---|---:|---:|
| Frozen task-specific π0.5, noise seed 42 | 20/50 (40%) | 31/100 (31%) |
| Earlier local full-noise head, training seed 42 | 21/50 (42%) | 43/100 (43%) |
| Official training modules + RoboTwin replay adapter, seed 42 | 18/50 (36%) | 42/100 (42%) |
| Same official modules, seed 43 | 14/50 (28%) | 40/100 (40%) |
| Same official modules, seed 44 | 20/50 (40%) | 40/100 (40%) |
| **Official-module replay, mean over three training seeds** | **34.7%** | **40.7%** |
| Original-demonstration-only SFT, newer training recipe | 31/50 (62%) | 59/100 (59%) |
| Original 50 demonstrations + 29 successful corrections, full-model SFT, no EMA | 37/50 (74%) | 74/100 (74%) |
| Same mixed-data SFT recipe, EMA 0.99 | 40/50 (80%) | 80/100 (80%) |

The SFT rows use one training seed, 42. All three official-module training seeds share the same historical dataset; they are not independent online collection runs. Against no-EMA mixed SFT, the official-module mean is lower by 39.3 and 33.3 percentage points; paired scene-bootstrap 95% intervals are `[-55.3, -23.3]` and `[-44.7, -22.0]` points. These intervals measure scene uncertainty, not variation across independent data-collection runs.

We audited initial physical state, proprioception, prompt, and image hashes. Some evaluations had image hash differences despite matching physical state. Restricting comparisons to identical initial inputs gives the same direction: official replay remains below mixed SFT. All 450 official-module evaluation episodes completed without execution errors.

## What we reused from the official implementation

We used the unmodified `SteeringPolicy`, network definitions, `ReplayBuffer`, `add_online_data_to_buffer`, `flowdagger_training_loop`, and `FlowMatchingInverter`. The adapter supplies saved trajectories in place of `collect_traj` and replaces the MetaWorld-specific evaluation/I/O. We do not use our earlier local MLP or optimizer implementation in this run.

Configuration:

```yaml
encoder_type: vlm_pi0
noise_basis_k: 10
output_bound: tanh
action_magnitude: 3.0
hidden_dims: [256, 256, 256]
latent_dim: 256
use_bottleneck: true
bc_lr: 0.0001
bc_batch_size: 256
bc_steps_per_episode: 100
dual_buffer: 1
dual_buffer_auto_frac: 0.5
filter_failures: 1
filter_autonomous: 0
seed_expert_episodes: 0
query_freq: 50
inversion_method: perstep_fp
fp_per_step: 5
inversion_mse_threshold: 0.001
```

The head receives the official mean-pooled VLM prefix feature plus raw 14-D state. RoboTwin actions use the checkpoint's native preprocessing/normalization for inversion and decoding. Adam state and head parameters are retained across episodes. We run exactly 4,000 updates (`max_steps=3999` because the reference loop uses `<=` / `>` boundaries), evaluating the final checkpoint without selecting a best checkpoint on held-out scenes.

Our saved dataset contains 48 rollouts: 16 autonomous successes, 29 successful expert recoveries, and three failures. We include complete autonomous chunks before takeover from the recovered episodes in the autonomous buffer. Expert chunks go into the intervention buffer; failed episodes are filtered by the official loop. We omit chunks crossing the takeover boundary rather than inventing a mixed sequence. The update budget is reached after replaying the first 41 episodes, leaving 235 intervention chunks and 165 autonomous chunks in the buffers, including 36 rescued-episode prefix chunks.

Accepted expert inversions have median normalized reconstruction MSE approximately `3.6e-5`, 95th percentile `7.3e-5`, and maximum `9.4e-4`. **These are full-noise reconstruction errors before DCT projection; they do not establish reconstruction fidelity after projection or after prediction by the bounded head.**

Runtime: H20 GPUs; JAX/JAXlib 0.5.3, Flax 0.10.2, Optax 0.2.4, Orbax 0.11.13. This differs from the pinned reference runtime. We retained our existing π0.5 environment and used `--xla_gpu_autotune_level=0` consistently for comparisons. A small compatibility adapter exposes the legacy JAX symbol needed by TFP; it does not alter the official learning equations.

## Important differences from the paper

1. **Fixed-data replay:** these trajectories were collected with earlier local policies. Later replayed episodes were not generated by the current official steering head. We understand that this omits the central on-policy DAgger feedback loop.
2. **Different task interfaces:** the reference MetaWorld recipe uses 4-D actions and shorter replanning intervals; our task uses bimanual actions and executes 50-action chunks.
3. **Different initialization/data budget for SFT:** the newer SFT runs start again from generic `pi05_base`, updating all parameters on original demonstrations, optionally mixed with the 29 correction suffixes. FlowDAgger freezes the older task-specific checkpoint. SFT uses 10,000 updates, batch 64, a 1:1 original/correction mixture when applicable, peak LR `2.5e-5`, 1,000 warmup steps, and a 10,000-step decay schedule. The older frozen base used EMA and a different LR decay schedule. Thus, this is not an EMA-only or correction-data-only comparison against the frozen base.
4. **No initial pure-expert seeding:** we set `seed_expert_episodes=0` because those reference seeding episodes do not exist in the saved data.

Also, Section 5.1 describes SFT with additional offline demonstrations, whereas our mixed SFT consumes recovery corrections as well. We therefore view it as a correction-data full-weight baseline, rather than the paper's exact SFT baseline.

## Questions

1. **Which action-head recipe should we target?** Section 4.3 describes predicting noise-space targets, while the released default uses a `K=10` DCT representation and a `tanh` bound of ±3. For a `50 × 32` bimanual action head, would you recommend the default, or full noise (`noise_basis_k=50`) with a linear output? Is reconstruction MSE **after DCT projection** and the fraction of targets outside the head's bounds the right first diagnostic?

2. **Are successful-recovery prefixes intended autonomous supervision?** With `dual_buffer=1` and `filter_failures=1`, our reading is that if an episode ultimately succeeds through expert intervention, its non-intervened prefix chunks enter the autonomous buffer, even if that prefix led to the failure state. Is this intended for the paper's main recipe, or should the autonomous buffer be restricted to entirely intervention-free successful episodes? Also, should reproductions explicitly enable dual buffering, since the released parser defaults to `dual_buffer=0`?

3. **What is the most useful matched comparison?** To separate a transfer/configuration issue from the loss of on-policy collection, would you prioritize fresh online collection under the official head, a matched correction-stream full-weight/LoRA baseline starting from the same task checkpoint, or a different control? Could you share the exact command/config used for the π0.5 main results, including noise basis/output bound, dual-buffer settings, expert seeding, replanning frequency, and update budget?

Any pointers to the intended configuration or diagnostic checks would be very helpful. We have saved per-episode results, source-code hashes, data manifests, and inversion diagnostics, and can provide a focused adapter/configuration excerpt if useful.
