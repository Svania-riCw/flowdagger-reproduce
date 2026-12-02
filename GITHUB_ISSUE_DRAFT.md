# RoboTwin transfer: clarification on dual buffers, noise parameterization, and SFT comparisons

Hi, thanks for releasing FlowDAgger and the reference implementation.

We are testing whether the method transfers to RoboTwin's `blocks_ranking_rgb` task. On our current setup, a full-model SFT recipe performs better than noise-head adaptation, including a diagnostic that uses your training modules. We would appreciate guidance on which configuration or experimental control to check next.

**This is a transfer study with important protocol differences, not a claim that we reproduced or disproved the paper's main results.** In particular, our official-module diagnostic replays historical data rather than collecting fresh data under its own evolving policy.

[Reproduction repository](https://github.com/Svania-riCw/flowdagger-reproduce) · [Official-module replay results](https://github.com/Svania-riCw/flowdagger-reproduce/blob/main/results/official_replay_controls_20261126/REPORT.md)

## 1. What task and test sets do these results refer to?

The task is to arrange red, green, and blue blocks from left to right using an Aloha-AgileX bimanual robot. The policy receives three RGB cameras and robot state, and generates 14-D joint/gripper actions. The internal π0.5 action/noise tensor is `50 × 32`.

We use **two disjoint lists of environment seeds under the same `demo_clean` environment configuration**:

| Test set | Environment seeds | Number of episodes per model | Why two sets? |
|---|---|---:|---|
| A | 200025–200074 | 50 | Earlier fixed evaluation set |
| B | 300000–300099 | 100 | Additional, larger set of test initializations |

Here, a “scene” means one episode initialized using an environment seed, which changes task-generated quantities such as block positions, orientations and size. It does not mean a new task or an unseen object category. **A and B are not clean versus randomized, seen versus unseen, or easy versus hard splits.** They use the same environment-generation rules; only the seed list and sample count differ. We keep the sets separate and compare methods on the same seeds within each set.

In our installed RoboTwin configuration, `demo_clean` disables background/clutter/lighting/table-height domain randomization, while `demo_randomized` enables these variations. The `seen`/`unseen` instruction setting selects language templates. Our custom evaluator uses `demo_clean` and explicitly fixes the instruction to:

> Place the red, green, and blue blocks in a row from left to right.

Consequently, these results **do not measure randomized-domain or unseen-language generalization**. The test seed lists are separate from adaptation seeds, but we make no claim of a semantic unseen split or absence from generic π0.5 pretraining.

All methods are evaluated without expert assistance, using RoboTwin's official success criterion, policy noise seed 42, the same GPU assignment per scene, and a limit of 1,200 actions / 500 simulated seconds.

## 2. Results, grouped by what changes

There are two different starting checkpoints:

- **Generic pretrained checkpoint:** `pi05_base`, before our task-specific training.
- **Frozen task checkpoint:** an older model obtained by training `pi05_base` on 50 original task demonstrations for 10,000 updates. Both noise-adaptation methods below freeze this checkpoint.

### A. Does using the released FlowDAgger training implementation improve our local adaptation result?

| ID | Method | What is trained? | What changes from the frozen task policy? | Test A: 50 | Test B: 100 |
|---|---|---|---|---:|---:|
| F | Frozen task π0.5 | Nothing | Reference; Gaussian input noise | 20/50 (40%) | 31/100 (31%) |
| L | Earlier local noise-head implementation, training seed 42 | Small noise predictor; base frozen | Adds learned noise selection using our earlier implementation | 21/50 (42%) | 43/100 (43%) |
| O | Official training modules + RoboTwin fixed-data adapter, three training seeds | Official noise predictor; base frozen | Uses the released head, buffers and continuous-update loop; includes autonomous prefixes from successful recoveries | **34.7% mean** | **40.7% mean** |

For O, seeds 42/43/44 give **18/50, 14/50, 20/50** on A and **42/100, 40/100, 40/100** on B. These seeds share one historical dataset; they are not three independently collected online runs.

**O versus L is a combined implementation/configuration comparison, not a single-variable prefix ablation.** Noise representation, head architecture, training schedule and buffer construction all differ. We have not established a clear advantage of O over L.

### B. What changes when we train the full model instead?

All three rows below start from the **generic pretrained checkpoint**, update all model parameters for 10,000 steps, and use training seed 42, batch 64, the same preprocessing and learning-rate schedule.

| ID | Training data | EMA for evaluation | Variable changed | Test A: 50 | Test B: 100 |
|---|---|---|---|---:|---:|
| S0 | Original 50 demonstrations only | Off | Reference for the newer SFT recipe | 31/50 (62%) | 59/100 (59%) |
| S1 | Same original 50 + 29 successful expert recovery suffixes | Off | Versus S0: add correction data, sampled 1:1 with original data | 37/50 (74%) | 74/100 (74%) |
| S2 | Exactly the same data as S1 | 0.99 | Versus S1: enable EMA only | 40/50 (80%) | 80/100 (80%) |

**EMA** maintains an exponentially smoothed copy of the model parameters and uses that copy at evaluation. It is unrelated to which episodes enter the buffers. S1 and S2 use 32 original-data samples + 32 correction samples per batch; S0 uses 64 original-data samples. Every sample contains a 50-action sequence.

These comparisons answer different questions:

- **S1 versus S0:** contribution of adding/rebalancing correction data under the newer SFT recipe. It is numerically positive, but paired scene-bootstrap intervals include zero on both sets.
- **S2 versus S1:** EMA effect within that mixed-data recipe. Both sets improve by six percentage points, but their paired intervals also include zero.
- **S1 versus O:** comparison of complete adaptation strategies. It changes trainable parameters, initialization, data usage and compute budget. It cannot establish that noise-space adaptation is intrinsically worse. S1 is higher by 39.3 and 33.3 percentage points; paired scene-bootstrap 95% intervals are `[23.3, 55.3]` and `[22.0, 44.7]` points.

The older frozen model F is **not S0**: although both use the original 50 demonstrations, F was trained with a different recipe, including EMA and a different LR decay schedule. Thus, F versus S0 does not isolate correction data or EMA.

We audited initial physical state, robot state, prompt and image hashes. Some evaluations have image differences despite matching physical state; restricting comparisons to identical initial inputs preserves the direction of the SFT-versus-O gap. All 450 O evaluation episodes completed without execution errors. The bootstrap intervals describe scene uncertainty, not independent collection/training uncertainty.

## 3. What “official modules” means here

We wanted to check whether the earlier result was caused by our local implementation. Instead of reimplementing the learning algorithm again, O directly calls these parts of your code:

| Part | Kept from the released implementation | RoboTwin-specific adaptation |
|---|---|---|
| Noise predictor | Network architecture, bounded output and optimization | Three-camera features + 14-D state |
| Action inversion | Official per-step fixed-point inverter | Task checkpoint's action transforms/normalization |
| Buffers | Official insertion, success filtering and 1:1 sampling | Convert stored trajectories to its input format |
| Training | Official continuous-update loop, retaining head and Adam state | Read historical episodes instead of collecting new episodes |
| Evaluation | — | RoboTwin rollout and success check |

**Using these modules does not make O a complete official online run.** The most consequential substitution is the data source: in online DAgger, the updated controller changes the states encountered in later episodes; fixed replay cannot provide that feedback. We list the remaining differences below so the result can be interpreted with that limitation in mind.

## 4. Which differences may explain the gap?

1. **Historical data instead of fresh on-policy collection.** The available 48 rollouts contain 16 autonomous successes, 29 successful expert recoveries and three failures. They were generated by earlier local policies. O does not collect new rollouts under its own updated head.
2. **Different robot and execution interval.** The reference MetaWorld example uses 4-D actions; RoboTwin uses bimanual joint actions. We execute/replan every 50 actions. Takeovers were chosen retrospectively using failure annotations, then replayed from saved states with a scripted expert.
3. **SFT is a different baseline from the paper's SFT.** Section 5.1 describes additional offline demonstrations. S1/S2 instead reuse original demonstrations plus corrective suffixes and restart from generic pretraining. They are not matched-budget adaptations from the same frozen task checkpoint.
4. **No pure-expert initialization episodes.** We set `seed_expert_episodes=0` because the saved dataset does not contain the reference recipe's initial expert-only episodes.

O uses default-style DCT10 coefficients and a tanh ±3 output. Before DCT projection, accepted full-noise inversions have median normalized reconstruction MSE about `3.6e-5`, 95th percentile `7.3e-5`, and maximum `9.4e-4`. **This does not establish fidelity after DCT projection or after the bounded head predicts the coefficients.**

<details>
<summary>Exact configuration and fixed-replay details</summary>

Upstream revision: [`3426f246510fd67a9e39c3c08bd5b02d586ad688`](https://github.com/microsoft/FlowDAgger/tree/3426f246510fd67a9e39c3c08bd5b02d586ad688).

O calls the unmodified `SteeringPolicy`, network definitions, `ReplayBuffer`, `add_online_data_to_buffer`, `flowdagger_training_loop` and `FlowMatchingInverter`. The adapter replaces `collect_traj` and the MetaWorld-specific evaluation/I/O.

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

O trains for exactly 4,000 updates (`max_steps=3999` for the upstream loop boundaries). This budget is reached after reading the first 41/48 episodes: final buffers contain 235 intervention chunks and 165 autonomous chunks, including 36 autonomous-prefix chunks from successfully rescued episodes. Failed episodes are filtered. We omit chunks crossing the takeover boundary; expert suffixes use nonoverlapping 50-frame chunks and last-frame padding at the tail. Parameters and Adam state persist across episodes.

The VLM feature uses the official prefix mean, concatenated with raw 14-D robot state. Runtime: H20 GPUs, JAX/JAXlib 0.5.3, Flax 0.10.2, Optax 0.2.4, Orbax 0.11.13. These differ from the pinned reference environment. We consistently use `--xla_gpu_autotune_level=0`; the bridge exposes the legacy JAX symbol needed by TFP without changing learning equations.

S0/S1/S2 use peak LR `2.5e-5`, 1,000 warmup steps and a 10,000-step decay schedule. Evaluation uses final checkpoints, without selecting a best checkpoint on held-out scenes. The original task-checkpoint recipe used a 30,000-step LR decay schedule and EMA 0.99.

</details>

## 5. Questions for the authors

1. **Which noise-head recipe should we use for this transfer?** For a `50 × 32` bimanual action head, would you recommend default DCT10 + tanh ±3, or full noise (`noise_basis_k=50`) with a linear output? Are reconstruction MSE after DCT projection and the fraction of targets outside the head's bounds the right first diagnostics?
2. **Which trajectories should supply autonomous supervision?** With `dual_buffer=1` and `filter_failures=1`, we read the code as including non-intervened prefix chunks from an episode that ultimately succeeds through expert intervention. Is this intended for the paper's main recipe, or should that buffer contain only entirely intervention-free successful episodes? Should reproductions explicitly enable dual buffering, since the released parser defaults to `dual_buffer=0`?
3. **Which next experiment would best resolve the protocol gap?** Would you prioritize fresh online collection under the official head, full-weight/LoRA adaptation from the same task checkpoint on a matched correction stream, or another control? Could you share the exact command/config for the π0.5 main results, including noise representation, output bounds, buffer settings, expert seeding, replanning frequency and update budget?

Any pointers would be very helpful. The linked repository contains the adapter code, per-episode results, configuration manifests and inversion diagnostics.
