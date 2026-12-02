# RoboTwin transfer: SFT with correction data outperforms our FlowDAgger adaptation — recommended recipe?

Hi, thanks for releasing FlowDAgger and the reference implementation.

We are transferring the method to RoboTwin's `blocks_ranking_rgb` task: a bimanual robot arranges red, green and blue blocks from left to right. We find that full-model SFT with expert correction data outperforms our FlowDAgger adaptation. **Our main question is whether this is likely a configuration issue or whether fresh on-policy collection is essential to obtaining the reported benefits.**

[Code, configurations and results](https://github.com/Svania-riCw/flowdagger-reproduce)

### Data and evaluation

We use 50 original successful demonstrations and 29 successful expert recovery suffixes collected from saved failure states. An expert takes over from the failure state and completes the task; the preceding autonomous rollout is not treated as expert demonstration data.

Training/adaptation and testing use the same RoboTwin `demo_clean` configuration and a fixed instruction: “Place the red, green, and blue blocks in a row from left to right.” Test episodes use different environment seeds to generate different block initializations (positions, orientations and task-sampled size), with no added domain or language shift. This is an **in-distribution initialization test**, not a clean/randomized or seen/unseen comparison.

Each model is tested on the same **150 episodes**, using environment seeds **200025–200074 and 300000–300099**, separate from adaptation seeds. Evaluation is fully autonomous with RoboTwin's official success criterion and a fixed policy noise seed of 42.

### Results: what changes between methods?

| Method | Trainable parameters and training data | Success on the same 150 test episodes |
|---|---|---:|
| π0.5 SFT on this task | Full model; original 50 demonstrations only | **90/150 (60%)** |
| π0.5 SFT with DAgger-style correction data | Full model; same original 50 + 29 expert recovery suffixes | **111/150 (74%)** |
| FlowDAgger adaptation using official training modules | Noise head only; frozen task-specific π0.5; inverted corrections + successful autonomous chunks, including prefixes from successfully rescued episodes | **40%, 36%, 40%; mean 38.7%** |

The first two rows start from generic `pi05_base` and share training seed 42, 10,000 updates, batch 64 and the same learning-rate schedule, with EMA disabled. The second row changes the training data mixture: each batch contains 32 original and 32 correction samples, instead of 64 original samples. It uses previously collected corrections, not a fresh online DAgger loop.

The third row uses training seeds 42/43/44 on one shared historical dataset. It freezes an older task checkpoint trained on the original 50 demonstrations and continuously trains the noise head for 4,000 updates. **It is a comparison of complete adaptation recipes, not a matched-initialization or matched-compute ablation.**

For the third row, we directly call the released network, buffer insertion/filtering, dual-buffer sampling, inversion and continuous training loop at commit [`3426f24`](https://github.com/microsoft/FlowDAgger/tree/3426f246510fd67a9e39c3c08bd5b02d586ad688). Our adapter handles RoboTwin's three-camera/14-D action interface and reads saved episodes instead of collecting fresh ones. Settings include DCT10 noise coefficients, tanh ±3, Adam `1e-4`, batch 256 with a 1:1 buffer mixture, and no initial expert-only seeding. Unlike the reference MetaWorld example, we execute 50-action chunks.

### Questions

1. **What experiment would you prioritize to make this comparison informative?** In particular, should we first collect fresh trajectories under the evolving FlowDAgger head, or compare against full-weight/LoRA adaptation starting from the same task checkpoint and using the same correction stream? Our correction-data SFT also differs from the paper's offline-demonstration SFT baseline.
2. **Which noise-head configuration is recommended for bimanual transfer?** For `50 × 32` noise, should we use default DCT10 + tanh ±3, or full noise with a linear output? Full-noise inversion error is small before projection, but we have not yet established reconstruction fidelity after DCT projection or prediction by the bounded head.
3. **Is our autonomous-buffer interpretation correct?** With `dual_buffer=1` and `filter_failures=1`, should non-intervened prefixes of episodes ultimately rescued by the expert enter the autonomous buffer, even if those prefixes led to the failure state? Is this the intended configuration for the main π0.5 results?

Could you share the recommended command/configuration for this transfer, particularly buffer settings, noise representation, expert seeding, replanning frequency and update budget? Thanks for any guidance.
