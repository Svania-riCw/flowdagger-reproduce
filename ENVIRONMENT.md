# Recorded environment

| Component | Recorded version/setup |
|---|---|
| GPU | NVIDIA H20; 8 devices |
| Python, model side | 3.11 |
| JAX / JAXlib | 0.5.3 / 0.5.3 |
| Flax | 0.10.2 |
| Optax | 0.2.4 |
| Orbax checkpoint | 0.11.13 |
| Simulation | Separate RoboTwin evaluation environment |
| Inference compiler protocol | `--xla_gpu_autotune_level=0` |

These versions describe the runs, not a complete environment lockfile. The snapshot's `official/flowdagger_pi05/requirements.txt` belongs to the original upstream environment and should not be treated as the exact local environment.

For the local official-code bridge, extra packages were installed in the project's `.runtime/official_deps/` directory, leaving the model environment unchanged:

```bash
uv pip install --python /path/to/openpi/.venv/bin/python \
  --target .runtime/official_deps --no-deps \
  gym==0.26.2 gym-notices==0.0.8 distrax==0.1.5 \
  tensorflow-probability==0.25.0 dm-tree==0.1.8 gast==0.6.0 \
  decorator==5.1.1 cloudpickle==3.1.1 dm-env==1.6
```

The `--no-deps` command assumes a working OpenPI environment with the remaining transitive dependencies already present. It is not sufficient to build an environment from scratch. `official_runtime.py` adds the isolated directory to `sys.path` and exposes the JAX compatibility symbol expected by TFP. It does not change the upstream network, loss or optimizer equations.

`run_env.sh`, `run_server.sh` and `run_reward_server.sh` record the original interpreter and rendering paths. Relocate them and inspect your installation's CUDA/EGL/Vulkan configuration before running. The model environment and the simulator environment serve different purposes.

Archived manifests and plans under `results/` describe local dataset/checkpoint paths that must be supplied separately. Do not copy archived queue status files into a live output directory and expect missing stages or data to be reconstructed.
