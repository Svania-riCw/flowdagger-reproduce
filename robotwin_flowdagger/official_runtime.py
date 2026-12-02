"""Imports and shape adapters for the unmodified official FlowDAgger modules."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / 'official/flowdagger_pi05'
DEPS = ROOT / '.runtime/official_deps'


def setup():
    for path in (DEPS, OFFICIAL):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    # TFP 0.25 uses this JAX compatibility export, removed from the public namespace
    # in JAX 0.5. Re-export the same mapping without changing any math or packages.
    import jax
    from jax.interpreters import xla
    if not hasattr(xla, 'pytype_aval_mappings'):
        xla.pytype_aval_mappings = jax.core.pytype_aval_mappings


def observation(feature, state):
    import numpy as np
    return dict(pixels=np.asarray(feature, np.float32)[None, :, None],
                state=np.asarray(state, np.float32)[None, :, None])


def steering(seed, basis=10):
    setup()
    import numpy as np
    from steering_policy import SteeringPolicy
    return SteeringPolicy(seed, observation(np.zeros(2048), np.zeros(14)),
        np.zeros((1, basis, 32), np.float32), lr=1e-4, hidden_dims=(256, 256, 256),
        latent_dim=256, encoder_type='vlm_pi0', color_jitter=False,
        use_bottleneck=True, action_magnitude=3.0, num_cameras=3, output_bound='tanh')
