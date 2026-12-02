"""RoboTwin I/O for official FlowDAgger features, inversion, and steering head."""
import argparse
import os
from pathlib import Path
import pickle
import traceback
from multiprocessing.connection import Listener

from official_runtime import setup, observation, steering
setup()
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from openpi.models import model as model_lib
from openpi.models.pi0 import make_attn_mask
from model_server import Backend
from train_utils import _expand_noise_basis, _extract_vlm_features


class OfficialBackend(Backend):
    def __init__(self, out):
        super().__init__(out)
        graphdef, state = nnx.split(self.policy._model)
        def prefix(state, obs):
            model = nnx.merge(graphdef, state)
            obs = model_lib.preprocess_observation(None, obs, train=False)
            tokens, mask, ar = model.embed_prefix(obs)
            positions = jnp.cumsum(mask, axis=1) - 1
            (encoded, _), _ = model.PaliGemma.llm([tokens, None],
                mask=make_attn_mask(mask, ar), positions=positions)
            return encoded
        self.prefix = jax.jit(prefix)
        self.base_state = state
        self.official_agent = None
        self.official_payload = None

    def get_prefix_rep(self, obs):
        return self.prefix(self.base_state, self.processed(obs)), None

    def official_feature(self, obs):
        # Call the exact official pooling helper; proprioception remains raw14-D.
        return _extract_vlm_features(self, obs)

    def handle(self, message):
        op = message['op']
        if op == 'ping':
            return dict(super().handle(message), official_bridge=True,
                official_checkpoint=self.official_payload.get('source_checkpoint') if self.official_payload else None)
        if op == 'features':
            return self.official_feature(message['obs'])
        if op == 'load_latent':
            with Path(message['path']).open('rb') as stream:
                payload = pickle.load(stream)
            assert payload['format'] == 'official_flowdagger_steering_v1'
            assert payload['base_checkpoint'] == self.model_checkpoint
            self.official_agent = steering(payload['seed'], payload['noise_basis_k'])
            self.official_agent._actor = self.official_agent._actor.replace(params=payload['params'])
            self.official_payload = payload
            return {k: v for k, v in payload.items() if k != 'params'}
        if op == 'infer' and message.get('adapted'):
            assert self.official_agent is not None
            obs = message['obs']
            coeff = self.official_agent.sample_actions(observation(self.official_feature(obs), obs['state']))
            coeff = np.asarray(coeff).reshape(self.official_agent.action_chunk_shape)
            noise = np.asarray(_expand_noise_basis(coeff, action_horizon=self.shape[0]))[0]
            result = self.policy.infer(obs, noise=noise)
            return dict(actions=np.asarray(result['actions']), noise=noise)
        return super().handle(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--socket', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    backend = OfficialBackend(args.output)
    path = Path(args.socket)
    if path.exists():
        path.unlink()
    with Listener(str(path), family='AF_UNIX', authkey=b'local-flowdagger') as listener:
        print('OFFICIAL_MODEL_READY', flush=True)
        while True:
            try:
                conn = listener.accept()
            except (EOFError, ConnectionError, OSError):
                continue
            with conn:
                while True:
                    try:
                        message = conn.recv()
                    except (EOFError, ConnectionError, OSError):
                        break
                    try:
                        result = backend.handle(message)
                        conn.send(dict(ok=True, result=result))
                    except (ConnectionError, OSError):
                        break
                    except Exception:
                        try:
                            conn.send(dict(ok=False, error=traceback.format_exc()))
                        except (ConnectionError, OSError):
                            break


if __name__ == '__main__':
    main()
