"""Use the official actor, buffers, insertion, and continuous update loop on saved data."""
import argparse
import json
from pathlib import Path
import pickle

from official_runtime import setup, steering
setup()
import gym
import jax
import numpy as np
from buffer import ReplayBuffer
from launch_util import AttrDict
import dagger_loop
from official_data_bridge import load_episode, BASE
from parallel_rounds import read, atomic, sha


class Logger:
    def __init__(self, output):
        self.output = output

    def log(self, value, step):
        clean = {k: float(v) if np.isscalar(v) else str(v) for k, v in value.items()}
        with (self.output / 'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(step=step, **clean)) + '\n')
        if 'training/bc_loss' in value:
            print('OFFICIAL_UPDATE', step, float(value['training/bc_loss']), flush=True)
        atomic(self.output / 'progress.json', dict(step=step, metrics=clean))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--updates', type=int, default=4000)
    parser.add_argument('--probe-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    index = read(args.dataset)
    agent = steering(args.seed)
    obs_space = gym.spaces.Dict(dict(pixels=gym.spaces.Box(-1e6, 1e6, (2048, 1), np.float32),
        state=gym.spaces.Box(-1e6, 1e6, (14, 1), np.float32)))
    action_space = gym.spaces.Box(-1e6, 1e6, (10, 32), np.float32)
    intervention = ReplayBuffer(obs_space, action_space, 10000)
    autonomous = ReplayBuffer(obs_space, action_space, 10000)
    intervention.seed(args.seed)
    autonomous.seed(args.seed + 1)
    variant = AttrDict(seed=args.seed, dual_buffer=1, dual_buffer_auto_frac=0.5,
        filter_failures=1, filter_autonomous=0, add_states=1, query_freq=50,
        intervention_weight=1.0, pre_intervention_weight=1.0, discount=0.99,
        bc_steps_per_episode=100 if not args.probe_only else args.updates,
        bc_batch_size=256, seed_expert_episodes=0, start_online_updates=1,
        log_interval=10, eval_interval=10**9, checkpoint_interval=1000 if not args.probe_only else -1,
        max_steps=args.updates - 1, render=0, outputdir=str(args.output),
        action_magnitude=3.0, train_kwargs=dict(encoder_type='vlm_pi0'))
    atomic(args.output / 'config.json', dict(variant, seed=args.seed,
        fixed_dataset_sha256=sha(args.dataset), official_updates=args.updates,
        official_loop_bound='max_steps=updates-1 because upstream loop uses <= and >',
        encoder='official unmasked VLM prefix mean + raw14-D state',
        actor_kwargs=dict(lr=1e-4, hidden_dims=[256,256,256], latent_dim=256,
            use_bottleneck=True, action_magnitude=3.0, output_bound='tanh', noise_basis_k=10),
        collection='fixed saved trajectories, not fresh on-policy collection'))
    cursor = 0
    def replay(*positional, **kwargs):
        nonlocal cursor
        assert cursor < len(index), 'Saved dataset exhausted; refusing to silently cycle data'
        item = index[cursor]
        cursor += 1
        traj = load_episode(item['dataset'])
        with (args.output / 'replayed_episodes.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(index=cursor, seed=item['seed'], kind=item['kind'],
                success=item['success'], expert_chunks=item['intervention_samples'],
                autonomous_chunks=item['autonomous_samples'])) + '\n')
        return traj
    def defer_eval(*positional, **kwargs):
        print('OFFICIAL_EVALUATION_DEFERRED_TO_PAIRED_ROBOTWIN_QUEUE', flush=True)
    # Only replace the environment data source and the MetaWorld-specific evaluator.
    # All buffer filtering/routing, batch mixing, optimizer updates and head code are upstream.
    dagger_loop.collect_traj = replay
    dagger_loop.perform_control_eval = defer_eval
    dagger_loop.flowdagger_training_loop(variant, agent, None, None, intervention, Logger(args.output),
        autonomous_buffer=autonomous)
    actual = int(agent._actor.step)
    assert actual == args.updates, (actual, args.updates)
    assert len(intervention) > 0 and len(autonomous) > 0
    # The upstream loop already saves when the final step hits checkpoint_interval.
    if not (args.output / f'checkpoint{actual}').exists():
        agent.save_checkpoint(str(args.output), actual, actual)
    params = jax.device_get(agent._actor.params)
    payload = dict(format='official_flowdagger_steering_v1', seed=args.seed,
        params=params, noise_basis_k=10, feature_dim=2048, state_dim=14,
        base_checkpoint=str(BASE), source_checkpoint=str(args.output.resolve()), updates=actual,
        fixed_dataset_sha256=sha(args.dataset))
    path = args.output / 'official_head.pkl'
    with path.open('wb') as stream:
        pickle.dump(payload, stream)
    summary = dict(completed=True, seed=args.seed, updates=actual, replayed_episodes=cursor,
        intervention_buffer=len(intervention), autonomous_buffer=len(autonomous),
        head=str(path.resolve()), head_sha256=sha(path))
    atomic(args.output / 'summary.json', summary)
    print('OFFICIAL_TRAINING_COMPLETE', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
