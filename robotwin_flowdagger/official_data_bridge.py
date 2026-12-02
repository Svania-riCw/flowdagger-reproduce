"""Turn saved RoboTwin rollouts and corrected suffixes into official trajectory inputs."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
from multiprocessing.connection import Client
from parallel_rounds import ROOT, read, atomic, sha
from official_runtime import setup
setup()
from train_utils import _project_noise_to_basis

BASE = ROOT.parent / 'RoboTwin/policy/pi05/checkpoints/pi05_robotwin_8gpu_bs64_10k_blocks_ranking_rgb/blocks_ranking_rgb_8gpu/10000'
SOURCE = ROOT / 'artifacts/adaptation_seed42'


def sources():
    episodes = read(SOURCE / 'progress.json')['episodes']
    records = []
    assert len(episodes) == 48
    for episode in episodes:
        seed = episode['seed']
        source = SOURCE / f'rollout_{seed}'
        meta = read(source / 'metadata.json')
        correction = episode.get('intervention') or {}
        recovery = SOURCE / f'recovery_{seed}' if correction.get('recovery_success') else None
        assert bool(meta['success']) == bool(episode['autonomous_success'])
        success = bool(meta['success'] or recovery)
        record = dict(seed=seed, source=str(source), source_metadata_sha256=sha(source / 'metadata.json'),
            success=success, kind='autonomous_success' if meta['success'] else 'rescued' if recovery else 'failed',
            recovery=str(recovery) if recovery else None, chunks=read(source / 'chunks.json'),
            chunk_hashes={p.name: sha(p) for p in sorted((source / 'chunks').glob('*.pkl'))},
            source_steps=int(meta['steps']))
        if recovery:
            correction_meta = read(recovery / 'metadata.json')
            assert correction_meta['success'] and 'error' not in correction_meta
            record.update(recovery_metadata_sha256=sha(recovery / 'metadata.json'),
                recovery_trajectory_sha256=sha(recovery / 'trajectory.pkl'),
                selected_step=correction_meta['selected']['step'],
                selected_time_s=correction_meta['selected']['time_s'])
        records.append(record)
    assert sum(r['kind'] == 'rescued' for r in records) == 29
    assert sum(r['kind'] == 'autonomous_success' for r in records) == 16
    return records


def rpc(conn, **request):
    conn.send(request)
    result = conn.recv()
    if not result['ok']:
        raise RuntimeError(result['error'])
    return result['result']


def prepare_episode(record, directory, sock, basis=10):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'episode_{record["seed"]}.npz'
    manifest_path = path.with_suffix('.json')
    signature = dict(source=record, base_checkpoint=str(BASE), noise_basis_k=basis,
        official_feature='unmasked VLM prefix mean, all three cameras + raw14-D state',
        autonomous_prefix='complete 50-action chunks before takeover; boundary-crossing chunk excluded',
        expert_chunks='50 consecutive expert samples, tail padded with last sample', mse_threshold=0.001)
    if path.exists() and manifest_path.exists():
        old = read(manifest_path)
        assert old['signature'] == signature
        assert old['dataset_sha256'] == sha(path)
        return old
    features, states, targets, flags, provenance = [], [], [], [], []
    if record['success']:
        with Client(sock, family='AF_UNIX', authkey=b'local-flowdagger') as conn:
            ping = rpc(conn, op='ping')
            assert ping['official_bridge'] and ping['model_checkpoint'] == str(BASE)
            source = Path(record['source'])
            for chunk in record['chunks']:
                if record['kind'] == 'rescued' and chunk['step'] + 50 > record['selected_step']:
                    continue
                file = source / 'chunks' / f'{chunk["index"]:06d}.pkl'
                assert sha(file) == record['chunk_hashes'][file.name]
                with file.open('rb') as stream:
                    data = pickle.load(stream)
                obs = data['obs']
                features.append(rpc(conn, op='features', obs=obs))
                states.append(np.asarray(obs['state'], np.float32))
                targets.append(_project_noise_to_basis(np.asarray(data['noise'], np.float32), basis))
                flags.append(False)
                provenance.append(dict(kind='autonomous', source=str(file), step=chunk['step']))
            if record['kind'] == 'rescued':
                recovery = Path(record['recovery'])
                assert sha(recovery / 'trajectory.pkl') == record['recovery_trajectory_sha256']
                with (recovery / 'trajectory.pkl').open('rb') as stream:
                    trajectory = pickle.load(stream)
                actions = trajectory['actions']
                for index in range(0, len(actions), 50):
                    obs = trajectory['observations'][index]
                    target = np.asarray(actions[index:index + 50], np.float32)
                    if len(target) < 50:
                        target = np.concatenate([target, np.repeat(target[-1:], 50 - len(target), axis=0)])
                    answer = rpc(conn, op='invert', obs=obs, actions=target)
                    accepted = answer['finite'] and answer['normalized_mse'] <= 0.001
                    provenance.append(dict(kind='intervention', index=index, accepted=accepted,
                        mse=answer['normalized_mse'], raw_mse=answer['raw_mse']))
                    if accepted:
                        features.append(rpc(conn, op='features', obs=obs))
                        states.append(np.asarray(obs['state'], np.float32))
                        targets.append(_project_noise_to_basis(answer['noise'], basis))
                        flags.append(True)
                assert any(flags), f'No accurate expert chunks for {record["seed"]}'
    arrays = dict(features=np.asarray(features, np.float32).reshape(-1, 2048),
        states=np.asarray(states, np.float32).reshape(-1, 14),
        targets=np.asarray(targets, np.float32).reshape(-1, basis, 32),
        intervention_flags=np.asarray(flags, bool))
    assert all(np.isfinite(arrays[k]).all() for k in ('features', 'states', 'targets'))
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **arrays)
    temp.replace(path)
    result = dict(signature=signature, seed=record['seed'], kind=record['kind'], success=record['success'],
        dataset=str(path), dataset_sha256=sha(path), samples=len(flags),
        intervention_samples=sum(flags), autonomous_samples=len(flags) - sum(flags),
        rescued_prefix_samples=len(flags) - sum(flags) if record['kind'] == 'rescued' else 0,
        provenance=provenance)
    atomic(manifest_path, result)
    return result


def load_episode(path):
    with np.load(path) as data:
        x = {k: data[k] for k in data.files}
    meta = read(Path(path).with_suffix('.json'))
    n = len(x['targets'])
    observations = [dict(pixels=x['features'][i][None, :, None], state=x['states'][i][None, :, None]) for i in range(n)]
    if not observations:
        observations = [dict(pixels=np.zeros((1, 2048, 1), np.float32), state=np.zeros((1, 14, 1), np.float32))]
    else:
        observations.append(observations[-1])  # next_obs is unused by official BC loss.
    return dict(observations=observations, actions=list(x['targets']),
        intervention_flags=list(x['intervention_flags']), rewards=np.zeros(n, np.float32),
        masks=np.ones(n, np.float32), is_success=meta['success'],
        episode_return=float(meta['success']), env_steps=meta['signature']['source']['source_steps'],
        fixed_source_seed=meta['seed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    atomic(args.output, sources())
