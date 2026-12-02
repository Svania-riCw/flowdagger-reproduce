"""Build dual buffers with the official inverter; reuse immutable per-source targets."""
import argparse
import hashlib
import json
import pickle
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]


def rpc(conn, **request):
    conn.send(request)
    response = conn.recv()
    if not response['ok']:
        raise RuntimeError(response['error'])
    return response['result']


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recovery', action='append', default=[])
    parser.add_argument('--autonomous', action='append', default=[])
    parser.add_argument('--output', required=True)
    parser.add_argument('--stride', type=int, default=25)
    parser.add_argument('--max-error', type=float, default=.001)
    parser.add_argument('--socket', default=str(ROOT / 'model.sock'))
    parser.add_argument('--cache-dir')
    args = parser.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out.parent / 'target_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    records, features, targets, buffers = [], [], [], []
    # A model socket is exclusive for this complete dataset operation.
    with Client(args.socket, family='AF_UNIX', authkey=b'local-flowdagger') as conn:
        for kind, directories in [('intervention', args.recovery), ('autonomous_success', args.autonomous)]:
            for value in dict.fromkeys(directories):
                directory = Path(value).resolve()
                meta = json.loads((directory / 'metadata.json').read_text())
                if not meta['success']:
                    records.append(dict(source=str(directory), buffer=kind, accepted=False, reason='trajectory_not_successful'))
                    continue
                sources = [directory / 'trajectory.pkl'] if kind == 'intervention' else sorted((directory / 'chunks').glob('*.pkl'))
                signature = dict(version=2, source=str(directory), buffer=kind, stride=args.stride,
                                 max_error=args.max_error, inverter='official_perstep_fp_K10_M5',
                                 base_checkpoint='blocks_ranking_rgb_8gpu/10000',
                                 files=[(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sources],
                                 metadata=(directory / 'metadata.json').read_text())
                digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
                cached = cache_dir / (digest + '.npz')
                cached_manifest = cache_dir / (digest + '.json')
                if cached.exists() and cached_manifest.exists():
                    with np.load(cached) as data:
                        features.extend(data['features'])
                        targets.extend(data['targets'])
                        buffers.extend([kind] * len(data['features']))
                    records.extend(json.loads(cached_manifest.read_text())['records'])
                    print('CACHE_HIT', directory, flush=True)
                    continue
                local_records, local_features, local_targets = [], [], []
                if kind == 'intervention':
                    with sources[0].open('rb') as stream:
                        trajectory = pickle.load(stream)
                    actions, observations = trajectory['actions'], trajectory['observations']
                    for index in range(0, len(actions) - 49, args.stride):
                        answer = rpc(conn, op='invert', obs=observations[index], actions=actions[index:index + 50])
                        accepted = answer['finite'] and answer['normalized_mse'] <= args.max_error
                        record = dict(source=str(directory), index=index, buffer=kind, accepted=accepted,
                                      **{k: v for k, v in answer.items() if k != 'noise'})
                        local_records.append(record)
                        print(json.dumps(record), flush=True)
                        if accepted:
                            local_features.append(rpc(conn, op='features', obs=observations[index]))
                            local_targets.append(answer['noise'])
                    del trajectory, actions, observations
                else:
                    for file in sources:
                        with file.open('rb') as stream:
                            chunk = pickle.load(stream)
                        local_features.append(rpc(conn, op='features', obs=chunk['obs']))
                        local_targets.append(chunk['noise'])
                        local_records.append(dict(source=str(file), buffer=kind, accepted=True))
                feature_array = np.stack(local_features) if local_features else np.empty((0, 2080), np.float32)
                target_array = np.stack(local_targets) if local_targets else np.empty((0, 50, 32), np.float32)
                temp = cached.with_suffix('.tmp.npz')
                np.savez_compressed(temp, features=feature_array, targets=target_array)
                temp.replace(cached)
                atomic_json(cached_manifest, dict(signature=signature, records=local_records))
                records.extend(local_records)
                features.extend(local_features)
                targets.extend(local_targets)
                buffers.extend([kind] * len(local_features))
                atomic_json(out.with_suffix('.manifest.json'), records)
    atomic_json(out.with_suffix('.manifest.json'), records)
    if not features:
        raise RuntimeError('No accurate targets; inspect manifest before training')
    temp = out.with_suffix('.tmp.npz')
    np.savez_compressed(temp, features=np.stack(features), targets=np.stack(targets), buffers=np.asarray(buffers))
    temp.replace(out)
    print('DATASET_COMPLETE', len(buffers), 'interventions', buffers.count('intervention'),
          'autonomous', buffers.count('autonomous_success'), flush=True)


if __name__ == '__main__':
    main()
