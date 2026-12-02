"""Evaluate an existing head on a new paired environment-seed set, without training."""
import argparse
import fcntl
import json
from pathlib import Path
import time
import traceback

from parallel_rounds import ROOT, Experiment, atomic, read, sha, wait_ready


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed-start', type=int, default=200050)
    parser.add_argument('--episodes', type=int, default=25)
    parser.add_argument('--latent', default=str(ROOT / 'artifacts/adaptation_seed42/latent_048.pkl'))
    parser.add_argument('--output', required=True)
    parser.add_argument('--compiler-protocol', choices=['legacy_autotune','reproducible'], default='legacy_autotune')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / '.parallel_scheduler.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    original = read(ROOT / 'parallel_runtime/config.json')
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    if set(seeds) & (set(original['heldout_seeds']) | set(original['seeds'])):
        raise ValueError('New evaluation seeds overlap the original adaptation/evaluation set')
    latent = str(Path(args.latent).resolve())
    workers=original['policy_workers']
    if args.compiler_protocol=='reproducible':
        workers=[dict(name=f'repro_gpu{gpu}',model_gpu=gpu,simulation_gpu=gpu,
                      socket=str(ROOT/f'parallel_runtime/repro_gpu{gpu}.sock')) for gpu in range(8)]
    config = dict(output=str(output), evaluation_subdir='.', activity_file=str(output / 'activity.json'),
                  policy_workers=workers, reward_workers=[], heldout_seeds=seeds,
                  compiler_protocol=args.compiler_protocol,
                  policy_seed=42, training_seed=42, latent_checkpoint=latent, latent_sha256=sha(latent),
                  base_checkpoint=original['base_checkpoint'], mode='evaluation_only_new_environment_seeds',
                  expert_interventions=0, previous_summary=str(ROOT / 'artifacts/adaptation_seed42/heldout_evaluation/summary.json'))
    config_path = output / 'config.json'
    if config_path.exists() and read(config_path) != config:
        raise ValueError('Existing evaluation output has a different configuration')
    atomic(config_path, config)
    if not (output / 'progress.json').exists():
        atomic(output / 'progress.json', dict(episodes=[], successful_autonomous=[], recoveries=[],
                                             latent_checkpoint=latent, evaluation_only=True))
    else:
        if read(output / 'progress.json')['latent_checkpoint'] != latent:
            raise ValueError('Resume checkpoint mismatch')
    for worker in config['policy_workers']:
        ready=wait_ready(worker['socket'])
        if args.compiler_protocol=='reproducible' and ready.get('xla_flags')!='--xla_gpu_autotune_level=0':
            raise RuntimeError(f'Unexpected compiler protocol: {ready}')
        print('SERVICE_READY', json.dumps(worker), flush=True)
    experiment = Experiment(config)
    atomic(output / 'status.json', dict(stage='evaluating', started_utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()),
                                      config=str(config_path), total_pairs=len(seeds)))
    try:
        summary = experiment.evaluate()
        if summary['protocol']['latent_sha256'] != config['latent_sha256']:
            raise RuntimeError('Checkpoint changed since evaluation was configured')
        atomic(output / 'status.json', dict(stage='complete', summary=summary))
        experiment.status(phase='complete', summary=summary)
        print('REEVALUATION_COMPLETE', json.dumps(summary), flush=True)
    except BaseException:
        atomic(output / 'status.json', dict(stage='failed', error=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
