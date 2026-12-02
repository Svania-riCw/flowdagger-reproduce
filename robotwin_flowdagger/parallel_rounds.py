"""Resume round-synchronous DAgger with three simulator lanes and two FLORA engines."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
ROBO = ROOT.parent / 'RoboTwin'
MODEL_PYTHON = str(ROBO / 'XPolicyLab/policy/Pi_05/openpi/.venv/bin/python')
AUTH = b'local-flowdagger'


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rpc(socket, **request):
    with Client(str(socket), family='AF_UNIX', authkey=AUTH) as conn:
        conn.send(request)
        response = conn.recv()
    if not response['ok']:
        raise RuntimeError(response['error'])
    return response['result']


def call(command, log, env=None):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        stream.write('\nCOMMAND ' + json.dumps(command) + '\n')
        stream.flush()
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT, env=env)


def wait_ready(socket, timeout=1200):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if Path(socket).exists():
            try:
                return rpc(socket, op='ping')
            except (EOFError, ConnectionError, OSError):
                pass
        time.sleep(3)
    raise TimeoutError(f'Service did not become ready: {socket}')


class Experiment:
    def __init__(self, config):
        self.config = config
        self.out = ROOT / config['output']
        self.out.mkdir(parents=True, exist_ok=True)
        self.state = read(self.out / 'progress.json')
        self.primary = ROOT / 'model.sock'
        self.workers = queue.Queue()
        for worker in config['policy_workers']:
            self.workers.put(worker)
        self.rewards = queue.Queue()
        for worker in config['reward_workers']:
            self.rewards.put(worker)
        self.lock = threading.Lock()
        self.activity = {}
        self.state.setdefault('round_history', [])
        self.state['scheduler'] = '3 policy/simulator lanes, 2 persistent dense engines, 5-episode round barrier'

    def status(self, **updates):
        with self.lock:
            self.activity.update(updates)
            atomic(ROOT / self.config.get('activity_file', 'parallel_runtime/activity.json'), dict(updated_utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), **self.activity))

    def save(self):
        atomic(self.out / 'progress.json', self.state)

    def collect(self, worker, seed, latent, output):
        meta = output / 'metadata.json'
        if meta.exists():
            result = read(meta)
            if not result.get('completed_without_error', True):
                raise RuntimeError(f'An incomplete rollout cannot be reused: {output}')
            return result
        command = ['bash', str(ROOT / 'robotwin_flowdagger/run_env.sh'), 'rollout',
                   '--socket', worker['socket'], '--seed', str(seed), '--policy-seed', str(self.config.get('policy_seed', 42)),
                   '--max-time', '500', '--output', str(output)]
        if latent:
            command += ['--latent', str(latent)]
        environment = dict(os.environ, FLOWDAGGER_ENV_GPU=str(worker['simulation_gpu']))
        call(command, output.parent / (output.name + '.log'), environment)
        result = read(meta)
        if not result.get('completed_without_error'):
            raise RuntimeError(f'Incomplete rollout: {output}')
        return result

    def score(self, directory, seed):
        output = directory / 'dense_scores.jsonl'
        if output.exists():
            records = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
            if len(records) != 1:
                raise ValueError(f'Expected one complete dense record: {output}')
            return records[0]
        reward = self.rewards.get()
        try:
            metadata = read(directory / 'metadata.json')
            job = dict(id=f'rollout_{seed}', task=metadata['instruction'], videos=[str(directory / 'fresh_rollout.mp4')])
            (directory / 'rewarder_job.jsonl').write_text(json.dumps(job) + '\n')
            result = rpc(reward['socket'], op='score', job=job,
                         preflight=str(directory / 'rewarder_preflight.json'))
            assert len(result['frame_scores']) == result['num_frames']
            temp = output.with_suffix('.jsonl.tmp')
            temp.write_text(json.dumps(result) + '\n')
            temp.replace(output)
            atomic(directory / 'rewarder_runtime.json', dict(gpu=reward['gpu'], persistent=True,
                   socket=reward['socket'], invalid_clips=result['invalid_clips'],
                   source_video=str(directory / 'fresh_rollout.mp4')))
            return result
        finally:
            self.rewards.put(reward)

    def episode(self, seed, latent, round_number):
        worker = self.workers.get()
        try:
            start = time.monotonic()
            directory = self.out / f'rollout_{seed}'
            metadata = self.collect(worker, seed, latent, directory)
            record = dict(seed=seed, autonomous_success=metadata['success'],
                          latent_checkpoint=metadata.get('latent_checkpoint'), intervention=None,
                          worker=worker['name'], round=round_number)
            if metadata['success']:
                record['autonomous_buffer_source'] = str(directory)
            else:
                dense = self.score(directory, seed)
                if dense['invalid_clips']:
                    record['skip_reason'] = 'unparsed_dense_clip_requires_review'
                else:
                    spans = [s for s in dense['segments'] if s['score'] == 1 and s['end_s'] - s['start_s'] >= 1]
                    if spans:
                        trigger = spans[0]
                        recovery = self.out / f'recovery_{seed}'
                        steps = read(directory / 'steps.json')
                        selected = [s for s in steps if s['time_s'] <= trigger['start_s']][-1]
                        atomic(directory / 'intervention_selection.json', dict(trigger=trigger, selected_state=selected,
                               criterion='first fresh score=1 lasting >=1s; retrospective offline gate'))
                        if not (recovery / 'metadata.json').exists():
                            command = ['bash', str(ROOT / 'robotwin_flowdagger/run_env.sh'), 'recover',
                                       '--source', str(directory), '--intervene-time', str(trigger['start_s']),
                                       '--output', str(recovery)]
                            call(command, self.out / f'recovery_{seed}.log',
                                 dict(os.environ, FLOWDAGGER_ENV_GPU=str(worker['simulation_gpu'])))
                        correction = read(recovery / 'metadata.json')
                        record['intervention'] = dict(trigger=trigger, recovery_success=correction['success'], directory=str(recovery))
                        if correction['success']:
                            if 'pre-command' not in correction.get('state_timing', ''):
                                raise ValueError(f'Expert observation/action alignment is unspecified: {recovery}')
                            if not (recovery / 'trajectory.hdf5').exists():
                                call([MODEL_PYTHON, str(ROOT / 'robotwin_flowdagger/export_recovery.py'), str(recovery)],
                                     self.out / f'export_{seed}.log')
                    else:
                        record['skip_reason'] = 'no_sustained_score_1_failure; no fabricated label'
            record['elapsed_s'] = round(time.monotonic() - start, 2)
            return record
        finally:
            self.workers.put(worker)

    def add_episode(self, record):
        if record['seed'] in {r['seed'] for r in self.state['episodes']}:
            raise ValueError(f'Duplicate episode: {record["seed"]}')
        self.state['episodes'].append(record)
        self.state['episodes'].sort(key=lambda r: r['seed'])
        autonomous = record.get('autonomous_buffer_source')
        if autonomous and autonomous not in self.state['successful_autonomous']:
            self.state['successful_autonomous'].append(autonomous)
        recovery = record.get('intervention')
        if recovery and recovery['recovery_success'] and recovery['directory'] not in self.state['recoveries']:
            self.state['recoveries'].append(recovery['directory'])
        self.save()
        print(json.dumps(record), flush=True)

    def train_round(self, end, used_latent, batch):
        checkpoint = self.out / f'latent_{end:03d}.pkl'
        training_file = self.out / f'training_{end:03d}.json'
        if checkpoint.exists() and training_file.exists():
            self.state['latent_checkpoint'] = str(checkpoint)
            self.save()
            return
        self.status(phase='inversion_and_training', completed=len(self.state['episodes']), round_end=end,
                    active_seeds=[], current_latent=str(used_latent))
        dataset = self.out / f'round_{end:03d}.npz'
        command = [MODEL_PYTHON, str(ROOT / 'robotwin_flowdagger/prepare_targets.py'), '--output', str(dataset),
                   '--socket', str(self.primary), '--cache-dir', str(self.out / 'target_cache')]
        for directory in self.state['successful_autonomous']:
            command += ['--autonomous', directory]
        for directory in self.state['recoveries']:
            command += ['--recovery', directory]
        call(command, self.out / f'targets_{end:03d}.log')
        training = rpc(self.primary, op='train', dataset=str(dataset), output=str(checkpoint), seed=42, steps=2000)
        atomic(training_file, training)
        history = dict(round_end=end, input_latent=str(used_latent), output_latent=str(checkpoint),
                       output_sha256=sha(checkpoint), seeds=batch, buffer_counts=training['buffer_counts'],
                       policy_updates_only_after_all_round_jobs_complete=True)
        self.state['round_history'].append(history)
        self.state['latent_checkpoint'] = str(checkpoint)
        self.save()
        print('ROUND_TRAINED', json.dumps(history), flush=True)

    def adapt(self):
        seeds = self.config['seeds']
        size = self.config['round_size']
        for start in range(0, len(seeds), size):
            batch = seeds[start:start + size]
            end = start + len(batch)
            done = {r['seed'] for r in self.state['episodes']}
            pending = [seed for seed in batch if seed not in done]
            latent = self.state['latent_checkpoint']
            if pending:
                digest = sha(latent)
                self.status(phase='parallel_collection_scoring_recovery', round_end=end, active_seeds=pending,
                            current_latent=latent, current_latent_sha256=digest, completed=len(done))
                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                    futures = [pool.submit(self.episode, seed, latent, end) for seed in pending]
                    for future in concurrent.futures.as_completed(futures):
                        record = future.result()
                        self.add_episode(record)
                        self.status(completed=len(self.state['episodes']),
                                    active_seeds=[s for s in pending if s not in {r['seed'] for r in self.state['episodes']}])
                if sha(latent) != digest:
                    raise RuntimeError('Input checkpoint changed while a collection round was running')
            self.train_round(end, latent, batch)

    def evaluate_pair(self, seed, latent):
        worker = self.workers.get()
        try:
            evaluation = self.out / self.config.get('evaluation_subdir', 'heldout_evaluation')
            records = []
            for method in ['frozen', 'flowdagger']:
                directory = evaluation / f'{method}_{seed}'
                metadata = self.collect(worker, seed, None if method == 'frozen' else latent, directory)
                expected = None if method == 'frozen' else latent
                if metadata.get('latent_checkpoint') != expected:
                    raise ValueError(f'Evaluation checkpoint mismatch: {directory}')
                if metadata['seed'] != seed or metadata['policy_seed'] != self.config.get('policy_seed', 42):
                    raise ValueError(f'Evaluation seed mismatch: {directory}')
                records.append(dict(method=method, seed=seed, success=metadata['success'], steps=metadata['steps'],
                                    sim_time_s=metadata['sim_time_s'], latent_checkpoint=expected,
                                    expert_interventions=0, output=str(directory), worker=worker['name']))
            return records
        finally:
            self.workers.put(worker)

    def evaluate(self):
        latent = self.state['latent_checkpoint']
        checkpoint_hash = sha(latent)
        evaluation = self.out / self.config.get('evaluation_subdir', 'heldout_evaluation')
        evaluation.mkdir(exist_ok=True)
        results = []
        self.status(phase='parallel_expert_free_evaluation', current_latent=latent, evaluation_pairs_completed=0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.config['policy_workers'])) as pool:
            futures = [pool.submit(self.evaluate_pair, seed, latent) for seed in self.config['heldout_seeds']]
            for future in concurrent.futures.as_completed(futures):
                records = future.result()
                results.extend(records)
                results.sort(key=lambda r: (r['seed'], r['method']))
                temp = evaluation / 'results.jsonl.tmp'
                temp.write_text(''.join(json.dumps(r) + '\n' for r in results))
                temp.replace(evaluation / 'results.jsonl')
                print('EVALUATION_PAIR', json.dumps(records), flush=True)
                self.status(evaluation_pairs_completed=len(results) // 2)
        assert sha(latent) == checkpoint_hash
        count = len(self.config['heldout_seeds'])
        summary = {method: dict(episodes=count, successes=sum(r['success'] for r in results if r['method'] == method))
                   for method in ['frozen', 'flowdagger']}
        summary['protocol'] = dict(paired_initial_seeds=True, expert_free=True, training_seed=42,
                                   holdout_seeds=self.config['heldout_seeds'], pilot=False, latent=latent,
                                   latent_sha256=checkpoint_hash, parallel_workers=len(self.config['policy_workers']),
                                   policy_noise_seed=self.config.get('policy_seed', 42),
                                   compiler_protocol=self.config.get('compiler_protocol', 'legacy_autotune'))
        atomic(evaluation / 'summary.json', summary)
        return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'parallel_runtime/config.json'))
    args = parser.parse_args()
    lock = (ROOT / '.parallel_scheduler.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read(args.config)
    # The old scheduler was detached without killing the active collection child.
    # Preserve and reuse its finished video/snapshots before changing GPU assignments.
    pid = config.get('drain_rollout_pid')
    if pid:
        while Path(f'/proc/{pid}/cmdline').exists():
            command = Path(f'/proc/{pid}/cmdline').read_bytes()
            if b'robotwin_flowdagger/collect.py' not in command:
                break
            print('WAIT_EXISTING_ROLLOUT', pid, flush=True)
            time.sleep(10)
    for worker in config['policy_workers'] + config['reward_workers']:
        wait_ready(worker['socket'])
        print('SERVICE_READY', json.dumps(worker), flush=True)
    experiment = Experiment(config)
    try:
        atomic(ROOT / 'experiment_status.json', dict(stage='adapting_parallel', config=args.config,
               completed_before_switch=len(experiment.state['episodes']), output=str(experiment.out),
               note='single training seed; retain original 5-episode update boundaries'))
        experiment.adapt()
        summary = experiment.evaluate()
        atomic(ROOT / 'experiment_status.json', dict(stage='complete', summary=summary,
               summary_path=str(experiment.out / 'heldout_evaluation/summary.json'),
               note='single-seed RoboTwin/FLORA method variant; not the paper full benchmark'))
        experiment.status(phase='complete', summary=summary)
        print('ADAPTATION_AND_EVALUATION_COMPLETE', json.dumps(summary), flush=True)
    except BaseException:
        atomic(ROOT / 'experiment_status.json', dict(stage='failed', log=str(ROOT / 'parallel_runtime/scheduler.log'),
               error=traceback.format_exc(), completed=len(experiment.state['episodes'])))
        raise


if __name__ == '__main__':
    main()
