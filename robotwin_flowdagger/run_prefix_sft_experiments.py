"""Persistent eight-GPU queue for paired expert variants and a matched SFT baseline."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import traceback

from parallel_rounds import ROOT, MODEL_PYTHON, atomic, read, sha

OPENPI = ROOT.parent / 'RoboTwin/XPolicyLab/policy/Pi_05/openpi'
CONTROLS = ROOT / 'artifacts/controls_20261121'
TRAINER = ROOT / 'robotwin_flowdagger/train_pretrained_mixed_sft.py'
GROUPS = ('preserve_prefix23', 'all23', 'original50')


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(time.time() + 28800))


def immutable_json(path, value):
    if path.exists():
        assert read(path) == value, f'Existing plan changed: {path}'
    else:
        atomic(path, value)


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    source_rows = list(map(json.loads, (CONTROLS / 'results.jsonl').read_text().splitlines()))
    ids = read(CONTROLS / 'matched_expert_episode_ids.json')
    assert len(ids) == len(set(ids)) == 23
    selected = {}
    for variant in ('preserve_prefix', 'all'):
        rows = {r['environment_seed']: r for r in source_rows
                if r.get('kind') == 'recovery' and r.get('gate') == 'first_failure'
                and r.get('expert_variant') == variant and r.get('environment_seed') in ids}
        assert set(rows) == set(ids)
        trajectories = []
        for seed in sorted(ids):
            row = rows[seed]
            directory = Path(row['output'])
            meta = read(directory / 'metadata.json')
            assert row['completed_without_error'] and row['success'] and meta['success']
            assert 'error' not in meta and meta['expert_variant'] == variant
            assert meta['state_restore_error'] == 0 and meta['samples'] >= 50
            path = directory / 'trajectory.hdf5'
            assert path.is_file(), path
            trajectories.append(dict(environment_seed=seed, path=str(path), sha256=sha(path),
                metadata_sha256=sha(directory / 'metadata.json'), source=meta['source'],
                requested_intervene_s=meta['requested_intervene_s'],
                actual_takeover_s=meta['selected']['time_s'], selected_step=meta['selected']['step'],
                initial_block_positions=meta['initial_block_positions'],
                preserved_prefix=meta.get('preserved_prefix', 0)))
        selection = dict(expert_variant=variant, gate='first_failure', intervention_episodes=23,
            matched_episode_ids=sorted(ids), trajectories=trajectories,
            selection='Same source episodes successful for both experts; all recovery outcomes remain in original report')
        immutable_json(out / f'{variant}_selection.json', selection)
        selected[variant] = {r['environment_seed']: r for r in trajectories}
    for seed in ids:
        a, b = selected['all'][seed], selected['preserve_prefix'][seed]
        for key in ('source', 'requested_intervene_s', 'actual_takeover_s', 'selected_step', 'initial_block_positions'):
            assert a[key] == b[key], f'Unpaired takeover {seed}/{key}'
    scripts = ['train_pretrained_mixed_sft.py', 'evaluate_sft_checkpoint.py', 'evaluate_mixed_new100.py',
               'model_server.py', 'collect.py', 'analyze_prefix_sft.py']
    plan = dict(created_protocol='prefix_sft_matched_sources_v1', hostname=socket.gethostname(),
        groups=list(GROUPS), priority='preserve-prefix train and evaluate, paired all train and evaluate, matched original-only SFT',
        original_episodes=50, matched_intervention_episodes=23, matched_episode_ids=sorted(ids),
        selection_files={v: str(out / f'{v}_selection.json') for v in selected},
        selection_sha256={v: sha(out / f'{v}_selection.json') for v in selected},
        training=dict(initialization=str(ROOT / 'pretrained/pi05_base'), steps=10000, global_batch=64,
            seed=42, fsdp_devices=8, trainable='all parameters', ema=False, optimizer='fresh AdamW',
            peak_lr=2.5e-5, decay_steps=10000, decay_lr=2.5e-6, warmup_steps=1000,
            save_every=1000, mixed_batch=dict(original=32, intervention=32),
            original_only_batch=dict(original=64, intervention=0),
            sampling='uniform overlapping 50-frame chunks, stride 1, with replacement'),
        evaluation=dict(old50=[200025, 200074], new100=[300000, 300099], policy_seed=42,
            xla_flags='--xla_gpu_autotune_level=0', max_time_s=500, max_actions=1200,
            expert_intervention=False, gpu_assignment='scene index modulo 8',
            drift_handling='physical/state/prompt mismatch is an execution error; image drift reported and excluded from exact-input cohort'),
        source_scripts_sha256={name: sha(ROOT / 'robotwin_flowdagger' / name) for name in scripts},
        total_training_steps=30000, total_evaluation_episodes=450,
        limitations=['one training seed', 'expert variants have different trajectory lengths and target layouts',
                    '23 shared successful sources do not measure expert recovery coverage',
                    'legacy 29-recovery SFT 74% is contextual, not the matched expert contrast'])
    immutable_json(out / 'plan.json', plan)
    return plan


class Queue:
    def __init__(self, output):
        self.out = output
        self.plan = read(output / 'plan.json')
        self.child = None
        self.env = dict(os.environ, PYTHONPATH=str(OPENPI), XLA_FLAGS='--xla_gpu_autotune_level=0',
            XLA_PYTHON_CLIENT_PREALLOCATE='false', TOKENIZERS_PARALLELISM='false', TZ='Asia/Shanghai',
            CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7', PYTHONUNBUFFERED='1')
        self.tasks = []
        for group in GROUPS:
            self.tasks.extend([f'{group}/training', f'{group}/eval_old50', f'{group}/eval_new100'])

    def status(self, stage, **extra):
        completed = [name for name in self.tasks if (self.out / name / 'stage_complete.json').exists()]
        atomic(self.out / 'queue_status.json', dict(stage=stage, hostname=socket.gethostname(),
            pid=os.getpid(), updated_beijing=now(), completed_stages=completed,
            completed_stage_count=len(completed), planned_stage_count=len(self.tasks),
            planned_training_steps=30000, planned_evaluation_episodes=450, **extra))

    def check_sources(self):
        for name, expected in self.plan['source_scripts_sha256'].items():
            assert sha(ROOT / 'robotwin_flowdagger' / name) == expected, f'Source changed during queue: {name}'

    def stop_child(self):
        if self.child is not None and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGTERM)
            try:
                self.child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGKILL)
                self.child.wait(timeout=10)

    def run_command(self, command, log, stage):
        self.check_sources()
        log.parent.mkdir(parents=True, exist_ok=True)
        started = time.time()
        with log.open('a') as stream:
            stream.write('\nCOMMAND ' + json.dumps(command) + '\n')
            stream.flush()
            self.child = subprocess.Popen(command, cwd=ROOT, env=self.env,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            while self.child.poll() is None:
                extra = dict(child_pid=self.child.pid, log=str(log), elapsed_s=round(time.time() - started))
                if stage.endswith('/training') or stage in ('training', 'smoke_training'):
                    text = log.read_text(errors='replace')
                    steps = re.findall(r'Step (\d+):', text)
                    if steps:
                        extra['last_logged_step'] = int(steps[-1])
                if '/eval_' in stage or stage.startswith('eval_'):
                    status = self.out / stage / 'status.json'
                    if status.exists():
                        extra['evaluation'] = read(status)
                self.status(stage, **extra)
                time.sleep(20)
            code = self.child.returncode
            self.child = None
            if code:
                raise RuntimeError(f'{stage} exited {code}; inspect {log}')

    def source_args(self, group):
        if group == 'original50':
            return ['--original-only']
        variant = 'preserve_prefix' if group == 'preserve_prefix23' else 'all'
        return ['--recovery-manifest', str(self.out / f'{variant}_selection.json')]

    def gpu_training(self, command, log, stage):
        with (ROOT / '.parallel_scheduler.lock').open('a') as lock:
            self.status(stage, waiting_for='exclusive eight-GPU scheduler')
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(20)
            usage = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                '--format=csv,noheader,nounits'], text=True).splitlines()
            assert len(usage) == 8 and all(int(x) < 1000 for x in usage), 'GPUs occupied by another workload'
            self.run_command(command, log, stage)

    def analyze(self):
        subprocess.run([MODEL_PYTHON, str(ROOT / 'robotwin_flowdagger/analyze_prefix_sft.py'),
            '--output', str(self.out)], cwd=ROOT, env=self.env, check=True)

    def run(self):
        with (self.out / 'queue.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            atomic(self.out / 'queue_pid.json', dict(pid=os.getpid(), hostname=socket.gethostname(), started_beijing=now()))
            trainer = [MODEL_PYTHON, '-u', str(TRAINER)]
            # Validate every dataset without allocating GPU memory before starting any training.
            for group in GROUPS:
                dest = self.out / group / 'training'
                self.run_command(trainer + ['--output', str(dest), '--validate-only', *self.source_args(group)],
                    self.out / group / 'validation.log', f'validate_{group}')
            manifests = [read(self.out / g / 'training/dataset_manifest.json') for g in GROUPS]
            originals = [[r for r in m['trajectories'] if r['buffer'] == 'original'] for m in manifests]
            assert originals[0] == originals[1] == originals[2], 'Original demonstrations changed across groups'
            if not (self.out / 'smoke_complete.json').exists():
                self.gpu_training(trainer + ['--output', str(self.out / 'smoke'), '--steps', '2',
                    '--batch-size', '64', '--workers', '4', *self.source_args('preserve_prefix23')],
                    self.out / 'smoke.log', 'smoke_training')
                assert (self.out / 'smoke/checkpoints/1/_CHECKPOINT_METADATA').is_file()
                atomic(self.out / 'smoke_complete.json', dict(completed_beijing=now(), fresh_training_restart=True))
            for group in GROUPS:
                train_out = self.out / group / 'training'
                final = train_out / 'checkpoints/9999'
                marker = train_out / 'stage_complete.json'
                if not marker.exists():
                    assert not (train_out / 'checkpoints').exists(), 'Partial training exists; refusing to overwrite it'
                    self.gpu_training(trainer + ['--output', str(train_out), '--steps', '10000',
                        '--batch-size', '64', '--workers', '4', '--seed', '42', *self.source_args(group)],
                        self.out / group / 'training.log', f'{group}/training')
                    assert (final / 'params').is_dir() and (final / '_CHECKPOINT_METADATA').is_file()
                    atomic(marker, dict(completed_beijing=now(), checkpoint=str(final),
                        checkpoint_metadata_sha256=sha(final / '_CHECKPOINT_METADATA'),
                        config_sha256=sha(train_out / 'config.json')))
                else:
                    saved = read(marker)
                    assert sha(final / '_CHECKPOINT_METADATA') == saved['checkpoint_metadata_sha256']
                    assert sha(train_out / 'config.json') == saved['config_sha256']
                for cohort, script in [('old50', 'evaluate_sft_checkpoint.py'), ('new100', 'evaluate_mixed_new100.py')]:
                    stage = f'{group}/eval_{cohort}'
                    dest = self.out / stage
                    if not (dest / 'stage_complete.json').exists():
                        command = [MODEL_PYTHON, '-u', str(ROOT / 'robotwin_flowdagger' / script),
                                   '--checkpoint', str(final), '--output', str(dest)]
                        for attempt in range(2):
                            try:
                                self.run_command(command, self.out / group / f'evaluation_{cohort}.log', stage)
                                break
                            except RuntimeError:
                                if attempt:
                                    raise
                        status = read(dest / 'status.json')
                        assert status['stage'] == 'complete' and status['completed'] == status['planned']
                        atomic(dest / 'stage_complete.json', dict(completed_beijing=now(),
                            results_sha256=sha(dest / 'results.jsonl')))
                    self.analyze()
            self.status('complete')
            self.analyze()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    prepare(output)
    if args.prepare_only:
        return
    queue = Queue(output)
    def stop(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        queue.run()
    except BaseException:
        queue.stop_child()
        queue.status('failed', error=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
