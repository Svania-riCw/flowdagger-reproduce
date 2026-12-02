"""EMA-only mixed-SFT ablation with persistent eight-GPU training/evaluation queue."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import signal
import socket
import traceback

from parallel_rounds import ROOT, MODEL_PYTHON, atomic, read, sha
from run_prefix_sft_experiments import Queue, immutable_json, now

REFERENCE = ROOT / 'artifacts/pretrained_mixed_sft_20261124'
TRAINER = ROOT / 'robotwin_flowdagger/train_pretrained_mixed_sft.py'


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    assert read(ROOT / 'artifacts/prefix_sft_controls_20261126/queue_status.json')['stage'] == 'complete'
    config = read(REFERENCE / 'train_seed42/config.json')
    assert config['ema'] is False and config['steps'] == 10000 and config['batch_size'] == 64
    assert config['seed'] == 42 and config['source_samples_per_batch'] == {'original': 32, 'intervention': 32}
    manifest = REFERENCE / 'train_seed42/dataset_manifest.json'
    data = read(manifest)
    assert data['original_episodes'] == 50 and data['intervention_episodes'] == 29
    source_dir = ROOT / 'robotwin_flowdagger'
    openpi = ROOT.parent / 'RoboTwin/XPolicyLab/policy/Pi_05/openpi'
    sources = [source_dir / n for n in ('train_pretrained_mixed_sft.py', 'evaluate_sft_checkpoint.py',
        'evaluate_mixed_new100.py', 'model_server.py', 'collect.py', 'run_prefix_sft_experiments.py',
        'run_ema_mixed_sft.py', 'analyze_ema_sft.py', 'analyze_prefix_sft.py')]
    sources += [openpi / 'scripts/train.py', openpi / 'src/openpi/training/checkpoints.py']
    plan = dict(protocol='mixed_sft_ema099_ablation_v1', hostname=socket.gethostname(),
        reference_output=str(REFERENCE), reference_config_sha256=sha(REFERENCE / 'train_seed42/config.json'),
        reference_dataset_manifest=str(manifest), reference_dataset_manifest_sha256=sha(manifest),
        changed_variable='ema_decay: None -> 0.99; inference uses the EMA weights saved under params/',
        training=dict(initialization=str(ROOT / 'pretrained/pi05_base'), ema_decay=0.99, steps=10000,
            global_batch=64, original_per_batch=32, intervention_per_batch=32, seed=42, fsdp_devices=8,
            trainable='all model parameters', optimizer='fresh AdamW', warmup_steps=1000, peak_lr=2.5e-5,
            decay_steps=10000, decay_lr=2.5e-6, save_interval=1000,
            data='identical original50 + legacy all29 trajectories and order, no preserved-prefix data',
            sampling='same replacement sampler and seed; 50-action chunks, stride 1'),
        evaluation=dict(old50=[200025, 200074], new100=[300000, 300099], policy_seed=42,
            xla_flags='--xla_gpu_autotune_level=0', max_actions=1200, max_time_s=500,
            expert_intervention=False, gpu_assignment='scene index modulo 8',
            checkpoint='9999, fixed in advance; no best-checkpoint selection'),
        total_training_steps=10000, total_evaluation_episodes=150,
        source_scripts_sha256={str(p): sha(p) for p in sources},
        caveats=['one training seed; isolates EMA for this mixed-SFT recipe',
                 'historical original-only EMA baseline also has a different learning-rate schedule',
                 'physical inputs must match; exact-image cohorts and visual drift reported separately'])
    immutable_json(out / 'plan.json', plan)
    snapshot = out / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for path in sources:
        target = snapshot / (path.name if path.parent == source_dir else 'openpi_' + path.name)
        if target.exists():
            assert sha(target) == sha(path)
        else:
            shutil.copy2(path, target)
    return plan


class EMAQueue(Queue):
    def __init__(self, output):
        super().__init__(output)
        self.tasks = ['training', 'eval_old50', 'eval_new100']

    def status(self, stage, **extra):
        completed = [name for name in self.tasks if (self.out / name / 'stage_complete.json').exists()]
        atomic(self.out / 'queue_status.json', dict(stage=stage, hostname=socket.gethostname(),
            pid=os.getpid(), updated_beijing=now(), completed_stages=completed,
            completed_stage_count=len(completed), planned_stage_count=3,
            planned_training_steps=10000, planned_evaluation_episodes=150, **extra))

    def check_sources(self):
        for name, expected in self.plan['source_scripts_sha256'].items():
            assert sha(name) == expected, f'Source changed during EMA queue: {name}'
        assert sha(self.plan['reference_dataset_manifest']) == self.plan['reference_dataset_manifest_sha256']

    def analyze(self):
        import subprocess
        subprocess.run([MODEL_PYTHON, str(ROOT / 'robotwin_flowdagger/analyze_ema_sft.py'),
            '--output', str(self.out)], cwd=ROOT, env=self.env, check=True)

    def run(self):
        with (self.out / 'queue.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            atomic(self.out / 'queue_pid.json', dict(pid=os.getpid(), hostname=socket.gethostname(), started_beijing=now()))
            trainer = [MODEL_PYTHON, '-u', str(TRAINER)]
            data_args = ['--ema-decay', '0.99', '--reference-dataset-manifest', self.plan['reference_dataset_manifest']]
            train_out = self.out / 'training'
            self.run_command(trainer + ['--output', str(train_out), '--validate-only', *data_args],
                self.out / 'validation.log', 'validation')
            self.status('validated')
            self.analyze()
            if not (self.out / 'smoke_complete.json').exists():
                smoke = self.out / 'smoke'
                self.gpu_training(trainer + ['--output', str(smoke), '--steps', '2', '--batch-size', '64',
                    '--workers', '4', *data_args], self.out / 'smoke.log', 'smoke_training')
                assert (smoke / 'checkpoints/1/_CHECKPOINT_METADATA').is_file()
                assert read(smoke / 'config.json')['inference_parameters'] == 'ema_params'
                atomic(self.out / 'smoke_complete.json', dict(completed_beijing=now(),
                    ema_decay=0.99, fresh_training_restart=True))
            final = train_out / 'checkpoints/9999'
            marker = train_out / 'stage_complete.json'
            if not marker.exists():
                assert not (train_out / 'checkpoints').exists(), 'Partial run exists; refusing to overwrite'
                self.status('training')
                self.analyze()
                self.gpu_training(trainer + ['--output', str(train_out), '--steps', '10000', '--batch-size', '64',
                    '--workers', '4', '--seed', '42', *data_args], self.out / 'training.log', 'training')
                assert (final / 'params').is_dir() and (final / '_CHECKPOINT_METADATA').is_file()
                config = read(train_out / 'config.json')
                assert config['ema'] and config['ema_decay'] == 0.99 and config['inference_parameters'] == 'ema_params'
                atomic(marker, dict(completed_beijing=now(), checkpoint=str(final),
                    checkpoint_metadata_sha256=sha(final / '_CHECKPOINT_METADATA'), config_sha256=sha(train_out / 'config.json')))
            else:
                saved = read(marker)
                assert sha(final / '_CHECKPOINT_METADATA') == saved['checkpoint_metadata_sha256']
                assert sha(train_out / 'config.json') == saved['config_sha256']
            for cohort, script in [('old50', 'evaluate_sft_checkpoint.py'), ('new100', 'evaluate_mixed_new100.py')]:
                stage = f'eval_{cohort}'
                dest = self.out / stage
                if not (dest / 'stage_complete.json').exists():
                    command = [MODEL_PYTHON, '-u', str(ROOT / 'robotwin_flowdagger' / script),
                        '--checkpoint', str(final), '--output', str(dest)]
                    for attempt in range(2):
                        try:
                            self.run_command(command, self.out / f'evaluation_{cohort}.log', stage)
                            break
                        except RuntimeError:
                            if attempt:
                                raise
                    state = read(dest / 'status.json')
                    assert state['stage'] == 'complete' and state['completed'] == state['planned']
                    atomic(dest / 'stage_complete.json', dict(completed_beijing=now(), results_sha256=sha(dest / 'results.jsonl')))
                self.analyze()
            self.status('complete')
            self.analyze()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    prepare(out)
    if not args.prepare_only:
        queue = EMAQueue(out)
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
