"""Full pi05_base SFT with explicit, auditable original/recovery data selection."""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

from openpi.training import config as cfg, data_loader as dl, weight_loaders, optimizer
from openpi.shared import normalize
import openpi.transforms as transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'RoboTwin'))
from XPolicyLab.utils.process_data import decode_image_bit

PRETRAINED = ROOT / 'pretrained/pi05_base'
ORIGINAL = ROOT.parent / 'RoboTwin/policy/pi05/processed_data/blocks_ranking_rgb-aloha-agilex_clean_50-50'
TASK_CKPT = ROOT.parent / 'RoboTwin/policy/pi05/checkpoints/pi05_robotwin_8gpu_bs64_10k_blocks_ranking_rgb/blocks_ranking_rgb_8gpu/10000'
ASSET = 'blocks_ranking_rgb-aloha-agilex_clean_50-50'
PROMPT = 'Place the red, green, and blue blocks in a row from left to right.'
CAMS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class MixedDataset:
    def __init__(self, data_config, output, recovery_manifest=None, original_only=False):
        self.records, self.index = [], []
        originals = sorted(ORIGINAL.glob('episode_*/episode_*.hdf5'))
        assert len(originals) == 50, len(originals)
        recovery, selection = [], {}
        if recovery_manifest is not None:
            selection = read_json(recovery_manifest)
            for record in selection['trajectories']:
                path = Path(record['path'])
                assert file_sha(path) == record['sha256'], f'Trajectory changed: {path}'
                assert file_sha(path.parent / 'metadata.json') == record['metadata_sha256']
                metadata = read_json(path.parent / 'metadata.json')
                assert metadata['success'] and metadata['expert_variant'] == selection['expert_variant']
                assert metadata['source'] == record['source']
                assert metadata['selected']['time_s'] == record['actual_takeover_s']
                recovery.append(path)
            assert len(recovery) == len(set(recovery)) == selection['intervention_episodes']
            assert recovery, 'Empty expert selection'
        elif not original_only:
            for p in sorted((ROOT / 'artifacts/adaptation_seed42').glob('recovery_*/trajectory.hdf5')):
                if json.loads((p.parent / 'metadata.json').read_text()).get('success'):
                    recovery.append(p)
            assert len(recovery) == 29, len(recovery)
        for buffer, paths in [('original', originals), ('intervention', recovery)]:
            for p in paths:
                with h5py.File(p, 'r') as f:
                    n = len(f['action'])
                    state_key = 'observations/qpos' if buffer == 'original' else 'observation/state'
                    image_root = 'observations/images' if buffer == 'original' else 'observation/images'
                    assert f['action'].shape == f[state_key].shape == (n, 14), str(p)
                    assert n >= 50 and all(len(f[f'{image_root}/{c}']) == n for c in CAMS), str(p)
                    assert np.isfinite(f['action'][:]).all() and np.isfinite(f[state_key][:]).all(), str(p)
                    if buffer == 'intervention':
                        assert bool(f.attrs['success']) and str(f.attrs['task']) == PROMPT
                record = dict(path=str(p), sha256=file_sha(p), buffer=buffer, frames=n,
                              chunks=n - 49, state_key=state_key, image_root=image_root)
                self.records.append(record)
                self.index.extend((len(self.records) - 1, t) for t in range(n - 49))
            if buffer == 'original':
                self.original_count = len(self.index)
        self.transform = transforms.compose([
            *data_config.data_transforms.inputs,
            transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ])
        manifest = dict(trajectories=self.records, prompt=PROMPT, stride=1, horizon=50,
                        original_episodes=50, intervention_episodes=len(recovery),
                        original_chunks=self.original_count, intervention_chunks=len(self.index) - self.original_count,
                        normalization='reuse task checkpoint training statistics; no test data',
                        image_decode='shared XPolicyLab decode_image_bit; no additional channel swap',
                        action_semantics='absolute joint position and gripper targets, transformed with Aloha delta-joint preprocessing',
                        data_mode='original_only' if original_only else 'original_plus_intervention',
                        expert_variant=selection.get('expert_variant', None if original_only else 'legacy_all'),
                        matched_episode_ids=selection.get('matched_episode_ids'),
                        recovery_selection_sha256=file_sha(recovery_manifest) if recovery_manifest else None)
        (output / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        print('DATASET', manifest['original_chunks'], 'original chunks', manifest['intervention_chunks'], 'intervention chunks', flush=True)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        r, t = self.index[index]
        record = self.records[r]
        with h5py.File(record['path'], 'r') as f:
            images = {}
            for c in CAMS:
                raw = f[record['image_root'] + '/' + c][t]
                image = decode_image_bit(raw) if record['buffer'] == 'original' else np.asarray(raw)
                assert image.ndim == 3 and image.shape[-1] == 3, (record['path'], image.shape)
                images[c] = np.array(image.transpose(2, 0, 1), copy=True)
            data = dict(images=images, state=np.array(f[record['state_key']][t], dtype=np.float32),
                        actions=np.array(f['action'][t:t + 50], dtype=np.float32), prompt=PROMPT)
        return self.transform(data)


class BalancedSampler(torch.utils.data.Sampler):
    """Every global batch contains exactly half original and half recovery samples."""
    def __init__(self, original_count, total_count, batch_size, batches, seed):
        assert batch_size % 2 == 0
        self.original_count, self.total_count = original_count, total_count
        self.batch_size, self.batches, self.seed = batch_size, batches, seed

    def __len__(self):
        return self.batch_size * self.batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for _ in range(self.batches):
            batch = np.concatenate([
                rng.integers(0, self.original_count, self.batch_size // 2),
                rng.integers(self.original_count, self.total_count, self.batch_size // 2),
            ])
            rng.shuffle(batch)
            yield from batch.tolist()


class OriginalSampler(torch.utils.data.Sampler):
    """Same replacement sampling and global batch size, using original data only."""
    def __init__(self, count, batch_size, batches, seed):
        self.count, self.batch_size, self.batches, self.seed = count, batch_size, batches, seed

    def __len__(self):
        return self.batch_size * self.batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for _ in range(self.batches):
            batch = rng.integers(0, self.count, self.batch_size)
            rng.shuffle(batch)
            yield from batch.tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--ema-decay', type=float, default=None)
    p.add_argument('--reference-dataset-manifest', type=Path,
                   help='Require identical trajectory files, contents, ordering, and chunk counts to an earlier run')
    p.add_argument('--validate-only', action='store_true')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--recovery-manifest', type=Path)
    source.add_argument('--original-only', action='store_true')
    args = p.parse_args()
    if args.ema_decay is not None:
        assert 0 < args.ema_decay < 1, 'EMA decay must be between zero and one'
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert (PRETRAINED / 'verification.json').is_file(), 'Verify official pretrained weights first'
    base = cfg.get_config('pi05_base_aloha_full_sim_arx-x5_seed_0')
    data_config = dataclasses.replace(base.data.create(base.assets_dirs, base.model),
                                     norm_stats=normalize.load(TASK_CKPT / 'assets' / ASSET), asset_id=ASSET)
    dataset = MixedDataset(data_config, out, args.recovery_manifest, args.original_only)
    if args.reference_dataset_manifest:
        reference = read_json(args.reference_dataset_manifest)
        current = read_json(out / 'dataset_manifest.json')
        for key in ('trajectories', 'prompt', 'stride', 'horizon', 'original_episodes',
                    'intervention_episodes', 'original_chunks', 'intervention_chunks',
                    'normalization', 'image_decode', 'action_semantics'):
            assert current[key] == reference[key], f'Reference dataset mismatch: {key}'
        print('REFERENCE_DATASET_EXACT_MATCH', flush=True)
    sampler = (OriginalSampler(dataset.original_count, args.batch_size, args.steps + 2, args.seed)
               if args.original_only else
               BalancedSampler(dataset.original_count, len(dataset), args.batch_size, args.steps + 2, args.seed))
    # Verify both source formats and the first batch's composition before allocating GPUs.
    batch_indices = list(__import__('itertools').islice(iter(sampler), args.batch_size))
    assert sum(i < dataset.original_count for i in batch_indices) == (args.batch_size if args.original_only else args.batch_size // 2)
    examples = [dataset[0]] if args.original_only else [dataset[0], dataset[dataset.original_count]]
    for example in examples:
        assert example['actions'].shape == (50, 32)
        assert np.isfinite(example['actions']).all() and np.isfinite(example['state']).all()
        assert all(v.shape == (224, 224, 3) for v in example['image'].values())
    print('VALIDATED_SOURCE_FORMATS_AND_BALANCED_BATCH', flush=True)
    if args.validate_only:
        return
    config = dataclasses.replace(base, exp_name='pretrained_original50_sft' if args.original_only else 'pretrained_original50_expert_sft',
        checkpoint_dir_override=str(out / 'checkpoints'),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(PRETRAINED / 'params')),
        seed=args.seed, batch_size=args.batch_size, num_workers=args.workers, fsdp_devices=8,
        num_train_steps=args.steps, save_interval=1000, keep_period=5000, log_interval=10,
        wandb_enabled=False, ema_decay=args.ema_decay, overwrite=False,
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=min(1000, args.steps - 1),
            peak_lr=2.5e-5, decay_steps=args.steps, decay_lr=2.5e-6))
    config_record = dict(base_checkpoint=str(PRETRAINED), pretrained_source='gs://openpi-assets/checkpoints/pi05_base/params',
        pretrained_verification=read_json(PRETRAINED / 'verification.json'),
        training_script_sha256=file_sha(__file__), steps=args.steps, batch_size=args.batch_size,
        source_samples_per_batch={'original':args.batch_size if args.original_only else args.batch_size//2,
                                  'intervention':0 if args.original_only else args.batch_size//2},
        seed=args.seed, workers=args.workers, fsdp_devices=8, trainable='all model parameters',
        optimizer='fresh AdamW', ema=args.ema_decay is not None, ema_decay=args.ema_decay,
        inference_parameters='ema_params' if args.ema_decay is not None else 'params',
        warmup_steps=min(1000,args.steps-1), peak_lr=2.5e-5,
        normalization_path=str(TASK_CKPT / 'assets' / ASSET), save_interval=1000,
        data_mode='original_only' if args.original_only else 'original_plus_intervention',
        dataset_manifest_sha256=file_sha(out / 'dataset_manifest.json'),
        recovery_selection_sha256=file_sha(args.recovery_manifest) if args.recovery_manifest else None,
        reference_dataset_manifest_sha256=file_sha(args.reference_dataset_manifest) if args.reference_dataset_manifest else None,
        decay_steps=args.steps, decay_lr=2.5e-6,
        interpretation='Explicit data selection; compare only runs with matched initialization, optimizer, schedule, preprocessing, and evaluation')
    (out / 'config.json').write_text(json.dumps(config_record, indent=2) + '\n')
    def create_loader(config, *, sharding=None, **kwargs):
        loader = dl.TorchDataLoader(dataset, local_batch_size=config.batch_size, sharding=sharding,
            sampler=sampler, shuffle=False, num_workers=config.num_workers, seed=config.seed, framework='jax')
        return dl.DataLoaderImpl(data_config, loader)
    dl.create_data_loader = create_loader
    # Both RoboTwin and OpenPI have a package named scripts. Load the trainer
    # explicitly so spawned data-loader workers cannot select RoboTwin's package.
    import importlib.util
    training_path = ROOT.parent / 'RoboTwin/XPolicyLab/policy/Pi_05/openpi/scripts/train.py'
    spec = importlib.util.spec_from_file_location('mixed_openpi_trainer', training_path)
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    train.main(config)


def read_json(path):
    return json.loads(Path(path).read_text())

if __name__ == '__main__':
    main()
