"""Full pi0.5 fine-tuning on successful expert recovery trajectories."""
import argparse, dataclasses, glob, hashlib, json, os
from pathlib import Path
import h5py
import numpy as np
from openpi.training import config as cfg, data_loader as dl, weight_loaders, optimizer
from openpi.shared import normalize
import openpi.transforms as transforms
from scripts import train

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'RoboTwin/policy/pi05/checkpoints/pi05_robotwin_8gpu_bs64_10k_blocks_ranking_rgb/blocks_ranking_rgb_8gpu/10000'
ASSET='blocks_ranking_rgb-aloha-agilex_clean_50-50'

class RecoveryDataset:
    def __init__(self, data_config, manifest_path, stride=10):
        self.records=[]; self.index=[]
        for name in sorted(glob.glob(str(ROOT/'artifacts/adaptation_seed42/recovery_*/trajectory.hdf5'))):
            p=Path(name); meta=json.loads((p.parent/'metadata.json').read_text())
            if not meta.get('success'): continue
            with h5py.File(p,'r') as f:
                n=len(f['action'])
                if not bool(f.attrs['success']) or f['action'].shape != (n,14) or f['observation/state'].shape != (n,14): raise ValueError(name)
                if any(len(f['observation/images/'+k]) != n for k in ('cam_high','cam_left_wrist','cam_right_wrist')): raise ValueError(name)
                if n<50: continue
                prompt=str(f.attrs['task'])
            h=hashlib.sha256()
            with open(p,'rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''): h.update(block)
            self.records.append(dict(path=name,sha256=h.hexdigest(),length=n,prompt=prompt,metadata=meta))
            self.index.extend((name,i,prompt) for i in range(0,n-49,stride))
        if not self.index: raise RuntimeError('no valid expert examples')
        Path(manifest_path).write_text(json.dumps({'stride':stride,'horizon':50,'trajectories':self.records,'samples':len(self.index)},indent=2,ensure_ascii=False)+'\n')
        self.transform=transforms.compose([*data_config.data_transforms.inputs, transforms.Normalize(data_config.norm_stats,use_quantiles=data_config.use_quantile_norm), *data_config.model_transforms.inputs])
        print('DATASET',len(self.records),'trajectories',len(self.index),'chunks',flush=True)
    def __len__(self): return len(self.index)
    def __getitem__(self,i):
        name,t,prompt=self.index[i]
        with h5py.File(name,'r') as f:
            data={'state':np.array(f['observation/state'][t],dtype=np.float32), 'images':{k:np.array(f['observation/images/'+k][t]).transpose(2,0,1) for k in ('cam_high','cam_left_wrist','cam_right_wrist')}, 'prompt':prompt, 'actions':np.array(f['action'][t:t+50],dtype=np.float32)}
        return self.transform(data)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=1000);p.add_argument('--seed',type=int,default=42);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--workers',type=int,default=4);p.add_argument('--resume',action='store_true');a=p.parse_args()
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    base=cfg.get_config('pi05_base_aloha_full_sim_arx-x5_seed_0')
    config=dataclasses.replace(base,exp_name='expert_recovery_full_sft',checkpoint_dir_override=str(out/'checkpoints'),weight_loader=weight_loaders.CheckpointWeightLoader(str(BASE/'params')),seed=a.seed,batch_size=a.batch_size,num_workers=a.workers,fsdp_devices=8,num_train_steps=a.steps,save_interval=250,keep_period=250,log_interval=10,wandb_enabled=False,ema_decay=None,resume=a.resume,lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=50,peak_lr=1e-5,decay_steps=max(a.steps,51),decay_lr=1e-6))
    data_config=base.data.create(base.assets_dirs,base.model)
    data_config=dataclasses.replace(data_config,norm_stats=normalize.load(BASE/'assets'/ASSET),asset_id=ASSET)
    dataset=RecoveryDataset(data_config,out/'dataset_manifest.json')
    (out/'config.json').write_text(json.dumps(dict(base_checkpoint=str(BASE),seed=a.seed,batch_size=a.batch_size,steps=a.steps,fsdp_devices=8,trainable='all model parameters',optimizer='AdamW reset',ema=False,peak_lr=1e-5,save_interval=250,normalization_asset=ASSET),indent=2)+'\n')
    def create_loader(config,*,sharding=None,shuffle=False,**kwargs):
        loader=dl.TorchDataLoader(dataset,local_batch_size=config.batch_size,sharding=sharding,shuffle=shuffle,num_workers=config.num_workers,seed=config.seed,framework='jax')
        return dl.DataLoaderImpl(data_config,loader)
    dl.create_data_loader=create_loader
    train.main(config)
if __name__=='__main__': main()
