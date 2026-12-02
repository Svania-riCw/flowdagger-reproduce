"""Frozen OpenPI + official FlowDAgger inverter; local Unix socket RPC."""
import argparse,json,os,pickle,sys,traceback
from pathlib import Path
from multiprocessing.connection import Listener
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ROBO=ROOT.parent/'RoboTwin'
sys.path[:0]=[str(ROBO),str(ROOT/'official/flowdagger_pi05')]
import jax
import jax.numpy as jnp
from flax import nnx
from openpi.models import model as model_lib
from openpi.models.pi0 import make_attn_mask
from openpi.shared import nnx_utils
from XPolicyLab.policy.Pi_05.model import Model
from flow_matching_inverter import FlowMatchingInverter
from latent_policy import LatentMLP,ActionMLP,train as train_latent

class Backend:
    def __init__(self,out):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        cfg=dict(task_name='blocks_ranking_rgb',action_type='joint',env_cfg_type='aloha_agilex',train_config_name='pi05_base_aloha_full_sim_arx-x5_seed_0',repo_id='blocks_ranking_rgb-aloha-agilex_clean_50-50',model_path=os.environ.get('FLOWDAGGER_MODEL_PATH',str(ROBO/'policy/pi05/checkpoints/pi05_robotwin_8gpu_bs64_10k_blocks_ranking_rgb/blocks_ranking_rgb_8gpu/10000')))
        self.model_checkpoint=str(Path(cfg['model_path']).resolve())
        self.adapter=Model(cfg);self.policy=self.adapter.policy
        self.inverter=FlowMatchingInverter(self.policy._model,method='perstep_fp',num_denoise_steps=10,fp_per_step=5)
        self.shape=(self.policy._model.action_horizon,self.policy._model.action_dim)
        self.rng=jax.random.key(42)
        self.index=0
        self.latent=None
        self.sft=None
        graphdef,state=nnx.split(self.policy._model)
        def features(state,obs):
            model=nnx.merge(graphdef,state)
            obs=model_lib.preprocess_observation(None,obs,train=False)
            tokens,mask,ar=model.embed_prefix(obs)
            positions=jnp.cumsum(mask,axis=1)-1
            (encoded,_),_=model.PaliGemma.llm([tokens,None],mask=make_attn_mask(mask,ar),positions=positions)
            pooled=jnp.sum(encoded*mask[...,None],axis=1)/jnp.maximum(mask.sum(axis=1,keepdims=True),1)
            return jnp.concatenate([pooled,obs.state],axis=-1).astype(jnp.float32)
        self._features=jax.jit(features)
        self._base_state=state
    def processed(self,obs):
        data=self.policy._input_transform(jax.tree.map(lambda x:x,obs))
        return model_lib.Observation.from_dict(jax.tree.map(lambda x:jnp.asarray(x)[None],data))
    def handle(self,m):
        op=m['op']
        if op=='ping':return dict(shape=self.shape,xla_flags=os.environ.get('XLA_FLAGS',''),
                                 physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),jax_version=jax.__version__,model_checkpoint=self.model_checkpoint)
        if op=='probe':
            result=self.policy.infer(m['obs'],noise=np.asarray(m['noise']))
            return dict(actions=np.asarray(result['actions']))
        if op=='reset':
            self.rng=jax.random.key(int(m.get('seed',0)));return True
        if op=='infer':
            obs=m['obs'];self.rng,key=jax.random.split(self.rng)
            if m.get('sft'):
                if self.sft is None:raise ValueError('No SFT policy loaded')
                feature=self.feature(obs)
                actions=np.asarray(self.sft_model.apply({'params':self.sft['params']},jnp.asarray(feature)[None]))[0].reshape(self.shape)
                return dict(actions=actions,noise=np.zeros(self.shape,np.float32))
            if m.get('adapted'):
                if self.latent is None:raise ValueError('No latent policy loaded')
                feature=self.feature(obs)
                noise=np.asarray(self.latent_model.apply({'params':self.latent['params']},jnp.asarray(feature)[None]))[0].reshape(self.shape)
            else:noise=np.asarray(jax.random.normal(key,(1,*self.shape)))[0]
            result=self.policy.infer(obs,noise=noise)
            return dict(actions=np.asarray(result['actions']),noise=noise)
        if op=='features':return self.feature(m['obs'])
        if op=='load_latent':
            with open(m['path'],'rb') as f:self.latent=pickle.load(f)
            self.latent_model=LatentMLP(self.latent['output_dim'])
            return {k:v for k,v in self.latent.items() if k!='params'}
        if op=='load_sft':
            with open(m['path'],'rb') as f:self.sft=pickle.load(f)
            self.sft_model=ActionMLP(self.sft['output_dim'])
            return {k:v for k,v in self.sft.items() if k!='params'}
        if op=='train':
            d=np.load(m['dataset'])
            payload=train_latent(d['features'],d['targets'],d['buffers'],m['output'],seed=m.get('seed',42),steps=m.get('steps',2000))
            return {k:v for k,v in payload.items() if k!='params'}
        if op=='invert':
            obs=m['obs'];raw=np.array(m['actions'],np.float32,copy=True);absolute_raw=raw.copy()
            data=self.policy._input_transform({**jax.tree.map(lambda x:x,obs),'actions':raw})
            target=np.asarray(data.pop('actions'))
            observation=model_lib.Observation.from_dict(jax.tree.map(lambda x:jnp.asarray(x)[None],data))
            noise,error=self.inverter.invert(observation,target)
            noise=np.asarray(noise)[0];error=float(np.asarray(error).mean())
            recon=np.asarray(self.inverter._denoise(observation,noise[None]))[0]
            decoded=self.policy._output_transform(dict(state=np.asarray(observation.state)[0],actions=recon))['actions']
            raw_mse=float(np.mean((decoded[:len(absolute_raw),:absolute_raw.shape[-1]]-absolute_raw)**2))
            return dict(noise=noise,normalized_mse=error,raw_mse=raw_mse,noise_rms=float(np.sqrt(np.mean(noise**2))),finite=bool(np.isfinite(noise).all()))
        raise ValueError(op)
    def feature(self,obs):
        return np.asarray(self._features(self._base_state,self.processed(obs)))[0]

def main():
    p=argparse.ArgumentParser();p.add_argument('--socket',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    backend=Backend(a.output)
    path=Path(a.socket)
    if path.exists():path.unlink()
    with Listener(str(path),family='AF_UNIX',authkey=b'local-flowdagger') as listener:
        print('MODEL_READY',flush=True)
        while True:
            try:conn=listener.accept()
            except (EOFError,BrokenPipeError,ConnectionResetError,OSError):continue
            with conn:
                while True:
                    try:m=conn.recv()
                    except (EOFError,ConnectionResetError,OSError):break
                    try:
                        result=backend.handle(m)
                        conn.send(dict(ok=True,result=result))
                    except (BrokenPipeError,ConnectionResetError,OSError):break
                    except Exception:
                        try:conn.send(dict(ok=False,error=traceback.format_exc()))
                        except (BrokenPipeError,ConnectionResetError,OSError):break
if __name__=='__main__':main()
