"""Matched-update reset versus warm parameter/Adam-state training on fixed data."""
import argparse
import json
from pathlib import Path
import pickle
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import train_state
from latent_policy import LatentMLP


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',action='append',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--mode',choices=['reset','warm'],required=True);parser.add_argument('--steps',type=int,default=2000)
    args=parser.parse_args();path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    model=LatentMLP(1600);state=None;histories=[]
    @jax.jit
    def update(state,x,y):
        def loss(params):return jnp.mean((state.apply_fn({'params':params},x)-y)**2)
        value,grad=jax.value_and_grad(loss)(state.params)
        return state.apply_gradients(grads=grad),value
    for index,file in enumerate(args.dataset):
        with np.load(file) as data:
            features=np.asarray(data['features'],np.float32);targets=np.asarray(data['targets'],np.float32).reshape(-1,1600);types=data['buffers']
        groups=[np.flatnonzero(types=='intervention'),np.flatnonzero(types=='autonomous_success')]
        if any(not len(g) for g in groups):raise ValueError('Both buffers required')
        if state is None or args.mode=='reset':
            state=train_state.TrainState.create(apply_fn=model.apply,params=model.init(jax.random.key(args.seed),jnp.asarray(features[:1]))['params'],tx=optax.adam(1e-4))
        rng=np.random.default_rng(args.seed);history=[]
        for step in range(args.steps):
            batch=np.concatenate([rng.choice(g,32,replace=True) for g in groups]);rng.shuffle(batch)
            state,value=update(state,jnp.asarray(features[batch]),jnp.asarray(targets[batch]))
            if step%100==0 or step==args.steps-1:history.append(dict(step=step,loss=float(value)))
        histories.append(dict(dataset=str(Path(file).resolve()),round=index+1,history=history,
                              buffer_counts={str(k):int(np.sum(types==k)) for k in np.unique(types)},optimizer_step=int(state.step)))
        print('ROUND_TRAINED',index+1,history[-1],flush=True)
    payload=dict(params=jax.device_get(state.params),output_dim=1600,feature_dim=2080,seed=args.seed,
        steps=args.steps,mode=args.mode,rounds=len(histories),total_updates=len(histories)*args.steps,
        buffer_counts=histories[-1]['buffer_counts'],history=histories[-1]['history'],round_history=histories,
        experiment='fixed-data training control, not independent on-policy data collection')
    temp=path.with_suffix('.tmp.pkl')
    with temp.open('wb') as stream:pickle.dump(payload,stream)
    temp.replace(path)
    path.with_suffix('.json').write_text(json.dumps({k:v for k,v in payload.items() if k!='params'},indent=2)+'\n')


if __name__=='__main__':main()
