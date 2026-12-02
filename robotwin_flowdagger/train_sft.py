"""Train the matched direct-action supervised fine-tuning head."""
import argparse,json,pickle
from pathlib import Path
import jax,jax.numpy as jnp
import numpy as np,optax
from flax.training import train_state
from latent_policy import ActionMLP

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=2000);a=p.parse_args()
 with np.load(a.dataset) as d: x=np.asarray(d['features'],np.float32);y=np.asarray(d['targets'],np.float32).reshape(len(d['targets']),-1);b=np.asarray(d['buffers'])
 groups=[np.flatnonzero(b=='intervention'),np.flatnonzero(b=='autonomous_success')]
 if any(len(g)==0 for g in groups):raise ValueError('both buffers required')
 model=ActionMLP(y.shape[-1]);state=train_state.TrainState.create(apply_fn=model.apply,params=model.init(jax.random.key(a.seed),jnp.asarray(x[:1]))['params'],tx=optax.adam(1e-4))
 @jax.jit
 def step(st,xx,yy):
  def loss(params):return jnp.mean((st.apply_fn({'params':params},xx)-yy)**2)
  value,grad=jax.value_and_grad(loss)(st.params);return st.apply_gradients(grads=grad),value
 rng=np.random.default_rng(a.seed);hist=[]
 for i in range(a.steps):
  idx=np.concatenate([rng.choice(g,32,replace=True) for g in groups]);rng.shuffle(idx);state,v=step(state,jnp.asarray(x[idx]),jnp.asarray(y[idx]))
  if i%100==0 or i==a.steps-1:hist.append(dict(step=i,loss=float(v)))
 payload=dict(params=jax.device_get(state.params),output_dim=y.shape[-1],feature_dim=x.shape[-1],seed=a.seed,steps=a.steps,head_type='direct_action_sft',buffer_counts={str(k):int(np.sum(b==k)) for k in np.unique(b)},history=hist)
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('wb') as f:pickle.dump(payload,f)
 out.with_suffix('.json').write_text(json.dumps({k:v for k,v in payload.items() if k!='params'},indent=2)+'\n')
 print('SFT_TRAINED',json.dumps({k:v for k,v in payload.items() if k!='params'}),flush=True)
if __name__=='__main__':main()
