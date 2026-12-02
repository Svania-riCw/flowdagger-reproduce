"""Paper-style deterministic observation->full-chunk-noise regression.
Frozen base features; only this MLP is optimized. No environment rewards.
"""
import json,pickle
from pathlib import Path
import flax.linen as nn
from flax.training import train_state
import jax,jax.numpy as jnp
import numpy as np
import optax

class LatentMLP(nn.Module):
    output_dim:int
    @nn.compact
    def __call__(self,features):
        x=nn.LayerNorm()(features)
        for _ in range(3):x=nn.relu(nn.Dense(256)(x))
        return nn.Dense(self.output_dim,kernel_init=nn.initializers.orthogonal(.01))(x)

# SFT control uses the identical frozen observation features and MLP capacity,
# but regresses the 50x14 action chunk directly instead of predicting noise.
ActionMLP = LatentMLP

def train(features,targets,buffers,output,seed=42,steps=2000,batch_size=64):
    features=np.asarray(features,np.float32);targets=np.asarray(targets,np.float32).reshape(len(targets),-1)
    types=np.asarray(buffers)
    groups=[np.flatnonzero(types=='intervention'),np.flatnonzero(types=='autonomous_success')]
    if any(len(g)==0 for g in groups):raise ValueError('Both intervention and successful-autonomous buffers must be nonempty')
    model=LatentMLP(targets.shape[-1])
    state=train_state.TrainState.create(apply_fn=model.apply,params=model.init(jax.random.key(seed),jnp.asarray(features[:1]))['params'],tx=optax.adam(1e-4))
    @jax.jit
    def update(state,x,y):
        def loss(params):return jnp.mean((state.apply_fn({'params':params},x)-y)**2)
        loss_value,grad=jax.value_and_grad(loss)(state.params)
        return state.apply_gradients(grads=grad),loss_value
    rng=np.random.default_rng(seed);history=[]
    for step in range(steps):
        idx=np.concatenate([rng.choice(g,batch_size//2,replace=True) for g in groups]);rng.shuffle(idx)
        state,loss=update(state,jnp.asarray(features[idx]),jnp.asarray(targets[idx]))
        if step%100==0 or step==steps-1:history.append(dict(step=step,loss=float(loss)))
    payload=dict(params=jax.device_get(state.params),output_dim=targets.shape[-1],feature_dim=features.shape[-1],seed=seed,steps=steps,buffer_counts={str(k):int((types==k).sum()) for k in np.unique(types)},history=history)
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as f:pickle.dump(payload,f)
    path.with_suffix('.json').write_text(json.dumps({k:v for k,v in payload.items() if k!='params'},indent=2)+'\n')
    return payload
