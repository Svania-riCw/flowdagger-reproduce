"""Standalone numerical probe: preserve full input/parameter/compiler provenance."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import time

from model_server import Backend
import jax
import jax.numpy as jnp
import jaxlib
from flax import nnx
import numpy as np
from openpi.shared import array_typing as at
from jax.experimental import serialize_executable


def array_record(value):
    value=np.asarray(value)
    return dict(shape=list(value.shape),dtype=str(value.dtype),
                sha256=hashlib.sha256(value.tobytes()).hexdigest())


def tree_records(tree):
    return {jax.tree_util.keystr(path):array_record(value) for path,value in jax.tree_util.tree_flatten_with_path(tree)[0]}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--trace',action='store_true');parser.add_argument('--load-executable');args=parser.parse_args()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    with Path(args.input).open('rb') as stream:chunk=pickle.load(stream)
    backend=Backend(output)
    policy=backend.policy
    obs=backend.processed(chunk['obs'])
    noise=jnp.asarray(chunk['noise'])[None]
    closure=inspect.getclosurevars(policy._sample_actions).nonlocals
    jitted=closure['jitted_fn'];state=closure['state'];key=jax.random.key(0)
    report=dict(jax=jax.__version__,jaxlib=jaxlib.__version__,devices=[str(d) for d in jax.devices()],
        environment={k:v for k,v in os.environ.items() if any(s in k for s in ['XLA','JAX','CUDA_VISIBLE','CUBLAS'])},
        parameters=tree_records(state),processed_observation=tree_records(obs),noise=array_record(noise),
        jax_default_matmul_precision=str(jax.config.jax_default_matmul_precision),
        sample_kwargs=policy._sample_kwargs)
    (output/'provenance.json').write_text(json.dumps(report,indent=2)+'\n')
    with at.disable_typechecking():
        if args.load_executable:
            with Path(args.load_executable).open('rb') as stream:serialized,in_tree,out_tree=pickle.load(stream)
            compiled=serialize_executable.deserialize_and_load(serialized,in_tree,out_tree)
        else:
            lower=jitted.lower(state,key,obs,noise=noise,**policy._sample_kwargs)
            (output/'unoptimized_hlo.txt').write_text(lower.compiler_ir('hlo').as_hlo_text())
            compiled=lower.compile()
            with (output/'executable.pkl').open('wb') as stream:pickle.dump(serialize_executable.serialize(compiled),stream)
        (output/'optimized_hlo.txt').write_text(compiled.as_text())
        raw=np.asarray(compiled(state,key,obs,noise=noise,**policy._sample_kwargs))
    result=policy._output_transform(dict(state=np.asarray(obs.state)[0],actions=raw[0]))
    with (output/'outputs.pkl').open('wb') as stream:pickle.dump(dict(raw=raw,actions=result['actions']),stream)
    summary=dict(raw=array_record(raw),actions=array_record(result['actions']),elapsed_timestamp=time.time())
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('DIAGNOSIS_COMPLETE',output,json.dumps(summary),flush=True)


if __name__=='__main__':main()
