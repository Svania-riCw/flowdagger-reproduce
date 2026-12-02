"""Train noise MLP and verify frozen decoder behavior is unchanged."""
import argparse,json,pickle,os
from pathlib import Path
from multiprocessing.connection import Client
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def rpc(c,**data):
    c.send(data);result=c.recv()
    if not result['ok']:raise RuntimeError(result['error'])
    return result['result']
def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=2000);p.add_argument('--dataset',default=str(ROOT/'artifacts/pilot_dual_buffer.npz'));p.add_argument('--checkpoint',default=str(ROOT/'artifacts/latent_policy_seed42.pkl'));p.add_argument('--report',default=str(ROOT/'artifacts/pilot_training.json'));a=p.parse_args()
    with (ROOT/'artifacts/pilot_fresh/chunks/000000.pkl').open('rb') as f:chunk=pickle.load(f)
    with Client(os.environ.get('FLOWDAGGER_SOCKET',str(ROOT/'model.sock')),family='AF_UNIX',authkey=b'local-flowdagger') as c:
        rpc(c,op='reset',seed=12345);before=rpc(c,op='infer',obs=chunk['obs'])
        info=rpc(c,op='train',dataset=a.dataset,output=a.checkpoint,seed=42,steps=a.steps)
        rpc(c,op='reset',seed=12345);after=rpc(c,op='infer',obs=chunk['obs'])
        error=float(np.max(np.abs(before['actions']-after['actions'])))
        assert np.array_equal(before['noise'],after['noise'])
        assert error==0,'Frozen base output changed during latent training'
        rpc(c,op='load_latent',path=a.checkpoint)
        adapted=rpc(c,op='infer',obs=chunk['obs'],adapted=True)
        assert np.isfinite(adapted['actions']).all() and adapted['actions'].shape==(50,14)
        info.update(frozen_decoder_max_abs_change=error,adapted_action_shape=list(adapted['actions'].shape),adapted_noise_rms=float(np.sqrt(np.mean(adapted['noise']**2))),pilot_only=True)
    Path(a.report).write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2),flush=True)
if __name__=='__main__':main()
