import json,pickle
from pathlib import Path
from multiprocessing.connection import Client
ROOT=Path(__file__).resolve().parents[1]
with (ROOT/'artifacts/pilot_fresh/chunks/000000.pkl').open('rb') as f:r=pickle.load(f)
with Client(str(ROOT/'model.sock'),family='AF_UNIX',authkey=b'local-flowdagger') as c:
    c.send(dict(op='invert',obs=r['obs'],actions=r['actions']));answer=c.recv()
    if not answer['ok']:raise RuntimeError(answer['error'])
    result={k:v for k,v in answer['result'].items() if k!='noise'}
    c.send(dict(op='features',obs=r['obs']));features=c.recv()
    if not features['ok']:raise RuntimeError(features['error'])
    result['feature_shape']=list(features['result'].shape)
(ROOT/'artifacts/inversion_roundtrip.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
assert result['finite'] and result['normalized_mse']<.001,'Official inversion quality gate failed'
