"""Pair strict FlowDAgger features with the corresponding expert action chunks."""
import argparse,json,pickle
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--features',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    records=[r for r in json.loads(Path(a.manifest).read_text()) if r.get('accepted',True)]
    with np.load(a.features) as d:
        features=np.asarray(d['features'],np.float32);buffers=np.asarray(d['buffers'])
    if len(records)!=len(features):raise ValueError(f'manifest/features mismatch {len(records)} != {len(features)}')
    actions=[]
    for r in records:
        source=Path(r['source'])
        if r['buffer']=='intervention':
            with (source/'trajectory.pkl').open('rb') as f:t=pickle.load(f)
            action=np.asarray(t['actions'][int(r['index']):int(r['index'])+50],np.float32)
        else:
            with source.open('rb') as f:t=pickle.load(f)
            action=np.asarray(t['actions'],np.float32)
        if action.shape!=(50,14):raise ValueError(f'{source}: action shape {action.shape}')
        actions.append(action)
    actions=np.stack(actions)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(out,features=features,targets=actions,buffers=buffers)
    (out.with_suffix('.json')).write_text(json.dumps(dict(samples=len(actions),shape=list(actions.shape),source_manifest=str(Path(a.manifest).resolve()),target='raw action chunks',buffer_counts={str(k):int(np.sum(buffers==k)) for k in np.unique(buffers)}),indent=2)+'\n')
    print('SFT_DATASET',out,actions.shape,flush=True)
if __name__=='__main__':main()
