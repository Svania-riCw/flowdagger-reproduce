"""Export local raw-array correction traces as portable HDF5."""
import argparse,json,pickle
from pathlib import Path
import h5py,numpy as np
p=argparse.ArgumentParser();p.add_argument('directory');a=p.parse_args()
d=Path(a.directory)
with (d/'trajectory.pkl').open('rb') as f:r=pickle.load(f)
meta=json.loads((d/'metadata.json').read_text())
assert len(r['observations'])==len(r['actions'])
with h5py.File(d/'trajectory.hdf5','w') as h:
    h.attrs['task']=r['instruction'];h.attrs['expert']=meta['expert'];h.attrs['success']=meta['success']
    h.attrs['takeover_source_time_s']=meta['selected']['time_s']
    h.attrs['sample_period_s']=r['control_sample_period_s']
    h.attrs['action_semantics']='absolute joint drive position targets: left 6 + gripper 1 + right 6 + gripper 1; pre-transition observation'
    h.create_dataset('action',data=r['actions'],compression='gzip',compression_opts=1)
    h.create_dataset('timestamp',data=np.arange(len(r['actions']))*r['control_sample_period_s'])
    h.create_dataset('observation/state',data=np.stack([o['state'] for o in r['observations']]))
    for cam in r['observations'][0]['images']:
        ds=h.create_dataset(f'observation/images/{cam}',shape=(len(r['actions']),240,320,3),dtype='uint8',chunks=(1,240,320,3),compression='gzip',compression_opts=1)
        for i,o in enumerate(r['observations']):ds[i]=o['images'][cam].transpose(1,2,0)
print('EXPORTED',d/'trajectory.hdf5',len(r['actions']),'samples')
