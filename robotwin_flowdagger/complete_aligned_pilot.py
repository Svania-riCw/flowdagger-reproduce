import json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON=str(ROOT.parent/'RoboTwin/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python')
recovery=ROOT/'artifacts/pilot_recovery_v3_aligned'
while not (recovery/'metadata.json').exists():time.sleep(10)
meta=json.loads((recovery/'metadata.json').read_text())
assert meta['success'] and meta['state_timing'].startswith('pre-command')
def run(command,filename):
    with (ROOT/filename).open('w') as f:subprocess.run(command,check=True,stdout=f,stderr=subprocess.STDOUT)
if not (recovery/'trajectory.hdf5').exists():
    run([PYTHON,str(ROOT/'robotwin_flowdagger/export_recovery.py'),str(recovery)],'aligned_export.log')
if not (ROOT/'artifacts/aligned_dual_buffer.npz').exists():run([PYTHON,str(ROOT/'robotwin_flowdagger/prepare_targets.py'),'--recovery',str(recovery),'--autonomous',str(ROOT/'artifacts/autonomous_100001'),'--output',str(ROOT/'artifacts/aligned_dual_buffer.npz')],'aligned_targets.log')
if not (ROOT/'artifacts/pilot_training_aligned.json').exists():run([PYTHON,str(ROOT/'robotwin_flowdagger/train_pilot.py'),'--dataset',str(ROOT/'artifacts/aligned_dual_buffer.npz'),'--checkpoint',str(ROOT/'artifacts/latent_policy_aligned_seed42.pkl'),'--report',str(ROOT/'artifacts/pilot_training_aligned.json')],'aligned_training.log')
# Use a separate output tree; old pilot results remain explicitly labeled as debug.
run([PYTHON,str(ROOT/'robotwin_flowdagger/evaluate.py'),'--latent',str(ROOT/'artifacts/latent_policy_aligned_seed42.pkl'),'--output',str(ROOT/'artifacts/pilot_eval_aligned'),'--episodes','2','--seed-start','200002'],'aligned_pilot_eval.log')
(ROOT/'artifacts/aligned_pilot_ready.json').write_text(json.dumps(dict(ready=True,recovery=str(recovery),training=str(ROOT/'artifacts/pilot_training_aligned.json'),evaluation=str(ROOT/'artifacts/pilot_eval_aligned/summary.json')),indent=2)+'\n')
print('ALIGNED_PILOT_READY',flush=True)
