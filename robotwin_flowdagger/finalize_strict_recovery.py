import json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
recovery=ROOT/'artifacts/adaptation_seed42/recovery_100003'
for _ in range(480):
    if (recovery/'metadata.json').exists():break
    time.sleep(10)
else:raise RuntimeError('Strict recovery did not finish')
metadata=json.loads((recovery/'metadata.json').read_text())
if not metadata['success']:raise RuntimeError('Strict expert recovery failed; retain log and exclude from successful buffers')
python=str(ROOT.parent/'RoboTwin/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python')
subprocess.run([python,str(ROOT/'robotwin_flowdagger/export_recovery.py'),str(recovery)],check=True)
# Check the physically replayed correction actually corresponds to the fresh label.
selection=json.loads((ROOT/'artifacts/adaptation_seed42/rollout_100003/intervention_selection.json').read_text())
assert selection['trigger']['score']==1
assert abs(metadata['selected']['time_s']-selection['trigger']['start_s'])<5
assert metadata['state_restore_error']<1e-5
(ROOT/'artifacts/strict_failure_recovery_verified.json').write_text(json.dumps(dict(source=str(recovery),trigger=selection['trigger'],source_state_time_s=metadata['selected']['time_s'],restoration_error=metadata['state_restore_error'],samples=metadata['samples'],expert_success=True,state_timing=metadata.get('state_timing')),indent=2)+'\n')
print('STRICT_FAILURE_RECOVERY_VERIFIED',flush=True)
