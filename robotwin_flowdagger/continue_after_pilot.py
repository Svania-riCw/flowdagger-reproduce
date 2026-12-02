"""Continue the authorized method experiment after pilot evaluation passes."""
import json,subprocess,time,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
STATUS=ROOT/'experiment_status.json'
lock=(ROOT/'.continuation.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
pilot=ROOT/'artifacts/pilot_eval_aligned/summary.json'
start=time.monotonic()
while not pilot.exists() or not (ROOT/'artifacts/aligned_pilot_ready.json').exists() or not (ROOT/'artifacts/strict_training_ready.json').exists():
    if time.monotonic()-start>21600:raise RuntimeError('Pilot has not completed in 6h; refusing to start adaptation blindly')
    STATUS.write_text(json.dumps(dict(stage='waiting_for_expert_free_pilot',pilot=str(pilot),next='48 fresh adaptation rollouts + 25 paired heldout evaluation seeds',note='Single training seed 42; this is not the paper three-seed benchmark'),indent=2)+'\n')
    time.sleep(15)
summary=json.loads(pilot.read_text())
assert summary['protocol']['expert_free'] and summary['protocol']['paired_initial_seeds']
training=json.loads((ROOT/'artifacts/pilot_training_aligned.json').read_text())
assert training['frozen_decoder_max_abs_change']==0
# The pilot is an integration gate, not a promise of improved success on two episodes.
STATUS.write_text(json.dumps(dict(stage='adapting',pilot_results=summary,training_seed=42,adaptation_seeds=[100002,100049],heldout_seeds=[200025,200049],note='Shared pilot seed 100000 used suboptimal takeover; later automatic takeovers require fresh score-1 failures'),indent=2)+'\n')
python=str(ROOT.parent/'Flora-source/.venv-annotation/bin/python')
cmd=[python,str(ROOT/'robotwin_flowdagger/adapt_rounds.py'),'--output',str(ROOT/'artifacts/adaptation_seed42'),'--episodes','48','--round-size','5','--evaluation-episodes','25']
with (ROOT/'adaptation_seed42.log').open('w') as f:
    result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
if result.returncode:
    STATUS.write_text(json.dumps(dict(stage='failed',exit_code=result.returncode,log=str(ROOT/'adaptation_seed42.log')),indent=2)+'\n')
    raise SystemExit(result.returncode)
STATUS.write_text(json.dumps(dict(stage='complete',summary=str(ROOT/'artifacts/adaptation_seed42/heldout_evaluation/summary.json'),note='Single-seed RoboTwin/FLORA adaptation variant; additional training seeds and paper baseline methods not run'),indent=2)+'\n')
