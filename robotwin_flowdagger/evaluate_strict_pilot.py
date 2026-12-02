import json,os,signal,subprocess,time
from pathlib import Path
from multiprocessing.connection import Client
ROOT=Path(__file__).resolve().parents[1]
socket=ROOT/'strict_eval.sock'
for _ in range(120):
    try:
        with Client(str(socket),family='AF_UNIX',authkey=b'local-flowdagger') as c:c.send(dict(op='ping'));assert c.recv()['ok'];break
    except (FileNotFoundError,ConnectionRefusedError):time.sleep(2)
else:raise RuntimeError('Strict evaluation server not ready')
out=ROOT/'artifacts/strict_pilot_eval';out.mkdir(exist_ok=True)
base=out/'frozen_200002'
if not base.exists():base.symlink_to(ROOT/'artifacts/pilot_eval_aligned/frozen_200002',target_is_directory=True)
command=[str(ROOT.parent/'Flora-source/.venv-annotation/bin/python'),str(ROOT/'robotwin_flowdagger/evaluate.py'),'--latent',str(ROOT/'artifacts/latent_policy_strict_seed42.pkl'),'--output',str(out),'--episodes','1','--seed-start','200002','--socket',str(socket)]
with (ROOT/'strict_pilot_eval.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,FLOWDAGGER_ENV_GPU='4'))
print('STRICT_EXPERT_FREE_PILOT_COMPLETE',flush=True)
for e in Path('/proc').iterdir():
    if not e.name.isdigit():continue
    try:argv=(e/'cmdline').read_bytes().split(b'\0')
    except OSError:continue
    if str(ROOT/'robotwin_flowdagger/model_server.py').encode() in argv and str(socket).encode() in argv:os.kill(int(e.name),signal.SIGTERM)
