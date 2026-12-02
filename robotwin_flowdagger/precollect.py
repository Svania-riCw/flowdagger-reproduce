"""Precollect a strict failure candidate on idle devices while pilot eval runs."""
import fcntl,json,os,subprocess,time
from pathlib import Path
from multiprocessing.connection import Client
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'artifacts/adaptation_seed42';out.mkdir(parents=True,exist_ok=True)
lock=(out/'.precollect.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX)
try:
    socket=ROOT/'precollect.sock'
    for _ in range(120):
        try:
            with Client(str(socket),family='AF_UNIX',authkey=b'local-flowdagger') as c:
                c.send(dict(op='ping'));r=c.recv()
                if r['ok']:break
        except (FileNotFoundError,ConnectionRefusedError):time.sleep(2)
    else:raise RuntimeError('Precollection model server not ready')
    seed=100003;directory=out/f'rollout_{seed}';recovery=out/f'recovery_{seed}'
    env=dict(os.environ,FLOWDAGGER_ENV_GPU='4')
    def run(command,log,environment=None):
        with log.open('w') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True,env=environment)
    run(['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'rollout','--socket',str(socket),'--seed',str(seed),'--policy-seed','42','--max-time','500','--latent',str(ROOT/'artifacts/latent_policy_seed42.pkl'),'--output',str(directory)],out/'precollect_rollout_100003.log',env)
    meta=json.loads((directory/'metadata.json').read_text())
    if not meta['success']:
        run(['bash',str(ROOT/'robotwin_flowdagger/score_fresh.sh'),str(directory)],out/'precollect_score_100003.log')
        d=json.loads((directory/'dense_scores.jsonl').read_text().splitlines()[0])
        spans=[s for s in d['segments'] if s['score']==1 and s['end_s']-s['start_s']>=1]
        if spans and not d['invalid_clips']:
            run(['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'recover','--source',str(directory),'--intervene-time',str(spans[0]['start_s']),'--output',str(recovery)],out/'precollect_recovery_100003.log',env)
    (out/'precollect_complete.json').write_text(json.dumps(dict(seed=seed,source=str(directory),method='current pilot latent policy; no holdout data',complete=True),indent=2)+'\n')
finally:
    fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
