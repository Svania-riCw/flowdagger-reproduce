"""Offline-gated DAgger rounds; strict fresh-video failure selection, no holdout leakage.
This is the RoboTwin/FLORA variant documented in REPRODUCTION.md.
"""
import argparse,json,subprocess,sys,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ROBO=ROOT.parent/'RoboTwin'
PYTHON=str(ROBO/'XPolicyLab/policy/Pi_05/openpi/.venv/bin/python')

def call(command,log):
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w') as f:subprocess.run(command,check=True,stdout=f,stderr=subprocess.STDOUT)

def rpc(request):
    from multiprocessing.connection import Client
    with Client(str(ROOT/'model.sock'),family='AF_UNIX',authkey=b'local-flowdagger') as c:
        c.send(request);r=c.recv()
        if not r['ok']:raise RuntimeError(r['error'])
        return r['result']

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seed-start',type=int,default=100002);p.add_argument('--episodes',type=int,default=48);p.add_argument('--policy-seed',type=int,default=42);p.add_argument('--round-size',type=int,default=5);p.add_argument('--evaluation-episodes',type=int,default=25);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    # Precollection and the main runner must never write the same trajectory concurrently.
    with (out/'.precollect.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fcntl.flock(lock,fcntl.LOCK_UN)
    # This run aggregates the verified pilot buffers; they are listed in provenance.
    successes=[str(ROOT/'artifacts/autonomous_100001')]
    recoveries=[str(ROOT/'artifacts/pilot_recovery_v3_aligned'),str(ROOT/'artifacts/adaptation_seed42/recovery_100003')]
    latent=str(ROOT/'artifacts/latent_policy_strict_seed42.pkl')
    results=[]
    if (out/'progress.json').exists():
        state=json.loads((out/'progress.json').read_text());successes=state['successful_autonomous'];recoveries=state['recoveries'];latent=state['latent_checkpoint'];results=state['episodes']
    done={r['seed'] for r in results}
    for index,seed in enumerate(range(a.seed_start,a.seed_start+a.episodes),1):
        if seed in done:continue
        directory=out/f'rollout_{seed}'
        if not (directory/'metadata.json').exists():
            command=['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'rollout','--seed',str(seed),'--policy-seed',str(a.policy_seed),'--max-time','500','--latent',latent,'--output',str(directory)]
            call(command,out/f'rollout_{seed}.log')
        meta=json.loads((directory/'metadata.json').read_text())
        if not meta.get('completed_without_error',True):raise RuntimeError(f'Incomplete/error rollout: {directory}')
        record=dict(seed=seed,autonomous_success=meta['success'],latent_checkpoint=meta.get('latent_checkpoint',latent),intervention=None)
        if meta['success']:
            if str(directory) not in successes:successes.append(str(directory))
        else:
            if not (directory/'dense_scores.jsonl').exists():call(['bash',str(ROOT/'robotwin_flowdagger/score_fresh.sh'),str(directory)],out/f'rewarder_{seed}.log')
            dense=json.loads((directory/'dense_scores.jsonl').read_text().splitlines()[0])
            if dense['invalid_clips']:
                record['skip_reason']='unparsed_dense_clip_requires_review'
            else:
                spans=[s for s in dense['segments'] if s['score']==1 and s['end_s']-s['start_s']>=1]
                if spans:
                    span=spans[0]
                    recovery=out/f'recovery_{seed}'
                    if not (recovery/'metadata.json').exists():call(['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'recover','--source',str(directory),'--intervene-time',str(span['start_s']),'--output',str(recovery)],out/f'recovery_{seed}.log')
                    correction=json.loads((recovery/'metadata.json').read_text())
                    record['intervention']=dict(trigger=span,recovery_success=correction['success'],directory=str(recovery))
                    if correction['success'] and str(recovery) not in recoveries:
                        recoveries.append(str(recovery))
                        call([PYTHON,str(ROOT/'robotwin_flowdagger/export_recovery.py'),str(recovery)],out/f'export_{seed}.log')
                else:record['skip_reason']='no_sustained_score_1_failure; no fabricated label'
        results.append(record)
        state=dict(episodes=results,successful_autonomous=successes,recoveries=recoveries,latent_checkpoint=latent,pilot_suboptimal_correction_included=True,method='FLORA retrospective failure gating + scripted expert FlowDAgger')
        (out/'progress.json').write_text(json.dumps(state,indent=2)+'\n')
        if index%a.round_size==0 or index==a.episodes:
            dataset=out/f'round_{index:03d}.npz'
            command=[PYTHON,str(ROOT/'robotwin_flowdagger/prepare_targets.py'),'--output',str(dataset)]
            for d in successes:command+=['--autonomous',d]
            for d in recoveries:command+=['--recovery',d]
            call(command,out/f'targets_{index:03d}.log')
            latent=str(out/f'latent_{index:03d}.pkl')
            training=rpc(dict(op='train',dataset=str(dataset),output=latent,seed=a.policy_seed,steps=2000))
            (out/f'training_{index:03d}.json').write_text(json.dumps(training,indent=2)+'\n')
            state['latent_checkpoint']=latent
            (out/'progress.json').write_text(json.dumps(state,indent=2)+'\n')
        print(json.dumps(record),flush=True)
    call([sys.executable,str(ROOT/'robotwin_flowdagger/evaluate.py'),'--latent',latent,'--output',str(out/'heldout_evaluation'),'--seed-start','200025','--episodes',str(a.evaluation_episodes),'--policy-seed',str(a.policy_seed)],out/'heldout_eval.log')
    print('ADAPTATION_AND_EVALUATION_COMPLETE',flush=True)
if __name__=='__main__':main()
