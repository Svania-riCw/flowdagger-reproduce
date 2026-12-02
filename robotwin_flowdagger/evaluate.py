"""Paired, expert-free frozen-vs-adapted evaluation on held-out initial seeds."""
import argparse,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--latent',required=True);p.add_argument('--output',required=True);p.add_argument('--seed-start',type=int,default=200000);p.add_argument('--episodes',type=int,default=1);p.add_argument('--policy-seed',type=int,default=42);p.add_argument('--socket',default=str(ROOT/'model.sock'));a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    records=[]
    for seed in range(a.seed_start,a.seed_start+a.episodes):
        for method in ['frozen','flowdagger']:
            directory=out/f'{method}_{seed}'
            if not (directory/'metadata.json').exists():
                command=['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'rollout','--socket',a.socket,'--seed',str(seed),'--policy-seed',str(a.policy_seed),'--max-time','500','--output',str(directory)]
                if method=='flowdagger':command+=['--latent',str(Path(a.latent).resolve())]
                with (out/f'{method}_{seed}.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
            meta=json.loads((directory/'metadata.json').read_text())
            if not meta.get('completed_without_error',True):raise RuntimeError(f'Incomplete/error rollout must not count as an evaluation trial: {directory}')
            record=dict(method=method,seed=seed,success=meta['success'],steps=meta['steps'],sim_time_s=meta['sim_time_s'],latent_checkpoint=meta.get('latent_checkpoint'),expert_interventions=0,output=str(directory))
            records.append(record)
            (out/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            print(json.dumps(record),flush=True)
    summary={m:dict(episodes=a.episodes,successes=sum(r['success'] for r in records if r['method']==m)) for m in ['frozen','flowdagger']}
    summary['protocol']=dict(paired_initial_seeds=True,expert_free=True,training_seed=a.policy_seed,holdout_seeds=list(range(a.seed_start,a.seed_start+a.episodes)),pilot=a.episodes<25)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
