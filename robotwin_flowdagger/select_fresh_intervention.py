import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--allow-suboptimal',action='store_true');a=p.parse_args()
source=Path(a.source)
records=[json.loads(l) for l in (source/'dense_scores.jsonl').read_text().splitlines()]
assert len(records)==1
r=records[0]
if r['invalid_clips']:raise RuntimeError('Unparsed rewarder clips must be reviewed before automatic gating')
spans=[s for s in r['segments'] if s['score']==1 and s['end_s']-s['start_s']>=1]
if not spans and a.allow_suboptimal:
    spans=[s for s in r['segments'] if s['score']==2 and s['end_s']-s['start_s']>=1]
if not spans:raise RuntimeError('No sustained failure in this fresh rollout; do not invent an intervention label')
selected=spans[0]
steps=json.loads((source/'steps.json').read_text());eligible=[s for s in steps if s['time_s']<=selected['start_s']]
assert eligible
result=dict(trigger=selected,selected_state=eligible[-1],source=str(source),criterion=f'first dense score={selected["score"]} span lasting >=1s; retrospective offline gate; suboptimal fallback={a.allow_suboptimal}')
(source/'intervention_selection.json').write_text(json.dumps(result,indent=2)+'\n')
print(selected['start_s'])
