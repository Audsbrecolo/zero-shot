"""Only this post-inference step joins the ground truth to the predictions."""
import json
import os
from pathlib import Path
from run import assigned, POLICY

out=Path('batch-output')
out.mkdir(exist_ok=True)
results=[]
for row,source,_,_ in assigned(int(os.environ['SHARD'])):
    k=row['id']
    label='real' if source in ('real','mydata/real') else 'ai_generated'
    item=dict(id=k,cohort='repeat' if k in ('001','017','061','114') else 'diagnostic',
              expected=label,prediction='incomplete',binary='incomplete',completed=False,
              correct=False,decided=False,observations=None,kept=None,rounds=None,calls=None)
    path=out/(k+'.json')
    if path.is_file():
        report=json.loads(path.read_text())
        assert report['image']['sha256']==row['sha256']
        assert report['purification']['settings']['policy']==POLICY
        pred=report['verdict']['label']
        assert pred in ('real','ai_generated','uncertain')
        item.update(prediction=pred,completed=True,correct=pred==label,decided=pred!='uncertain',
                    binary=report['binary_comparison']['label'],binary_basis=report['binary_comparison']['basis'],
                    observations=report['evidence_stats']['candidates'],kept=report['evidence_stats']['keep'],
                    rounds=len(report['purification']['rounds']),calls=report['calls'],
                    tool_leads=sum(bool(e.get('origin_fact')) for e in report['candidates']),
                    reward=sum(r.get('reward',0.) for r in report['reviews']))
    results.append(item)
(out/'summary.json').write_text(json.dumps(results,indent=2))
with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
    print('### Primary verdict and separate forced-choice control',file=f)
    print('|ID|Group|Source|Verdict|Candidates|Kept|Rounds|Calls|Binary control|\n|---|---|---|---|---|---|---|---|---|',file=f)
    for r in results:
        print('|{id}|{cohort}|{expected}|{prediction}|{observations}|{kept}|{rounds}|{calls}|{binary}|'.format(**r),file=f)
