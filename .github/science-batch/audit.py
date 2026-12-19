"""Zero-shot pixel probes only. No verdict and no reference labels."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from science_image.views import ImageViews
from science_image.checkpoints import save_report
from science_image.probes import preflight


def records(shard):
    with (HERE/'inputs.csv').open() as f:
        data=list(csv.DictReader(f))
    assert len(data)==len({r['sha256'] for r in data})==125
    assert shard in range(5)
    return data[shard::5]


def main():
    cv2.setNumThreads(1)
    out=Path('probe-output')
    out.mkdir(exist_ok=True)
    summary=[]
    for row in records(int(os.environ['SHARD'])):
        k=row['id']
        try:
            with tempfile.TemporaryDirectory() as tmp:
                f=Path(tmp)/'input.png'
                subprocess.run(['curl','-fsSL','--retry','3','--max-time','90','--output',str(f),row['url']],check=True)
                if hashlib.sha256(f.read_bytes()).hexdigest()!=row['sha256']:
                    raise ValueError('unexpected input')
                v=ImageViews(f,profile='paper')
            data=preflight(v.image)
            save_report(dict(image_sha256=v.info['sha256'],**data),out/(k+'.json'))
            kinds=[e['origin_fact'] for e in data['leads']]
            bars=data['probes']['bars']
            summary.append(dict(id=k,completed=True,leads=kinds,
                                bars=bars['counts'] if bars else None,
                                legend=len(bars['legend']) if bars else None,
                                glyph_pairs=len(data['notation'].get('glyph',{}).get('comparisons',[]))))
            print('PROBE',k,kinds,flush=True)
        except Exception as exc:
            summary.append(dict(id=k,completed=False,error=type(exc).__name__,leads=[]))
            print('ERROR',k,repr(exc),flush=True)
        save_report(summary,out/'summary.json')
    n=sum(r["completed"] for r in summary)
    with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
        print('### Tools only · no predictions', file=f)
        print(f'{n}/{len(summary)} scanned · {sum(bool(r["leads"]) for r in summary)} flagged · {sum(len(r["leads"]) for r in summary)} leads',file=f)
        print('\n|ID|Tool candidates|\n|---|---|',file=f)
        for r in summary:
            print('|'+r['id']+'|'+(', '.join(r['leads']) or r.get('error','—'))+'|',file=f)
    if n!=len(summary):
        raise RuntimeError('Some inputs failed. See per-image status.')


if __name__=="__main__":
    main()
