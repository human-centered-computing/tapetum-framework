"""Diagnostic only: measure exact Normal/Low/Base/Enhanced blind scores, no optimization."""
from pathlib import Path
import argparse,csv,json,statistics
import numpy as np
import torch
from evaluate_metrics import MetricEngine,rgb

def compare(result,device='cuda'):
    engine=MetricEngine(('niqe','brisque','pi'),device);rows=[]
    for folder in sorted((result/'Images').iterdir()):
        if not folder.is_dir():continue
        for name in ('Input','Normal','Base','Enhanced'):
            path=folder/(name+'.png')
            if not path.is_file():continue
            arr=rgb(path);row={'image':folder.name,'output':name,**engine.score(arr,None,None)}
            rows.append(row)
        print('Blind diagnostic:',folder.name,flush=True)
    if not rows:raise ValueError('No images')
    out=result/'ReferenceQuality';out.mkdir(exist_ok=False)
    summaries=[dict(output=name,images=len(group),**{k:statistics.mean(r[k] for r in group) for k in ('niqe','brisque','pi')}) for name in ('Input','Normal','Base','Enhanced') if (group:=[r for r in rows if r['output']==name])]
    for fname,records in [('per_image.csv',rows),('summary.csv',summaries)]:
        with (out/fname).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print(json.dumps(summaries,indent=2),flush=True)
    return summaries
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--result',type=Path,required=True);p.add_argument('--device',default='cuda');a=p.parse_args();compare(a.result,a.device)
