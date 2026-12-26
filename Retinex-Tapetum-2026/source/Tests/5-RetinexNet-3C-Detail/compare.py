"""Compare already-trained variants of 6.2 on exactly matched test samples."""
import argparse,csv,json,math
from pathlib import Path
from PIL import Image,ImageDraw
from detail import MODES

def compare(inputs,out,visual=True):
    roots=[Path(p) for p in inputs];out=Path(out)
    if len(roots)<2 or len(roots)>3:raise ValueError('Select two or three independently trained variants.')
    if out.exists():raise FileExistsError(out)
    reports=[json.loads((p/'report.json').read_text()) for p in roots]
    modes=[r['config']['mode'] for r in reports]
    if len(set(modes))!=len(modes) or not set(modes)<=set(MODES):raise ValueError('Distinct signal modes required.')
    def protocol(r):
        a=dict(r['training_protocol']);c=dict(a.pop('config'));c.pop('mode')
        return a,c,r['test_samples'],r['decom_checkpoint']
    if any(protocol(r)!=protocol(reports[0]) for r in reports[1:]):raise ValueError('Incomparable data, checkpoint or budget.')
    tables=[list(csv.DictReader((p/'per_image_metrics.csv').open())) for p in roots]
    keysets=[{(r['image'],r['output']) for r in t} for t in tables]
    if not keysets[0] or any(k!=keysets[0] for k in keysets):raise ValueError('Image IDs differ.')
    if any(set(t[0])!=set(tables[0][0]) for t in tables):raise ValueError('Metric selections differ.')
    stage=out.with_name(out.name+'.partial');stage.mkdir(parents=True)
    rows=[r for t in tables for r in t]
    with (stage/'per_image_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    summaries=[]
    for mode,r in zip(modes,reports):
        for kind,m in r['metrics'].items():summaries.append({'mode':mode,'output':kind,'images':r['images'],**m})
    with (stage/'mean_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summaries[0].keys());w.writeheader();w.writerows(summaries)
    if visual:
        folder=stage/'Visual';folder.mkdir()
        for k in sorted(reports[0]['test_samples']):
            imgs=[]
            for root in roots:
                for name in ('input_image','base','refined'):
                    with Image.open(root/k/(name+'.png')) as im:imgs.append(im.copy().convert('RGB'))
            w,h=imgs[0].size
            if any(im.size!=(w,h) for im in imgs):raise ValueError('Image dimensions differ.')
            m=8;label=190;head=26
            sheet=Image.new('RGB',(label+3*w+4*m,len(roots)*(h+m)+head+2*m),'white');draw=ImageDraw.Draw(sheet)
            for j,txt in enumerate(('Input','R x L','Refined')):draw.text((label+m+j*(w+m),m),txt,fill='black')
            for i,mode in enumerate(modes):
                y=head+m+i*(h+m);draw.text((m,y+5),mode,fill='black')
                for j in range(3):sheet.paste(imgs[i*3+j],(label+m+j*(w+m),y))
            sheet.save(folder/(k+'.png'))
    (stage/'report.json').write_text(json.dumps({'modes':modes,'images':len(reports[0]['test_samples']),'scope':reports[0]['scope'],'structure_claim':reports[0]['structure_claim'],'summaries':summaries},indent=2,allow_nan=False))
    stage.rename(out);print(json.dumps(summaries,indent=2),flush=True)
    return summaries

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',nargs='+',required=True);p.add_argument('--output',required=True);p.add_argument('--no-visual',action='store_true');a=p.parse_args()
    compare(a.inputs,a.output,not a.no_visual)
