"""Compare independently evaluated Retinex variants without mixing test sets."""
# START — Changed by Murat Delen
# Title: Model/dataset result comparison
# Description: Require matching test identities and input/reference fingerprints; compare
# only metrics actually measured with the same evaluation convention.
import argparse
import csv
import json
import math
from pathlib import Path

MODELS=('RetinexNet','RetinexNet-3C','RetinexNet-3C-Refinement')

def read_result(root, model, dataset, training=None):
    if model not in MODELS:
        raise ValueError('Unknown model: '+model)
    parts=dataset.split(' / ')
    if any(p in ('','.','..') or '/' in p or chr(92) in p for p in parts):
        raise ValueError('Invalid dataset')
    base=Path(root).joinpath('results',model)
    if training and training!=dataset:
        train_parts=training.split(' / ')
        if any(p in ('','.','..') or '/' in p or chr(92) in p for p in train_parts):raise ValueError('Invalid training dataset')
        path=base.joinpath('Cross-Dataset',*parts,'trained-on-'+'-'.join(train_parts))
    else:path=base.joinpath(*parts)
    protocol=json.loads((path/'protocol.json').read_text())
    complete=json.loads((path/'complete.json').read_text())
    receipts={r['image']:(r['low_sha256'],r.get('normal_sha256')) for r in protocol['test']}
    if len(receipts)!=len(protocol['test']) or not receipts:
        raise ValueError('Duplicate or missing test identity in '+model)
    with (path/'per_image.csv').open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=len(receipts) or {r['image'] for r in rows}!=set(receipts):
        raise ValueError('Incomplete result: '+model)
    with (path/'summary.csv').open(newline='') as stream:
        summary=list(csv.DictReader(stream))
    if len(summary)!=1 or int(summary[0]['images'])!=len(receipts):
        raise ValueError('Summary count mismatch: '+model)
    return protocol,complete,receipts,summary[0]

def compare(root, dataset, models=MODELS, selected=None, training=None):
    if len(models)<2 or len(set(models))!=len(models):
        raise ValueError('Select distinct models (at least two)')
    results=[read_result(root,model,dataset,training) for model in models]
    proto,_,ids,_=results[0]
    for model,(other,_,images,_) in zip(models,results):
        if ids!=images:
            raise ValueError('Test fingerprints differ: '+model)
        for k in ('paired','metric_source','metric_convention'):
            if proto.get(k)!=other.get(k) or k not in proto:
                raise ValueError(f'Evaluation protocol differs: {model}: {k}')
    metrics=[]
    for key in results[0][3]:
        if key=='images' or not all(key in row[3] for row in results):
            continue
        try: values=[float(row[3][key]) for row in results]
        except (TypeError,ValueError): continue
        if all(math.isfinite(v) for v in values):
            metrics.append(key)
    if selected is not None:
        missing=set(selected)-set(metrics)
        if missing:raise ValueError('Selected metrics unavailable in every model: '+', '.join(sorted(missing)))
        metrics=[k for k in metrics if k in selected]
    if not metrics:
        raise ValueError('No common finite measured metrics')
    return [{'model':m,'images':len(ids),**{k:float(r[3][k]) for k in metrics}} for m,r in zip(models,results)]

# START — Changed by Murat Delen
# Title: Selectable comparison dashboard
# Description: Match the independent evaluation panels; only available common metrics are compared.
def show():
    import ipywidgets as W
    from IPython.display import display, clear_output
    from datetime import datetime
    import shutil
    paired=['RetinexNet-Dataset','LOL-v1','LOL-v2 / Real_captured','LOL-v2 / Synthetic','UHD-LL down4','UHD-LL 4K','LSRW / Huawei','LSRW / Nikon','LoLI-Street']
    blind=['LIME','DICM','MEF','NPE','VV']
    train=W.Dropdown(options=paired,value=paired[0],description='Training dataset',layout=W.Layout(width='95%'))
    test=W.Dropdown(options=paired+blind,value=paired[0],description='Test dataset',layout=W.Layout(width='95%'))
    models={m:W.Checkbox(value=True,description=m,indent=False) for m in MODELS}
    full=('psnr','ssim','lpips'); no_ref=('niqe','brisque','pi','loe')
    other=('reflectance-noise','illumination-noise','relit-noise','enhanced-noise','parameters','inference_ms','FPS')
    checks={m:W.Checkbox(value=True,description=m,indent=False) for m in full+no_ref+other}
    save=W.Checkbox(value=True,description='Drive’a kaydet');overwrite=W.Checkbox(value=False,description='Üzerine yaz');backup=W.Checkbox(value=True,description='Eskisini yedekle')
    run=W.Button(description='Karşılaştır',button_style='info');log=W.Output()
    def update(change=None):
        for k in full:
            checks[k].disabled=test.value in blind
            checks[k].value=test.value not in blind
    test.observe(update,names='value');update()
    def action(_):
        with log:
            clear_output(wait=True)
            try:
                root=Path('/content/drive/MyDrive/Retinex-Tapetum-2026') if save.value else Path('/content/Retinex-Tapetum-2026')
                if save.value and not root.is_dir():
                    from google.colab import drive
                    drive.mount('/content/drive')
                keys=[k for k,w in checks.items() if w.value and not w.disabled]
                selected=[k for k,w in models.items() if w.value]
                rows=compare(root,test.value,selected,keys,train.value)
                import pandas as pd
                display(pd.DataFrame(rows))
                dest=root/'results'/'Comparison'/'Retinex'
                if train.value!=test.value:
                    dest=dest/'Cross-Dataset'
                dest=dest.joinpath(*test.value.split(' / '))
                if train.value!=test.value:dest=dest/('trained-on-'+train.value.replace(' / ','-'))
                dest.mkdir(parents=True,exist_ok=True);out=dest/'comparison.csv'
                if out.exists():
                    if not overwrite.value:raise FileExistsError('Existing comparison preserved: '+str(out))
                    if backup.value:shutil.copy2(out,out.with_name('comparison-backup-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'.csv'))
                tmp=out.with_suffix('.partial')
                with tmp.open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                tmp.replace(out);print('Karşılaştırma kaydedildi:',out)
            except Exception as exc:print('Karşılaştırma durdu:',exc)
    run.on_click(action)
    display(W.VBox([W.HTML('<h3>RetinexNet, RetinexNet-3C ve Refinement — Karşılaştırma</h3>'),train,test,W.VBox(list(models.values())),W.HTML('<b>Referanslı</b>'),W.HBox([checks[k] for k in full]),W.HTML('<b>Referanssız</b>'),W.HBox([checks[k] for k in no_ref]),W.HTML('<b>Gürültü ve performans</b>'),W.VBox([checks[k] for k in other]),W.HBox([overwrite,backup,save]),run,log]))
# END — Changed by Murat Delen

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--dataset',required=True)
    parser.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    parser.add_argument('--metrics',nargs='+')
    parser.add_argument('--training-dataset')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    rows=compare(args.root,args.dataset,tuple(args.models),args.metrics,args.training_dataset)
    print(json.dumps(rows,indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

if __name__=='__main__':main()
# END — Changed by Murat Delen
