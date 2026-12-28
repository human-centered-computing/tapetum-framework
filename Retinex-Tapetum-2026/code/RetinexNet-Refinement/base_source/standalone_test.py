"""Standalone original RetinexNet test with selectable paired/blind metrics."""
# START — Changed by Murat Delen
# Title: Independent, reference-aware test evaluation
# Description: Reuse completed checkpoints without retraining, allow independent
# test datasets, and never compute reference metrics without a normal-light image.
import argparse, csv, hashlib, importlib.util, json, os, shutil, statistics, sys, time
from pathlib import Path
from datetime import datetime
FULL=('psnr','ssim','lpips')
BLIND=('niqe','brisque','pi','loe')
NOISE=('reflectance-noise','illumination-noise','relit-noise','enhanced-noise')
OPTIONS=FULL+BLIND+NOISE+('performance','visual')
ROOT=Path(__file__).resolve().parent
PIN='45cf011c3b3f0542cee3b44e76e22eb3638c8e7a'
EVAL_PIN='c7cdef4a1ab0e470a675980b31d868dcb7a24aa6'

def active_metrics(selected,paired):
    if set(selected)-set(OPTIONS):raise ValueError('Unknown metrics')
    return tuple(k for k in selected if paired or k not in FULL)

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def test_items(root,paired,workflow):
    if paired:return workflow.pairs(root,'Test')
    candidates=[root/'Test'/'Low',root/'Low',root/'Test',root]
    for folder in candidates:
        if not folder.is_dir():continue
        try: files=workflow.index(folder)
        except ValueError:continue
        return [(k,p,None) for k,p in files.items()]
    raise FileNotFoundError(f'No unpaired test images at {root}')

def run(dataset,weight_dir,output,paired,selected,seed=42,device='cpu'):
    import numpy as np
    from PIL import Image,ImageDraw
    selected=active_metrics(selected,paired)
    if not selected:raise ValueError('Select at least one metric or output')
    workflow_path=ROOT/'protocol_workflow.py'
    eval_path=ROOT/'evaluate.py'
    from standalone_train import verified_model,tensorflow,local_checkpoint
    raw=verified_model()
    if not eval_path.is_file() or hashlib.sha256(eval_path.read_bytes()).hexdigest()!='9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023':
        raise ValueError('Missing or modified bundled evaluator: '+str(eval_path))
    wf=module('retinex_workflow',workflow_path); ev=module('retinex_metrics',eval_path)
    done=json.loads((weight_dir/'complete.json').read_text());prot=done['protocol']
    if prot['channels']!=1 or prot['workflow_sha256']!=wf.sha(workflow_path) or prot['upstream']!=wf.UPSTREAM_REV or prot.get('source_blob')!=wf.UPSTREAM_BLOB:raise ValueError('Checkpoint provenance differs')
    items=test_items(dataset,paired,wf); print(f'Test: {len(items)} images; paired={paired}; selected={selected}',flush=True)
    tf=tensorflow()
    m,sess=wf.graph_model(raw,1,seed,tf)
    try:
        checkpoint_hashes={}
        for phase,saver in [('Decom',m.saver_Decom),('Relight',m.saver_Relight)]:
            cp=local_checkpoint(tf,weight_dir/phase)
            for f in sorted(Path(cp).parent.glob(Path(cp).name+'.*')):checkpoint_hashes[f'{phase}/{f.name}']=wf.sha(f)
            saver.restore(sess,cp)
        active=[k for k in selected if k in FULL+BLIND]
        engine=ev.MetricEngine(active,device)
        output.mkdir(parents=True,exist_ok=False); rows=[]; timing=[]; receipts=[]
        params={'DecomNet':sum(int(np.prod(v.shape.as_list())) for v in m.var_Decom),'RelightNet':sum(int(np.prod(v.shape.as_list())) for v in m.var_Relight)}
        for i,(key,p,q) in enumerate(items,1):
            x=wf.load(p); y=wf.load(q) if q else None
            if y is not None and x.shape!=y.shape:raise ValueError('Shape mismatch '+key)
            ops=[m.output_R_low,m.output_I_low,m.output_I_delta,m.output_S]; feed={m.input_low:x[None]}
            sess.run(ops,feed); st=time.perf_counter(); r,l,d,s=[v[0] for v in sess.run(ops,feed)]; ms=(time.perf_counter()-st)*1000;timing.append(ms)
            if not all(np.isfinite(v).all() for v in (r,l,d,s)):raise ValueError('Nonfinite inference')
            l=l[...,:1];d=d[...,:1];enh=np.clip(s,0,1)
            target=output/'Images'/key;target.mkdir(parents=True)
            tensors={'Input':x,'Reflectance':r,'Illumination':l,'RelitIllumination':d,'Reconstruction':r*l,'EnhancedRaw':s,'Enhanced':enh}
            if y is not None:tensors['Normal']=y
            saved_names=[k for k in tensors if os.environ.get("RETINEX_TEST_INTERMEDIATE","1")!="0" or k in ("Input","Normal","Enhanced")]
            for name in saved_names:wf.save_tensor(target/name,tensors[name])
            # Use explicitly documented 8-bit exported RGB metrics, same evaluator as other models.
            scores=engine.score(ev.rgb(target/'Enhanced.png'),ev.rgb(target/'Input.png'),ev.rgb(target/'Normal.png') if y is not None else None)
            if set(selected)&set(NOISE):
                mask=wf.flat_mask(x)
                for metric,name in wf.NOISE_COMPONENTS.items():
                    if metric in selected:scores[metric]=wf.noise(np.clip(tensors[name],0,1),mask)
            if 'performance' in selected:scores['inference_ms']=ms
            rows.append({'image':key,**scores});receipts.append({'image':key,'low_sha256':wf.sha(p),'normal_sha256':wf.sha(q) if q else None,'enhanced_sha256':wf.sha(target/'Enhanced.png')})
            if 'visual' in selected:
                names=['Input','Reflectance','Illumination','RelitIllumination','Enhanced']+(['Normal'] if y is not None else [])
                (output/'Visuals').mkdir(exist_ok=True);ev.montage(output/'Visuals'/f'{key}.png',[(n,target/(n+'.png')) for n in names if n in saved_names])
            print(f'Test {i}/{len(items)}: {key}',flush=True)
        summary={'images':len(rows),**{k:statistics.mean(row[k] for row in rows) for k in rows[0] if k!='image'}}
        if 'performance' in selected:summary.update(parameters=sum(params.values()),FPS=1000*len(timing)/sum(timing))
        with (output/'per_image.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        with (output/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary));w.writeheader();w.writerow(summary)
        wf.write_json(output/'protocol.json',{'source':'RetinexNet-standalone-v1','source_reference':PIN,'metric_source':EVAL_PIN,'paired':paired,'metrics':selected,'model_training':prot,'checkpoint_hashes':checkpoint_hashes,'test':receipts,'metric_convention':'RGB 8-bit exports; noise relative luminance RMS proxy on common input mask; no target in inference','device':[{'name':v.name,'type':v.device_type} for v in sess.list_devices()],'packages':{k:ev.version(k) for k in ('tensorflow','torch','lpips','pyiqa','scikit-image','numpy')},'timing_protocol':'One warmup then one synchronized session.run, batch 1; no IO'})
        wf.write_json(output/'complete.json',summary); print(json.dumps(summary,indent=2),flush=True)
    finally:sess.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--paired',action='store_true');p.add_argument('--metrics',nargs='+',choices=OPTIONS,required=True);p.add_argument('--device',default='cpu');a=p.parse_args();run(a.dataset,a.weights,a.output,a.paired,a.metrics,device=a.device)
if __name__=='__main__':main()
# END — Changed by Murat Delen
