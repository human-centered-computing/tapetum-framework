"""Portable refinement: no sibling project source or runtime code download."""
# START — Changed by Murat Delen
# Title: Standard training and test lifecycle
# Description: Retain the byte-identical Wiener training implementation; replace manually
# named experiment roots and paired-only test invocation with separate standard controls.
# Previous: wiener_workflow.py --model-dir <experiment> --output <experiment> --train/--test
from pathlib import Path
from datetime import datetime
import argparse, csv, hashlib, importlib.util, json, os, shutil, statistics, subprocess, sys, time, tempfile

PIN='45cf011c3b3f0542cee3b44e76e22eb3638c8e7a'
EVAL_PIN='c7cdef4a1ab0e470a675980b31d868dcb7a24aa6'
HERE=Path(__file__).resolve().parent
SOURCE_MANIFEST=HERE/'_portable/manifest.json'
RUNTIME=None
ROOT=Path('/content/Retinex-Tapetum-2026')
DRIVE=Path('/content/drive/MyDrive/Retinex-Tapetum-2026')
MODEL='RetinexNet-3C'
BASE_MODEL='RetinexNet-3C-Basic'
FROZEN_CHANNELS=3
FULL=('psnr','ssim','lpips')
BLIND=('niqe','brisque','pi','loe')
NOISE=('reflectance-noise','illumination-noise','relit-noise','enhanced-noise')
OPTIONS=FULL+BLIND+NOISE+('performance','visual')
# START — Changed by Murat Delen
# Title: Local verified source bundle
# Description: No sibling project folders or remote code downloads at runtime.
# Previous: global code tree and manifest, remote evaluator.
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source_files():
    expected=json.loads(SOURCE_MANIFEST.read_text())
    for name,digest in expected.items():
        path=HERE/name
        if not path.is_file() or sha(path)!=digest:raise ValueError('Portable source SHA mismatch: '+name)
    return expected
# END — Changed by Murat Delen
def adapt_workflow_1c(source):
    """Strict two-point adaptation of verified historical 3C workflow."""
    replacements={
        "proto['channels']!=3":"proto['channels']!=1",
        "full.graph_model(full.upstream(upstream).read_bytes(),3,seed,tf)":"full.graph_model(full.upstream(upstream).read_bytes(),1,seed,tf)",
        "Frozen full 3C checkpoint or Train provenance mismatch":"Frozen original RetinexNet checkpoint or Train provenance mismatch",
        "Invalid frozen native 3C outputs":"Invalid frozen native RetinexNet outputs",
        "restoring frozen 3C":"restoring frozen RetinexNet",
    }
    for old,new in replacements.items():
        if source.count(old)!=1:raise ValueError('Unexpected verified workflow: '+old)
        source=source.replace(old,new)
    compile(source,'wiener_workflow_1c.py','exec')
    return source

# START — Changed by Murat Delen
# Title: Preserve historical workflow bytes in isolated temporary runtime
# Description: The verified local sources are copied into the original expected
# relative layout, preserving source and loss hashes of existing weights.
def prepare(root=None,legacy=False,shared=True):
    global RUNTIME
    source_files()
    if RUNTIME is None:RUNTIME=tempfile.TemporaryDirectory(prefix='portable-refinement-')
    code=Path(RUNTIME.name)/'code'
    mapping={
        '_portable/baseline_workflow.py':'RetinexNet-3C/workflow.py',
        '_portable/upstream_model.py':'RetinexNet/model.py',
        '_portable/losses.py':'RetinexNet-3C-Refinement-Tapetum/Common/Reference/losses.py',
        '_portable/config.py':'RetinexNet-3C-Refinement-Tapetum/Common/Reference/config.py',
        ('wiener_workflow_shared.py' if shared else 'wiener_workflow_legacy.py' if legacy else 'wiener_workflow.py'):('RetinexNet-3C-Refinement/wiener_workflow_shared.py' if shared else 'RetinexNet-3C-Refinement/wiener_workflow.py'),
        'shared_refinement.py':'RetinexNet-3C-Refinement/shared_refinement.py',
        'wiener_residual.py':'RetinexNet-3C-Refinement/wiener_residual.py'}
    for src,rel in mapping.items():
        dst=code/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copyfile(HERE/src,dst)
        if sha(dst)!=sha(HERE/src):raise ValueError('Runtime copy differs: '+rel)
    workflow=code/('RetinexNet-3C-Refinement/wiener_workflow_shared.py' if shared else 'RetinexNet-3C-Refinement/wiener_workflow.py')
    if FROZEN_CHANNELS==1:
        payload=adapt_workflow_1c(workflow.read_text()).encode()
        derived=workflow.with_name('wiener_workflow_1c_'+hashlib.sha256(payload).hexdigest()[:12]+'.py')
        if not derived.exists():derived.write_bytes(payload)
        if derived.read_bytes()!=payload:raise ValueError('Derived workflow differs')
        workflow=derived
    return workflow,code/'RetinexNet/model.py'
# END — Changed by Murat Delen
def module(name,path):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj
def parts(k):
    values=k.split(' / ')
    if any(not v or v in ('.','..') or '/' in v or chr(92) in v for v in values):raise ValueError('Invalid dataset name')
    return values
def model_path(base,dataset):return Path(base).joinpath('models',MODEL,*parts(dataset),'checkpoints')
def result_path(base,test,train):
    root=Path(base)/'results'/MODEL
    if train==test:return root.joinpath(*parts(test))
    return root.joinpath('Cross-Dataset',*parts(test),'trained-on-'+ '-'.join(parts(train)))
def frozen_path(base,dataset):return Path(base).joinpath('models',BASE_MODEL,*parts(dataset),'checkpoints')
def frozen_source(base,dataset,mode,selected=None):
    canonical=frozen_path(base,dataset).resolve()
    if mode=='Result' or not selected:
        return canonical
    if mode!='Test':raise ValueError('Unknown mode')
    path=Path(selected).expanduser().resolve()
    test_root=(Path(base)/'tests'/BASE_MODEL).resolve()
    if path!=canonical and test_root not in path.parents:
        raise ValueError('Başlangıç ağırlıkları standart models veya ilgili modelin tests klasöründen seçilmeli.')
    return path
def stamp():return datetime.now().strftime('%Y%m%d-%H%M%S-%f')
def promote(stage,dest,backup):
    if not (stage/'complete.json').is_file():raise ValueError('Incomplete stage; old record preserved')
    if stage.is_symlink() or dest.is_symlink():raise ValueError('Symlink path prohibited')
    dest.parent.mkdir(parents=True,exist_ok=True)
    old=dest.with_name(dest.name+('-backup-' if backup else '-rollback-')+stamp())
    if old.exists():raise FileExistsError(old)
    if dest.exists():dest.rename(old)
    try:stage.rename(dest)
    except BaseException:
        if old.exists():old.rename(dest)
        raise
    if old.exists():
        if backup:print('Backup:',old,flush=True)
        else:shutil.rmtree(old)
def run_live(cmd):
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
        for line in p.stdout:print(line,end='',flush=True)
        if p.wait():raise RuntimeError('Refinement process failed; existing canonical data protected')
def selected_metrics(metrics,paired):
    if set(metrics)-set(OPTIONS):raise ValueError('Unknown metrics')
    return tuple(k for k in metrics if paired or k not in FULL)
def train(dataset,frozen,output,settings,resume=True,overwrite=False,backup=True):
    workflow,upstream=prepare()
    if settings['width']!=64 or settings['w-char']!=1. or settings['w-ssim']!=1. or settings['lr']!=.001 or settings['pool']!=15 or settings['window']!=3 or settings['strength']!=1. or settings['val-ratio']!=0. or set(settings['inputs'])!={'low','reflectance','illumination','structure'}:raise ValueError('Shared Refinement requires width64, Adam .001 then .0001, unified loss')
    if not (frozen/'complete.json').is_file():raise FileNotFoundError('Complete frozen baseline training required: '+str(frozen))
    if output.exists() and not overwrite and (output/'complete.json').is_file():
        raise FileExistsError('Completed checkpoint preserved; choose overwrite to retrain')
    if output.exists() and not overwrite and not resume:raise FileExistsError('Resume or overwrite required')
    stage_root=output.parent/('.pending-'+stamp()+'-refinement')
    if resume and not overwrite:
        candidates=sorted(output.parent.glob('.pending-*-refinement'),key=lambda p:p.stat().st_mtime,reverse=True)
        for c in candidates:
            if (c/'wiener-hf'/'last.pt').is_file() and not (c/'wiener-hf'/'complete.json').exists():
                proto=json.loads((c/'wiener-hf'/'protocol.json').read_text())
                if proto.get('shared_refinement')=='shared-refinement-64-v1' and all(proto.get(k)==settings[k] for k in ('epochs','batch','crop','seed','lr','width','pool','window','strength')) and proto['selected_inputs']==sorted(settings['inputs']) and proto['loss']['charbonnier']==settings['w-char'] and proto['loss']['ssim']==settings['w-ssim']:
                    stage_root=c;break
    stage=stage_root/'wiener-hf'
    if resume and not overwrite and output.exists() and not (output/'complete.json').is_file() and not stage.exists():
        stage_root.mkdir(parents=True,exist_ok=True);shutil.copytree(output,stage)
    args=[sys.executable,'-u',str(workflow),'--dataset',str(dataset),'--frozen-model',str(frozen),'--upstream-cache',str(upstream),'--model-dir',str(stage_root),'--output',str(stage_root/'unused-results'),'--modes','wiener-hf','--inputs',*settings['inputs'],'--train']
    for k,v in settings.items():
        if k!='inputs':args+=['--'+k,str(v)]
    run_live(args)
    done=json.loads((stage/'complete.json').read_text())
    if done['best_sha']!=sha(stage/'best.pt'):raise ValueError('Best checkpoint hash mismatch')
    (stage/'Hyperparameters.json').write_text(json.dumps({'baseline_source_commit':PIN,'source_manifest_sha256':sha(SOURCE_MANIFEST),'actual_protocol':done['protocol']},indent=2))
    promote(stage,output,backup)
def test_items(root,paired,wf):
    if paired:return wf.pairs(root,'Test')
    for p in (root/'Test'/'Low',root/'Low',root/'Test',root):
        if p.is_dir():
            try:return [(k,q,None) for k,q in wf.index(p).items()]
            except ValueError:continue
    raise FileNotFoundError('No test images')
def test(dataset,frozen,weights,dest,paired,metrics):
    import torch,numpy as np
    from types import SimpleNamespace
    metrics=selected_metrics(metrics,paired)
    if not metrics:raise ValueError('Select at least one valid metric')
    done=json.loads((weights/'complete.json').read_text());proto=done['protocol']
    old=HERE/'wiener_workflow_legacy.py'
    old_sha=hashlib.sha256((adapt_workflow_1c(old.read_text()).encode() if FROZEN_CHANNELS==1 else old.read_bytes())).hexdigest()
    shared=proto.get('shared_refinement')=='shared-refinement-64-v1'
    workflow,upstream=prepare(legacy=proto['source_sha']==old_sha,shared=shared)
    w=module('wiener_independent',workflow)
    ev=module('refinement_metrics',HERE/'_portable/evaluate.py')
    if done['mode']!='wiener-hf' or done['best_sha']!=sha(weights/'best.pt'):raise ValueError('Checkpoint verification failed')
    ident=w.checkpoint_identity(frozen,proto['frozen']['protocol']['train'])
    # START — Changed by Murat Delen
    # Title: Relocated checkpoint verification
    # Description: Only absolute prefixes may change when transferring weights;
    # protocol and every checkpoint shard hash still must match.
    # Previous: ident != proto['frozen']
    def identity_bytes(x):
        return {'protocol':x['protocol'],'files':{k:v['hashes'] for k,v in x['files'].items()}}
    if identity_bytes(ident)!=identity_bytes(proto['frozen']) or proto['source_sha']!=sha(workflow) or proto['guide_sha']!=sha(workflow.with_name('shared_refinement.py' if shared else 'wiener_residual.py')):raise ValueError('Frozen/source provenance differs')
    # END — Changed by Murat Delen
    device='cuda' if torch.cuda.is_available() else 'cpu'
    a=SimpleNamespace(device=device,inputs=proto['selected_inputs'],pool=proto['pool'],window=proto['window'],strength=proto['strength'])
    model=w.ResidualRefiner(proto['width'],aux_channels=9 if shared else 18).to(device)
    state=torch.load(weights/'best.pt',map_location='cpu',weights_only=True)
    if state['protocol']!=proto or state['mode']!='wiener-hf':raise ValueError('Stored checkpoint protocol differs')
    model.load_state_dict(state['model'],strict=True);model.eval()
    items=test_items(dataset,paired,w.full);engine=ev.MetricEngine([k for k in metrics if k in FULL+BLIND],device)
    dest.mkdir(parents=True,exist_ok=False)
    frozen_model=w.Frozen(ident,upstream,proto['seed']);rows=[];receipts=[];timing=[]
    params={'DecomNet':sum(int(np.prod(v.shape.as_list())) for v in frozen_model.m.var_Decom),'RelightNet':sum(int(np.prod(v.shape.as_list())) for v in frozen_model.m.var_Relight),'Refinement':sum(p.numel() for p in model.parameters())}
    devices=[{'name':v.name,'type':v.device_type} for v in frozen_model.session.list_devices()]
    native={}
    def recording_frozen(x):
        out=frozen_model(x);native['relit']=out[3];return out
    try:
        with torch.no_grad():
            for i,(key,p,q) in enumerate(items,1):
                x=w.full.load(p);y=w.full.load(q) if q else None
                if y is not None and x.shape!=y.shape:raise ValueError('Shape mismatch')
                low,base,hf,*_=w.make_inputs(x[None],recording_frozen,a,'wiener-hf');model(low,base,hf)
                if device=='cuda':torch.cuda.synchronize()
                t=time.perf_counter()
                low,base,hf,r,l,b,g=w.make_inputs(x[None],recording_frozen,a,'wiener-hf')
                z,delta=model(low,base,hf)
                if device=='cuda':torch.cuda.synchronize()
                ms=1000*(time.perf_counter()-t);timing.append(ms);z=w.as_array(z)[0]
                if not np.isfinite(z).all():raise ValueError('Nonfinite inference')
                target=dest/'Images'/key;target.mkdir(parents=True)
                values={'Input':x,'Reflectance':r[0],'Illumination':l[0],'RelitIllumination':native['relit'][0],'Base':b[0],'Enhanced':z,'Residual':w.as_array(delta)[0]}
                # The original author repeats L and delta across RGB for reconstruction.
                # Export authentic 1-channel maps (the repeated representation is only auxiliary).
                if FROZEN_CHANNELS==1:
                    for name in ('Illumination','RelitIllumination'):
                        v=values[name]
                        if v.shape[-1]!=3 or not np.allclose(v,v[...,:1],rtol=0,atol=1e-7):
                            raise ValueError('Expected repeated native one-channel illumination: '+name)
                        values[name]=v[...,:1]
                if y is not None:values['Normal']=y
                saved_names=[k for k in values if os.environ.get('RETINEX_TEST_INTERMEDIATE','1')!='0' or k in ('Input','Normal','Enhanced')]
                for name in saved_names:w.save_map(target,name,values[name],name=='Residual')
                scores=engine.score(ev.rgb(target/'Enhanced.png'),ev.rgb(target/'Input.png'),ev.rgb(target/'Normal.png') if q else None)
                if set(metrics)&set(NOISE):
                    mask=w.full.flat_mask(x)
                    for metric,name in zip(NOISE,('Reflectance','Illumination','RelitIllumination','Enhanced')):
                        if metric in metrics:scores[metric]=w.full.noise(np.clip(values[name],0,1),mask)
                if 'performance' in metrics:scores['inference_ms']=ms
                rows.append({'image':key,**scores});receipts.append({'image':key,'low_sha256':sha(p),'normal_sha256':sha(q) if q else None,'enhanced_sha256':sha(target/'Enhanced.png')})
                if 'visual' in metrics:
                    (dest/'Visuals').mkdir(exist_ok=True);ev.montage(dest/'Visuals'/(key+'.png'),[(k,target/(k+'.png')) for k in saved_names if k!='Residual'])
                print(f'Test {i}/{len(items)}: {key}',flush=True)
    finally:frozen_model.close()
    summary={'images':len(rows),**{k:statistics.mean(r[k] for r in rows) for k in rows[0] if k!='image'}}
    if 'performance' in metrics:summary.update(parameters=sum(params.values()),FPS=1000*len(timing)/sum(timing))
    for fname,records in (('per_image.csv',rows),('summary.csv',[summary])):
        with (dest/fname).open('w',newline='') as f:writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (dest/'Hyperparameters.json').write_text(json.dumps({'baseline_source_commit':PIN,'source_manifest_sha256':sha(SOURCE_MANIFEST),'actual_protocol':proto,'metrics':metrics,'test':receipts},indent=2))
    (dest/'protocol.json').write_text(json.dumps({'source':proto['source_sha'],'baseline_source_commit':PIN,'source_manifest_sha256':sha(SOURCE_MANIFEST),'metric_source':EVAL_PIN,'paired':paired,'metrics':metrics,'model_training':proto,'checkpoint_hashes':{'Refinement/best.pt':done['best_sha'],**{phase+'/'+name:digest for phase,obj in ident['files'].items() for name,digest in obj['hashes'].items()}},'test':receipts,'metric_convention':'RGB 8-bit exports; noise relative luminance RMS proxy on common input mask; no target in inference','device':devices,'packages':{k:ev.version(k) for k in ('tensorflow','torch','lpips','pyiqa','scikit-image','numpy')},'timing_protocol':'One warmup then full frozen decomposition and enhancement plus Wiener refinement, batch 1; CUDA synchronized; no IO','parameter_breakdown':params},indent=2))
    (dest/'complete.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
# START — Changed by Murat Delen
# Title: Portable train and test CLI
# Description: Explicit paths, no Colab, no dependency on another project folder.
def main():
    p=argparse.ArgumentParser(description=__doc__);commands=p.add_subparsers(dest='action',required=True)
    tr=commands.add_parser('train');te=commands.add_parser('test');base=commands.add_parser('train-base',help='Create compatible frozen weights using bundled baseline');commands.add_parser('verify-source')
    base.add_argument('--dataset',type=Path,required=True);base.add_argument('--output',type=Path,required=True)
    base.add_argument('--epochs-decom',type=int,default=100);base.add_argument('--epochs-relight',type=int,default=100);base.add_argument('--batch',type=int,default=16);base.add_argument('--crop',type=int,default=96);base.add_argument('--lr',type=float,default=.001);base.add_argument('--seed',type=int,default=42)
    for q in (tr,te):
        q.add_argument('--dataset',type=Path,required=True);q.add_argument('--frozen',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    for k,v in {'epochs':100,'batch':16,'crop':96,'seed':42,'lr':.001,'width':64,'pool':15,'window':3,'strength':1.,'val-ratio':0.0,'w-char':1.,'w-ssim':1.}.items():
        tr.add_argument('--'+k,type=type(v),default=v,dest=k)
    tr.add_argument('--inputs',nargs='+',choices=['low','reflectance','illumination','relit','clean-reflectance','clean-illumination','structure'],default=['low','reflectance','illumination','structure'])
    tr.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    tr.add_argument('--restart',action='store_true');tr.add_argument('--overwrite',action='store_true');tr.add_argument('--no-backup',action='store_true')
    te.add_argument('--weights',type=Path,required=True);te.add_argument('--paired',action='store_true');te.add_argument('--metrics',nargs='+',choices=OPTIONS,required=True)
    args=p.parse_args()
    if args.action=='verify-source':
        workflow,upstream=prepare();print('Verified local bundle:',MODEL,sha(workflow),sha(upstream));return
    if args.action=='train-base':
        workflow,upstream=prepare();baseline=workflow.parent.parent/'RetinexNet-3C/workflow.py'
        cmd=[sys.executable,'-u',str(baseline),'--dataset',str(args.dataset.resolve()),'--model-root',str(args.output.resolve()),'--output',str(args.output.resolve()/'unused-test'),'--upstream-cache',str(upstream),'--channels',str(FROZEN_CHANNELS),'--resume','--train']
        for k in ('epochs_decom','epochs_relight','batch','crop','lr','seed'):cmd+=['--'+k.replace('_','-'),str(getattr(args,k))]
        run_live(cmd);return
    if args.action=='train':
        settings={k:v for k,v in vars(args).items() if k not in ('action','dataset','frozen','output','restart','overwrite','no_backup')}
        train(args.dataset.resolve(),args.frozen.resolve(),args.output.resolve(),settings,not args.restart,args.overwrite,not args.no_backup)
    else:test(args.dataset.resolve(),args.frozen.resolve(),args.weights.resolve(),args.output.resolve(),args.paired,args.metrics)
if __name__=='__main__':main()
# END — Changed by Murat Delen
