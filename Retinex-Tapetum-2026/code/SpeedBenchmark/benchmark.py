"""Separate synchronized full-inference benchmark; never trains or changes weights."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
MODELS = ('RetinexNet', 'RetinexNet-3C', 'RetinexNet-Refinement',
          'RetinexNet-3C-Refinement', 'RetinexTapetum')
STAGED = {f'RetinexNet-3C-Tapetum-{mode.upper() if mode=="rgb" else mode.title()}'+
          ('-Refinement' if stage=='refinement' else ''):(mode,stage)
          for mode in ('rgb','spatial','both') for stage in ('tapetum','refinement')}
JOINT_SWITCHES = {
    'decom':(False,False,False,False), 'rgb':(True,False,False,False),
    'spatial':(False,True,False,False), 'rgb-spatial':(True,True,False,False),
    'refinement':(False,False,True,False), 'rgb-refinement':(True,False,True,False),
    'spatial-refinement':(False,True,True,False),
    'rgb-spatial-refinement':(True,True,True,False), 'relight-refinement':(False,False,True,True),
}
JOINT = {}
for variant,(_,spatial,refinement_enabled,_) in JOINT_SWITCHES.items():
    for gate in ((True,False) if spatial else (True,)):
        for hf in ((True,False) if refinement_enabled else (True,)):
            g=('on' if gate else 'off') if spatial else 'na'
            h=('on' if hf else 'off') if refinement_enabled else 'na'
            JOINT[f'JointAblation/{variant}--darkgate-{g}--hf-{h}']=(variant,gate,hf)
SUPPORTED = MODELS + tuple(STAGED) + tuple(JOINT)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def require(ok, why):
    if not ok:
        raise ValueError(why)

def load_module(name, path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def verify_device(device, sess=None, torch=None):
    if device == 'cpu':
        return 'CPU: ' + platform.machine()
    if sess is not None:
        require(any(v.device_type == 'GPU' for v in sess.list_devices()), 'TensorFlow GPU unavailable')
    if torch is not None:
        require(torch.cuda.is_available(), 'PyTorch GPU unavailable')
    line = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,driver_version', '--format=csv,noheader'],
                                   text=True).strip()
    require(len(line.splitlines()) == 1 and 'A100' in line, 'Use a dedicated A100 runtime with exactly one physical GPU: ' + line)
    return line

def tf_size(variables):
    return [(math.prod(v.shape.as_list()),v.dtype.size) for v in variables]

def torch_size(module):
    return [(p.numel(),p.element_size()) for p in module.parameters()]

def parameters(active,trained):
    total=sum(n for n,_ in active)
    trainable=sum(n for n,_ in trained)
    require(0<=trainable<=total,'Parameter accounting mismatch')
    return dict(total_parameters=total,trainable_parameters=trainable,
                weight_parameters_mb=sum(n*b for n,b in active)/1_000_000)

def baseline(name, spec, device):
    import numpy as np
    root = CODE / name
    sys.path.insert(0, str(root))
    from standalone_train import tensorflow
    tf = tensorflow()
    w = Path(spec['weights'])
    done = read(w / 'complete.json')
    proto = done['protocol']
    if name == 'RetinexNet':
        from standalone_train import verified_model,local_checkpoint
        wf = load_module('bench_workflow', root/'protocol_workflow.py')
        require(proto['channels']==1 and proto['workflow_sha256']==digest(root/'protocol_workflow.py')
                and proto['upstream']==wf.UPSTREAM_REV and proto.get('source_blob')==wf.UPSTREAM_BLOB,
                'Baseline checkpoint provenance differs')
        m,sess = wf.graph_model(verified_model(),1,proto['seed'],tf)
    else:
        from standalone_train import graph_model
        require(digest(root/'model.py')=='5849d65cb5b292e625798fff99b66fe18dcbfa6124a3d502437f8062e1f7fd46'
                and digest(root/'utils.py')=='5b1aefa788ad89da32aaa493f821dad7123dda48a506014a1a2cbc8dcd4b1738',
                'Canonical annotated 3C model or utility differs')
        wf = load_module('bench_workflow',root/'workflow.py')
        require(digest(root/'workflow.py')=='d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890'
                and proto['channels']==3 and proto['workflow_sha256']==digest(root/'workflow.py')
                and proto['upstream']==wf.UPSTREAM_REV,'3C checkpoint provenance differs')
        if 'model_sha256' in proto:
            require(proto['model_sha256']==digest(root/'model.py') and proto['utils_sha256']==digest(root/'utils.py'),'3C source differs')
        m,sess=graph_model(proto['seed'],tf)
        def local_checkpoint(tf, folder):
            state=tf.train.get_checkpoint_state(str(folder))
            require(state and state.model_checkpoint_path,'Missing checkpoint '+str(folder))
            cp=folder/Path(state.model_checkpoint_path).name
            require(Path(str(cp)+'.index').is_file() and list(folder.glob(cp.name+'.data-*')),'Incomplete checkpoint '+str(cp))
            return str(cp)
    def run(x):
        # Fetch only enhanced image, as production inference does; prerequisite ops remain.
        return np.clip(sess.run(m.output_S,{m.input_low:x[None]})[0],0,1)
    try:
        d=verify_device(device,sess=sess)
        hashes={}
        for phase,saver in [('Decom',m.saver_Decom),('Relight',m.saver_Relight)]:
            prefix=local_checkpoint(tf,w/phase)
            require(Path(prefix).name==Path(done[phase.lower()]).name,'Checkpoint metadata and completion differ')
            saver.restore(sess,prefix)
            for f in sorted(Path(prefix).parent.glob(Path(prefix).name+'.*')):
                hashes[phase+'/'+f.name]=digest(f)
        size=tf_size(m.var_Decom)+tf_size(m.var_Relight)
        return run,sess.close,d,hashes,{'tensorflow':tf.__version__},parameters(size,size)
    except BaseException:
        sess.close()
        raise

def refinement(name,spec,device):
    import torch
    root=CODE/name
    wrap=load_module('bench_refinement_wrapper',root/'standalone.py')
    workflow,upstream=wrap.prepare()
    w=wrap.module('bench_refinement_core',workflow)
    weights,frozen=Path(spec['weights']),Path(spec['frozen'])
    done=read(weights/'complete.json');proto=done['protocol']
    require(done['mode']=='wiener-hf' and done['best_sha']==digest(weights/'best.pt'),'Refinement checkpoint hash differs')
    ident=w.checkpoint_identity(frozen,proto['frozen']['protocol']['train'])
    def identity_bytes(x):
        return {'protocol':x['protocol'],'files':{k:v['hashes'] for k,v in x['files'].items()}}
    require(identity_bytes(ident)==identity_bytes(proto['frozen']) and proto['source_sha']==digest(workflow)
            and proto['guide_sha']==digest(workflow.with_name('wiener_residual.py')), 'Refinement source/frozen provenance differs')
    options=SimpleNamespace(device=device,inputs=proto['selected_inputs'],pool=proto['pool'],
                            window=proto['window'],strength=proto['strength'])
    model=w.ResidualRefiner(proto['width'],aux_channels=18).to(device)
    state=torch.load(weights/'best.pt',map_location='cpu',weights_only=True)
    require(state['protocol']==proto and state['mode']=='wiener-hf','Stored protocol differs')
    model.load_state_dict(state['model'],strict=True);model.eval()
    base=w.Frozen(ident,upstream,proto['seed'])
    try:
        d=verify_device(device,sess=base.session,torch=torch)
        def run(x):
            with torch.no_grad():
                low,b,hf,*_=w.make_inputs(x[None],base,options,'wiener-hf')
                z,_=model(low,b,hf)
                if device=='cuda':torch.cuda.synchronize()
                return w.as_array(z)[0]
        hashes={'Refinement/best.pt':done['best_sha'],**{p+'/'+f:h for p,o in ident['files'].items() for f,h in o['hashes'].items()}}
        import tensorflow as tf
        trained=torch_size(model)
        size=tf_size(base.m.var_Decom)+tf_size(base.m.var_Relight)+trained
        return run,base.close,d,hashes,{'tensorflow':tf.__version__,'torch':torch.__version__},parameters(size,trained)
    except BaseException:
        base.close()
        raise

def tapetum(spec,device):
    import torch
    root=CODE/'RetinexTapetum'
    w=load_module('bench_tapetum_workflow',root/'workflow.py')
    weights=Path(spec['weights'])
    done=read(weights/'complete.json');proto=done['protocol']
    require(proto['architecture']==w.RetinexTapetum.ARCHITECTURE and proto['sources']==w.sources()
            and digest(weights/'best.pt')==done['best_sha'],'Integrated Tapetum source/checkpoint differs')
    state=torch.load(weights/'best.pt',map_location=device,weights_only=True)
    require(state['protocol']==proto,'Tapetum stored protocol differs')
    model=w.RetinexTapetum(base=proto['base'],lambda_max=proto['lambda_max']).to(device)
    model.load_state_dict(state['model'],strict=True);model.eval()
    d=verify_device(device,torch=torch)
    def run(x):
        with torch.no_grad():
            z=model(w.tensor(x[None],device))['enhanced']
            if device=='cuda':torch.cuda.synchronize()
            return w.array(z)[0]
    size=torch_size(model)
    return run,lambda:None,d,{'best.pt':done['best_sha']},{'torch':torch.__version__},parameters(size,size)

def staged(name,spec,device):
    """Restore fresh-stage checkpoints only; execute frozen DecomNet -> Tapetum -> optional fresh refiner."""
    import torch
    root=CODE/'RetinexNet-3C-Refinement-Tapetum'
    cur=load_module('bench_staged_current',root/'current.py')
    cur.verify_sources();cur.fixed.verify_current()
    s,w,_=cur.fixed.runtime()
    mode,stage=STAGED[name]
    tap_folder=Path(spec['tapetum'])
    frozen_folder=Path(spec['frozen'])
    tap=read(tap_folder/'complete.json')['protocol']
    identity=w.checkpoint_identity(frozen_folder,tap['native']['protocol']['train'])
    require(cur.fixed.identity_bytes(identity)==tap['native'],'Staged frozen checkpoint provenance differs')
    train,val=tap['train'],tap['validation']
    require(not set(train)&set(val) and {**train,**val}==identity['protocol']['train'],
            'Staged split does not match frozen train set')
    require(tap['architecture']==cur.ARCH and tap['mode']==mode and tap['stage']=='tapetum'
            and tap['source']==cur.source_receipt(),'Wrong Tapetum stage, mode, architecture or source')
    # Stage 1 has no active residual head. Its unused constructor settings do not change
    # the two restored branch networks; use current defaults only for the unused object.
    options=dict(width=32,selected_inputs=list(w.INPUT_OPTIONS),input_channels=22,pool=15,window=3,strength=1.)
    ref=None
    if stage=='refinement':
        ref_folder=Path(spec['refinement'])
        require(ref_folder.resolve()!=tap_folder.resolve(),'Tapetum and refinement paths must differ')
        ref=read(ref_folder/'complete.json')['protocol']
        common=('architecture','mode','native','train','validation','crop','batch','seed','width',
                'lambda_max','source','training_cache')
        require(ref['stage']=='refinement' and all(ref[k]==tap[k] for k in common),
                'Staged refinement does not match the corresponding Tapetum')
        options=ref['refiner']
        require(options['selected_inputs']==list(w.INPUT_OPTIONS) and options['input_channels']==22,
                'Expected current full Wiener inputs')
    model=cur.fixed.make_positive(s,w,options,mode,device,tap['seed'],tap['width'],tap['lambda_max'])
    tap_sha=cur.load_best(model,'tapetum',tap,tap_folder)
    hashes={'tapetum/best.pt':tap_sha,
            **{p+'/'+f:h for p,o in identity['files'].items() for f,h in o['hashes'].items()}}
    if ref:
        require(ref['tapetum_sha']==tap_sha,'Refinement was trained with a different Tapetum checkpoint')
        model.refine=w.ResidualRefiner(options['width'],aux_channels=18).to(device)
        hashes['refinement/best.pt']=cur.load_best(model,'refinement',ref,ref_folder)
    cur.stage_config(model,s,mode,stage,False)
    model.eval()
    native=cur.fixed.FrozenDecom(w,identity,tap['seed'])
    try:
        d=verify_device(device,sess=native.session,torch=torch)
        def run(x):
            with torch.no_grad():
                r,l=native.decom(x[None])
                xx,rr,ll=[w.as_tensor(z,device) for z in (x[None],r,l)]
                out=cur.predict(model,s,mode,stage,xx,rr,ll)['enhanced']
                if device=='cuda':torch.cuda.synchronize()
                return w.as_array(out)[0]
        import tensorflow as tf
        tap_size=[item for child,enabled in zip((model.rgb,model.spatial),s.CASES[mode][:2])
                  if enabled for item in torch_size(child)]
        ref_size=torch_size(model.refine) if ref else []
        active=tf_size(native.m.var_Decom)+tap_size+ref_size
        return run,native.close,d,hashes,{'tensorflow':tf.__version__,'torch':torch.__version__},parameters(active,ref_size if ref else tap_size)
    except BaseException:
        native.close()
        raise

def joint(name,spec,device):
    """Exact canonical joint model with checkpoint's applicable nested switches."""
    import torch
    root=CODE/'JointAblation'
    w=load_module('bench_joint_workflow',root/'workflow.py')
    variant,gate,hf=JOINT[name]
    require(w.SWITCHES==JOINT_SWITCHES,'Joint variant registry differs from verified source')
    weights=Path(spec['weights'])
    done=read(weights/'complete.json');proto=done['protocol']
    require(proto['architecture']==w.JointAblation.ARCHITECTURE and proto['sources']==w.sources()
            and digest(weights/'best.pt')==done['best_sha'],'Joint source/checkpoint differs')
    require(proto['variant']==variant and proto['switches']==dict(zip(('rgb','spatial','refinement','relight'),w.SWITCHES[variant])),
            'Joint checkpoint variant/switches differ')
    require(type(proto.get('high_frequency')) is bool and type(proto.get('darkness_gate')) is bool
            and proto['high_frequency']==hf and proto['darkness_gate']==gate
            and proto['high_frequency_applicable']==w.SWITCHES[variant][2]
            and proto['darkness_gate_applicable']==w.SWITCHES[variant][1],
            'Joint nested switches differ (inactive switches must be canonical)')
    require(proto['weights']==w.variant_weights(variant),'Joint loss weights differ')
    state=torch.load(weights/'best.pt',map_location=device,weights_only=True)
    require(state['protocol']==proto,'Joint stored protocol differs')
    model=w.JointAblation(variant,base=proto['base'],lambda_max=proto['lambda_max'],
                          high_frequency=hf,darkness_gate=gate).to(device)
    model.load_state_dict(state['model'],strict=True);model.eval()
    d=verify_device(device,torch=torch)
    def run(x):
        with torch.no_grad():
            z=model(w.tensor(x[None],device))['enhanced']
            if device=='cuda':torch.cuda.synchronize()
            return w.array(z)[0]
    size=torch_size(model)
    return run,lambda:None,d,{'best.pt':done['best_sha']},{'torch':torch.__version__},parameters(size,size)

def images(folder,width,height):
    import numpy as np
    from PIL import Image
    folder=Path(folder)
    if (folder/'Test'/'Low').is_dir():folder=folder/'Test'/'Low'
    elif (folder/'Low').is_dir():folder=folder/'Low'
    files=[p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp','.tif','.tiff')]
    require(files,'No test images')
    require(len({p.stem.casefold() for p in files})==len(files),'Duplicate images')
    rows=[]
    for p in files:
        with Image.open(p) as img:
            x=np.asarray(img.convert('RGB').resize((width,height),Image.Resampling.BILINEAR),dtype=np.float32)/255.
        rows.append((p.name,digest(p),x))
    return rows

def worker(name,spec,args):
    import numpy as np
    items=images(args.images,args.width,args.height)
    if name in MODELS[:2]:
        run,close,d,hashes,versions,params=baseline(name,spec,args.device)
    elif name in MODELS[2:4]:
        run,close,d,hashes,versions,params=refinement(name,spec,args.device)
    elif name=='RetinexTapetum':
        run,close,d,hashes,versions,params=tapetum(spec,args.device)
    elif name in STAGED:
        run,close,d,hashes,versions,params=staged(name,spec,args.device)
    elif name in JOINT:
        run,close,d,hashes,versions,params=joint(name,spec,args.device)
    else:
        raise ValueError('Unsupported model: '+name)
    try:
        for i in range(args.warmup):
            run(items[i%len(items)][2])
        rows=[]
        for rep in range(args.repeats):
            for image,sha,x in items:
                start=time.perf_counter_ns()
                y=run(x)
                ms=(time.perf_counter_ns()-start)/1e6
                require(y.shape==x.shape and np.isfinite(y).all(),'Inference output invalid')
                rows.append({'model':name,'image':image,'image_sha256':sha,'repeat':rep+1,'latency_ms':ms})
        timings=[row['latency_ms'] for row in rows]
        mean=statistics.mean(timings);med=statistics.median(timings)
        return {'summary':dict(model=name,device=d,width=args.width,height=args.height,batch_size=1,
                               warmups=args.warmup,repeats=args.repeats,images=len(items),samples=len(rows),
                               mean_ms=mean,median_ms=med,mean_fps=1000/mean,median_fps=1000/med,**params),
                'rows':rows,'checkpoints':hashes,'versions':versions}
    finally:
        close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True,help='JSON object: model name -> explicit weights/frozen or staged tapetum/frozen/refinement paths')
    p.add_argument('--images',type=Path,required=True,help='Dataset root, Test/Low or low-light image directory')
    p.add_argument('--output',type=Path,required=True,help='New benchmark-only directory (must not exist)')
    p.add_argument('--width',type=int,default=256);p.add_argument('--height',type=int,default=256)
    p.add_argument('--warmup',type=int,default=10);p.add_argument('--repeats',type=int,default=10)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda',help='CPU is smoke only; A100 otherwise required')
    p.add_argument('--worker',choices=SUPPORTED,help=argparse.SUPPRESS)
    a=p.parse_args()
    require(min(a.width,a.height)>=16 and a.warmup>=2 and a.repeats>=2,'Use >=16px and >=2 warmups/repetitions')
    config=read(a.config)
    require(config and all(k in SUPPORTED for k in config),'Unknown/empty model config')
    if a.device=='cpu':
        os.environ['CUDA_VISIBLE_DEVICES']=''
    if a.worker:
        result=worker(a.worker,config[a.worker],a)
        print('RESULT_JSON='+json.dumps(result,allow_nan=False))
        return
    require(not a.output.exists(),'Existing output protected: '+str(a.output))
    for model,spec in config.items():
        fields=('tapetum','frozen')+('refinement',) * (STAGED[model][1]=='refinement') if model in STAGED else ('weights',)+('frozen',)*(model in MODELS[2:4])
        require(set(spec)==set(fields),'Expected explicit paths '+str(fields)+' for '+model)
        require(all(Path(spec[k]).is_dir() for k in fields),'Missing weights: '+model)
        target=a.output.resolve()
        for source in [a.images,*[Path(spec[k]) for k in fields]]:
            require(target!=source.resolve() and source.resolve() not in target.parents,
                    'Speed output must be separate from data/model directories')
    results=[]
    for model in config:
        print('Benchmarking '+model,flush=True)
        child=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--config',str(a.config),
            '--images',str(a.images),'--output',str(a.output),'--width',str(a.width),'--height',str(a.height),
            '--warmup',str(a.warmup),'--repeats',str(a.repeats),'--device',a.device,'--worker',model],
            check=True,stdout=subprocess.PIPE,text=True)
        lines=[l for l in child.stdout.splitlines() if l.startswith('RESULT_JSON=')]
        require(len(lines)==1,'Missing workload report for '+model)
        results.append(json.loads(lines[0].split('=',1)[1]))
    by_name={r['summary']['model']:r for r in results}
    staged_results=[r for name,r in by_name.items() if name in STAGED]
    if staged_results:
        native_hashes=lambda r:{k:v for k,v in r['checkpoints'].items() if k.startswith(('Decom/','Relight/'))}
        require(all(native_hashes(r)==native_hashes(staged_results[0]) for r in staged_results),
                'Staged variants must use the same frozen native 3C checkpoint')
        for name,(mode,stage) in STAGED.items():
            if stage!='refinement' or name not in by_name:continue
            tap_name=name.removesuffix('-Refinement')
            if tap_name in by_name:
                require(by_name[tap_name]['checkpoints']['tapetum/best.pt']==by_name[name]['checkpoints']['tapetum/best.pt'],
                        'Comparison must use matching Tapetum/refinement weights: '+name)
    require(len({r['summary']['device'] for r in results})==1,'GPU/device differs between models')
    require(all([(x['image'],x['image_sha256'],x['repeat']) for x in r['rows']]==[(x['image'],x['image_sha256'],x['repeat']) for x in results[0]['rows']] for r in results),'Input set differs')
    a.output.mkdir(parents=True,exist_ok=False)
    for name,rows in [('speed_summary.csv',[r['summary'] for r in results]),('speed_per_image.csv',[row for r in results for row in r['rows']])]:
        with (a.output/name).open('x') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (a.output/'speed_protocol.json').write_text(json.dumps({'purpose':'CPU smoke' if a.device=='cpu' else 'A100 latency/FPS',
        'timing':'RGB float32 host image to clipped host output; necessary preprocess/Wiener/model/transfers included; file IO, resize, metrics, model loading excluded',
        'worker_policy':'One fresh subprocess per model; no training; batch 1',
        'parameter_convention':'Total = active inference model learned tensors including frozen networks; trainable = parameters updated in corresponding training stage (not eval mode); weight_parameters_mb = logical active parameter tensor bytes / 1e6, excludes buffers/optimizer/file overhead',
        'source_sha256':digest(Path(__file__)),'results':results},indent=2,allow_nan=False))
    print('Saved '+str(a.output),flush=True)

if __name__=='__main__':
    main()
