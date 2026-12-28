"""Section 6: controlled joint ablations and independent standard evaluation."""
# START — Changed by Murat Delen
import argparse,csv,hashlib,json,math,random,shutil,statistics,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from model import JointAblation,VARIANTS,SWITCHES
from objective import objective,variant_weights
import evaluate_metrics as ev

HERE=Path(__file__).resolve().parent
MODEL='JointAblation'
FULL=('psnr','ssim','lpips')
BLIND=('niqe','brisque','pi','loe')
NOISE=('reflectance-noise','illumination-noise','relit-noise','enhanced-noise')
OPTIONS=FULL+BLIND+NOISE+('visual',)
EVAL_PIN='c7cdef4a1ab0e470a675980b31d868dcb7a24aa6'
SOURCE_FILES=('model.py','joint_reference.py','joint_losses.py','objective.py','losses.py','config.py','workflow.py','evaluate_metrics.py')
def sha(p): return ev.sha(p)
def atomic_json(p,x):
    t=p.with_suffix('.partial');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)
def atomic_pt(p,x):
    t=p.with_suffix('.partial');torch.save(x,t);t.replace(p)
def index(p):
    out={}
    for f in sorted(p.iterdir()):
        if f.is_file() and f.suffix.lower() in ev.IMAGE_EXTENSIONS:
            k=f.stem.casefold()
            if k in out:raise ValueError('Duplicate image '+k)
            out[k]=f
    if not out:raise ValueError('Empty image directory '+str(p))
    return out
def pairs(root,split):
    a,b=index(root/split/'Low'),index(root/split/'Normal')
    if a.keys()!=b.keys():raise ValueError('Low/Normal pairs differ')
    return [(k,a[k],b[k]) for k in a]
def fingerprint(items):return {k:[sha(p),sha(q) if q else None] for k,p,q in items}
def load(p):
    with Image.open(p) as im:return np.asarray(im.convert('RGB'),dtype=np.float32)/255.
def pair_read(p,q):
    x,y=load(p),load(q)
    if x.shape!=y.shape:raise ValueError('Image shapes differ')
    return x,y
def tensor(x,device):
    x=np.ascontiguousarray(x)
    try:t=torch.as_tensor(x,device=device,dtype=torch.float32)
    except RuntimeError as e:
        if 'numpy' not in str(e).lower():raise
        t=torch.tensor(x.tolist(),device=device,dtype=torch.float32)
    return t.permute(0,3,1,2)
def array(x):
    x=x.detach().cpu().permute(0,2,3,1)
    try:return x.numpy()
    except RuntimeError as e:
        if 'numpy' not in str(e).lower():raise
        return np.asarray(x.tolist(),dtype=np.float32)
def batch(items,batch_size,crop,seed,epoch,device):
    rng=random.Random(seed+epoch);ids=list(range(len(items)));rng.shuffle(ids)
    for start in range(0,len(ids),batch_size):
        rows=[]
        for i in ids[start:start+batch_size]:
            _,p,q=items[i];x,y=pair_read(p,q);h,w=x.shape[:2]
            if min(h,w)<crop:raise ValueError('Crop exceeds image: '+str(p))
            u,v=rng.randrange(h-crop+1),rng.randrange(w-crop+1);m=rng.randrange(8)
            def aug(z):
                z=np.rot90(z[u:u+crop,v:v+crop],m//2)
                return np.flipud(z) if m%2 else z
            rows.append((aug(x),aug(y)))
        yield [tensor(np.stack(z),device) for z in zip(*rows)]
def center(p,q,crop,device):
    x,y=pair_read(p,q);h,w=x.shape[:2];n=min(crop,h,w);i=(h-n)//2;j=(w-n)//2
    return tensor(x[i:i+n,j:j+n][None],device),tensor(y[i:i+n,j:j+n][None],device)

def export_pngs(folder,out,x,y,intermediate,lambda_max):
    folder.mkdir(parents=True,exist_ok=True)
    values={'Input':array(x)[0],'Enhanced':array(out['enhanced'])[0]}
    if y is not None:values['Normal']=array(y)[0]
    if intermediate:
        mapping={'Reflectance':'reflectance_low','Illumination':'illumination_low','RelitIllumination':'illumination_t',
          'Base':'base_enhanced','RGBAttentionMap':'tapetum_attention','DarknessGatedSpatialAmplificationMap':'lambda_map',
          'DarknessPrior':'dark_prior','CleanReflectance':'clean_reflectance','CleanIllumination':'clean_illumination',
          'WienerHighFrequency':'frequency_high','Residual':'residual'}
        for name,key in mapping.items():
            if key not in out:continue
            v=array(out[key])[0]
            if name=='DarknessGatedSpatialAmplificationMap':v=v/lambda_max
            elif name=='WienerHighFrequency':v=.5+v/2
            elif name=='Residual':v=.5+v/(2*.08)
            values[name]=v
    for name,v in values.items():
        if not np.isfinite(v).all():raise ValueError('Nonfinite image '+name)
        z=(np.clip(v,0,1)*255).astype(np.uint8)
        Image.fromarray(z[...,0] if z.shape[-1]==1 else z).save(folder/(name+'.png'))
    return list(values)

def stamp():return time.strftime('%Y%m%d-%H%M%S')+f'-{time.time_ns()%1000000000:09d}'
def promote(stage,dest,backup):
    if not (stage/'complete.json').is_file():raise ValueError('Incomplete stage')
    dest.parent.mkdir(parents=True,exist_ok=True)
    old=dest.with_name(dest.name+('-backup-' if backup else '-rollback-')+stamp())
    if dest.is_symlink() or stage.is_symlink():raise ValueError('Symlink paths prohibited')
    if dest.exists():dest.rename(old)
    try:stage.rename(dest)
    except BaseException:
        if old.exists():old.rename(dest)
        raise
    if old.exists() and not backup:shutil.rmtree(old)

def sources():return {n:sha(HERE/n) for n in SOURCE_FILES}
def train(dataset,out,variant,epochs=100,batch_size=16,crop=96,seed=42,lr=.0001,base=64,lambda_max=1.35,
          resume=True,overwrite=False,backup=True,png=False,device='cuda',high_frequency=True,darkness_gate=True):
    if min(epochs,batch_size,base)<1 or crop<16 or not 0<lr or not 0<lambda_max:raise ValueError('Invalid settings')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU required')
    items=pairs(dataset,'Train');ids=list(items);random.Random(seed).shuffle(ids)
    n=max(1,round(len(ids)*.1));tr,va=ids[n:],ids[:n]
    if not tr:raise ValueError('Need at least two Train pairs')
    protocol=dict(architecture=JointAblation.ARCHITECTURE,variant=variant,high_frequency=high_frequency,high_frequency_applicable=SWITCHES[variant][2],darkness_gate=darkness_gate,darkness_gate_applicable=SWITCHES[variant][1],switches=dict(zip(('rgb','spatial','refinement','relight'),SWITCHES[variant])),train=fingerprint(tr),validation=fingerprint(va),epochs=epochs,
          batch=batch_size,crop=crop,seed=seed,lr=lr,base=base,lambda_max=lambda_max,weights=variant_weights(variant),sources=sources(),
          optimizer='Adam; one joint loss and optimizer',dataset=dataset.name)
    if out.exists() and not overwrite:
        if (out/'complete.json').is_file():raise FileExistsError('Completed checkpoint preserved; choose overwrite')
        if not resume:raise FileExistsError('Existing checkpoint preserved; choose resume or overwrite')
    stage=out.parent/('.pending-joint-'+stamp());out.parent.mkdir(parents=True,exist_ok=True)
    if resume and not overwrite:
        for p in sorted(out.parent.glob('.pending-joint-*'),reverse=True):
            if (p/'protocol.json').is_file() and (p/'last.pt').is_file() and json.loads((p/'protocol.json').read_text())==protocol:
                stage=p;break
        if stage.exists()==False and (out/'last.pt').is_file():
            if json.loads((out/'protocol.json').read_text())!=protocol:raise ValueError('Resume protocol differs')
            shutil.copytree(out,stage)
    stage.mkdir(exist_ok=True);atomic_json(stage/'protocol.json',protocol)
    torch.manual_seed(seed)
    model=JointAblation(variant,base=base,lambda_max=lambda_max,high_frequency=high_frequency,darkness_gate=darkness_gate).to(device);opt=torch.optim.Adam(model.parameters(),lr=lr)
    first=0;best=float('inf');history=[]
    if (stage/'last.pt').is_file():
        state=torch.load(stage/'last.pt',map_location=device,weights_only=True)
        if state['protocol']!=protocol:raise ValueError('Resume protocol mismatch')
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);first=state['epoch'];history=state['history'];best=state['best']
    for epoch in range(first,epochs):
        model.train();scores=[];groups={}
        for x,y in batch(tr,batch_size,crop,seed,epoch,device):
            opt.zero_grad(set_to_none=True);v=model(x,y);loss,terms=objective(v,x,y,variant);loss.backward()
            if epoch==first and not scores:
                for name,module in model.named_children():
                    if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in module.parameters()):
                        raise RuntimeError('No usable gradient in active block '+name)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            scores.append(float(loss.detach()))
            for k,z in terms.items():groups.setdefault(k,[]).append(z)
        model.eval();vals=[]
        with torch.no_grad():
            for k,p,q in va:
                x,y=center(p,q,crop,device);v=model(x,y);loss,_=objective(v,x,y,variant);vals.append(float(loss))
            if png:
                k,p,q=va[0];x,y=center(p,q,crop,device);v=model(x,y)
                target=stage/'TrainingVisuals'/f'epoch-{epoch+1:04d}'/k
                names=export_pngs(target,v,x,y,True,lambda_max)
                ev.montage(target/'Preview.png',[(n,target/(n+'.png')) for n in names])
                print('PNG_PREVIEW:'+str(target/'Preview.png'),flush=True)
        val=statistics.mean(vals);history.append(dict(epoch=epoch+1,train=statistics.mean(scores),validation=val,
                                                  losses={k:statistics.mean(v) for k,v in groups.items()}))
        improved=val<best;best=min(best,val)
        state=dict(protocol=protocol,epoch=epoch+1,model=model.state_dict(),optimizer=opt.state_dict(),history=history,best=best)
        if improved:atomic_pt(stage/'best.pt',state)
        atomic_pt(stage/'last.pt',state)
        print(f'Epoch {epoch+1}/{epochs} | loss {history[-1]["train"]:.6f} | val {val:.6f}',flush=True)
    atomic_json(stage/'Hyperparameters.json',protocol);atomic_json(stage/'history.json',history)
    atomic_json(stage/'complete.json',dict(protocol=protocol,best_sha=sha(stage/'best.pt'),history=history))
    promote(stage,out,backup);print('Eğitim tamamlandı:',out,flush=True)

def flat_mask(x):
    from scipy.ndimage import gaussian_filter
    s=gaussian_filter(x.astype('float64'),sigma=(3,3,0))
    gy,gx=np.gradient(s,axis=(0,1));g=np.sqrt(np.mean(gx**2+gy**2,axis=2))/np.maximum(s.mean(axis=2),.05)
    e=np.ones(g.shape,bool);e[:7]=False;e[-7:]=False;e[:,:7]=False;e[:,-7:]=False
    if not e.any():raise ValueError('Noise needs >14px')
    return e&(g<=np.quantile(g[e],.2))
def noise(x,mask):
    from scipy.ndimage import uniform_filter
    y=x@np.array([.299,.587,.114],dtype=np.float32) if x.shape[-1]==3 else x[...,0]
    local=uniform_filter(y,15,mode='constant')
    return float(100*np.sqrt(np.mean(((y-local)/np.maximum(local,.05))[mask]**2)))
def test(dataset,weights,out,paired,metrics,png=True,overwrite=False,backup=True,device='cuda',variant=None,high_frequency=None,darkness_gate=None):
    if set(metrics)-set(OPTIONS):raise ValueError('Unknown metric')
    metrics=tuple(k for k in metrics if paired or k not in FULL)
    if not metrics:raise ValueError('Select metrics')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU required')
    if out.exists() and not overwrite:raise FileExistsError('Existing results preserved')
    done=json.loads((weights/'complete.json').read_text());proto=done['protocol']
    if proto['architecture']!=JointAblation.ARCHITECTURE or proto['sources']!=sources() or sha(weights/'best.pt')!=done['best_sha']:raise ValueError('Checkpoint or source differs')
    if variant is not None and variant!=proto['variant']:raise ValueError('Selected switches do not match checkpoint variant')
    if proto.get('switches')!=dict(zip(('rgb','spatial','refinement','relight'),SWITCHES[proto['variant']])):raise ValueError('Checkpoint switches are inconsistent')
    if high_frequency is not None and high_frequency!=proto['high_frequency']:raise ValueError('Selected high-frequency switch differs from checkpoint')
    if type(proto.get('high_frequency')) is not bool or proto.get('high_frequency_applicable')!=SWITCHES[proto['variant']][2]:raise ValueError('Checkpoint high-frequency settings are inconsistent')
    if darkness_gate is not None and darkness_gate!=proto['darkness_gate']:raise ValueError('Selected darkness gate differs from checkpoint')
    if type(proto.get('darkness_gate')) is not bool or proto.get('darkness_gate_applicable')!=SWITCHES[proto['variant']][1]:raise ValueError('Checkpoint darkness gate settings are inconsistent')
    state=torch.load(weights/'best.pt',map_location=device,weights_only=True)
    if state['protocol']!=proto:raise ValueError('Checkpoint protocol differs')
    m=JointAblation(proto['variant'],base=proto['base'],lambda_max=proto['lambda_max'],high_frequency=proto['high_frequency'],darkness_gate=proto['darkness_gate']).to(device)
    m.load_state_dict(state['model'],strict=True);m.eval()
    items=pairs(dataset,'Test') if paired else [(k,p,None) for k,p in index(dataset/'Test'/'Low' if (dataset/'Test'/'Low').is_dir() else dataset/'Low' if (dataset/'Low').is_dir() else dataset).items()]
    evm=ev.MetricEngine([k for k in metrics if k in FULL+BLIND],device)
    stage=out.parent/('.pending-test-'+stamp());stage.mkdir(parents=True)
    rows=[];receipts=[]
    with torch.no_grad():
        for i,(k,p,q) in enumerate(items,1):
            x=load(p);y=load(q) if q else None
            if y is not None and x.shape!=y.shape:raise ValueError('Pair shape differs')
            xx=tensor(x[None],device);yy=tensor(y[None],device) if q else None
            v=m(xx)
            dest=stage/'Images'/k;names=export_pngs(dest,v,xx,yy,png,proto['lambda_max'])
            row={'image':k,**evm.score(ev.rgb(dest/'Enhanced.png'),ev.rgb(dest/'Input.png'),ev.rgb(dest/'Normal.png') if q else None)}
            mask=flat_mask(x) if set(metrics)&set(NOISE) else None
            for key,src in zip(NOISE,('reflectance_low','illumination_low','illumination_t','enhanced')):
                if key in metrics:row[key]=noise(np.clip(array(v[src])[0],0,1),mask)
            rows.append(row);receipts.append(dict(image=k,low_sha256=sha(p),normal_sha256=sha(q) if q else None,enhanced_sha256=sha(dest/'Enhanced.png')))
            if 'visual' in metrics:
                (stage/'Visuals').mkdir(exist_ok=True);ev.montage(stage/'Visuals'/(k+'.png'),[(n,dest/(n+'.png')) for n in names])
            print(f'Test {i}/{len(items)}: {k}',flush=True)
    summary={'images':len(rows),**{k:statistics.mean(r[k] for r in rows) for k in rows[0] if k!='image'}}
    summary.update(parameters=sum(p.numel() for p in m.parameters() if p.requires_grad))
    for name,data in [('per_image.csv',rows),('summary.csv',[summary])]:
        with (stage/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    atomic_json(stage/'protocol.json',dict(source=proto['sources'],metric_source=EVAL_PIN,paired=paired,metrics=metrics,
        metric_convention='RGB 8-bit exports; noise relative luminance RMS proxy on common input mask; no target in inference',
        model_training=proto,checkpoint_hashes={'best.pt':done['best_sha']},test=receipts,intermediate_png=png,
        variant=proto['variant'],parameter_convention='Trainable parameters only; speed excluded'))
    atomic_json(stage/'Hyperparameters.json',proto);atomic_json(stage/'complete.json',summary)
    promote(stage,out,backup);print('Test tamamlandı:',out,flush=True)
# END — Changed by Murat Delen

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    t=sub.add_parser('train');t.add_argument('--variant',choices=VARIANTS,required=True); t.add_argument('--dataset',type=Path,required=True);t.add_argument('--output',type=Path,required=True)
    for name,default in [('epochs',100),('batch_size',16),('crop',96),('seed',42),('base',64),('lr',.0001),('lambda_max',1.35)]:
        t.add_argument('--'+name.replace('_','-'),type=type(default),default=default,dest=name)
    t.add_argument('--high-frequency',action=argparse.BooleanOptionalAction,default=True);t.add_argument('--darkness-gate',action=argparse.BooleanOptionalAction,default=True);t.add_argument('--resume',action='store_true');t.add_argument('--overwrite',action='store_true');t.add_argument('--backup',action='store_true')
    t.add_argument('--png',action='store_true');t.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    q=sub.add_parser('test');q.add_argument('--variant',choices=VARIANTS,required=True)
    for name in ('dataset','weights','output'):q.add_argument('--'+name,type=Path,required=True)
    q.add_argument('--high-frequency',action=argparse.BooleanOptionalAction,default=True);q.add_argument('--darkness-gate',action=argparse.BooleanOptionalAction,default=True);q.add_argument('--paired',action='store_true');q.add_argument('--metrics',nargs='+',choices=OPTIONS,required=True)
    q.add_argument('--png',action='store_true');q.add_argument('--overwrite',action='store_true');q.add_argument('--backup',action='store_true');q.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=vars(p.parse_args(argv));action=a.pop('action');a['out']=a.pop('output')
    (train if action=='train' else test)(**a)
if __name__=='__main__': main()
