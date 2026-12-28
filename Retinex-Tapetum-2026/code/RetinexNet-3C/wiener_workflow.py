"""6.2 residual enhancement with learned RGB correction, frozen full RetinexNet-3C."""
import argparse,csv,hashlib,importlib.util,json,math,os,random,time,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from wiener_residual import MODES,INPUT_OPTIONS,ResidualRefiner,guide

# START — Changed by Murat Delen: canonical source layout
CODE=Path(__file__).resolve().parent.parent
FULL=CODE/'RetinexNet-3C'/'workflow.py'
LOSS_DIR=CODE/'RetinexNet-3C-Refinement-Tapetum'/'Common'/'Reference'
sys.path.insert(0,str(LOSS_DIR))
# END — Changed by Murat Delen
from losses import charbonnier_loss,ssim_loss

def objective(pred,target,a):
    loss=pred.new_zeros(())
    if a.w_char:loss=loss+a.w_char*charbonnier_loss(pred,target)
    if a.w_ssim:loss=loss+a.w_ssim*ssim_loss(pred,target)
    return loss

spec=importlib.util.spec_from_file_location('retinex_full_native',FULL)
full=importlib.util.module_from_spec(spec);spec.loader.exec_module(full)

def atomic_json(p,x):
    full.write_json(p,x)

def as_tensor(x,device):
    # Copy to eliminate negative strides from rotations.
    x=np.ascontiguousarray(x)
    try:t=torch.as_tensor(x,dtype=torch.float32,device=device)
    except RuntimeError as ex:
        if 'numpy' not in str(ex).lower():raise
        t=torch.tensor(x.tolist(),dtype=torch.float32,device=device)
    return t.permute(0,3,1,2)
def as_array(x):
    x=x.detach().cpu().permute(0,2,3,1)
    try:return x.numpy()
    except RuntimeError as ex:
        if 'numpy' not in str(ex).lower():raise
        return np.asarray(x.tolist(),dtype=np.float32)

def checkpoint_identity(folder,train_fp):
    done=json.loads((folder/'complete.json').read_text())
    proto=done['protocol']
    fit=proto['train'];val=proto.get('validation',{})
    if set(fit)&set(val):raise ValueError('Overlapping frozen Train/validation identities')
    if proto['channels']!=3 or (fit!=train_fp and {**fit,**val}!=train_fp) or proto['workflow_sha256']!=full.sha(FULL) or proto['upstream']!=full.UPSTREAM_REV:
        raise ValueError('Frozen full 3C checkpoint or Train provenance mismatch')
    files={}
    for phase in ('Decom','Relight'):
        prefix=folder/phase/Path(done[phase.lower()]).name
        index=prefix.with_suffix('.index')
        shards=sorted(prefix.parent.glob(prefix.name+'.data-*'))
        if not index.is_file() or not shards:raise FileNotFoundError(prefix)
        files[phase]={'prefix':str(prefix),'hashes':{p.name:full.sha(p) for p in [index,*shards]}}
    return {'protocol':proto,'files':files}

class Frozen:
    def __init__(self,identity,upstream,seed):
        os.environ.setdefault('TF_USE_LEGACY_KERAS','1')
        import tensorflow.compat.v1 as tf
        tf.disable_v2_behavior()
        self.m,self.session=full.graph_model(full.upstream(upstream).read_bytes(),3,seed,tf)
        for phase,saver in [('Decom',self.m.saver_Decom),('Relight',self.m.saver_Relight)]:
            saver.restore(self.session,identity['files'][phase]['prefix'])
    def __call__(self,x):
        r,l,d,s=self.session.run([self.m.output_R_low,self.m.output_I_low,self.m.output_I_delta,self.m.output_S],{self.m.input_low:x})
        if not all(v.shape==x.shape and np.isfinite(v).all() for v in [r,l,d,s]):raise ValueError('Invalid frozen native 3C outputs')
        return r,l,np.clip(s,0,1),d
    def close(self):self.session.close()

def partitions(items,seed,ratio):
    if len(items)<2 or not 0<ratio<.5:raise ValueError('Invalid validation split')
    items=list(items);random.Random(42).shuffle(items);n=max(1,min(len(items)-1,round(len(items)*ratio)))
    return items[n:],items[:n]

def make_inputs(x,frozen,a,mode):
    native=frozen(x);r,l,base=native[:3]
    relit=native[3] if len(native)==4 else None
    sel=set(a.inputs) if getattr(a,'inputs',None) is not None else None
    if sel is None or sel & {'structure','clean-reflectance','clean-illumination'}:
        g=[guide(xx,rr,ll,mode,a.pool,a.window,a.strength) for xx,rr,ll in zip(x,r,l)]
    else:
        g=[dict(clean_reflectance=np.zeros_like(rr),clean_illumination=np.zeros_like(ll),
                clean_reconstruction=np.zeros_like(rr),raw_hf=np.zeros_like(rr[...,:1]),
                wiener_hf=np.zeros_like(rr[...,:1]),selected_hf=np.zeros_like(rr[...,:1])) for rr,ll in zip(r,l)]
    signal=np.stack([v['selected_hf'] for v in g])
    if getattr(a,'inputs',None) is None:aux=x
    else:
        sel=set(a.inputs)
        if 'relit' in sel and relit is None:raise ValueError('Relight output required')
        if 'structure' not in sel:
            signal=np.zeros_like(signal)
            for v in g:v['selected_hf']=np.zeros_like(v['selected_hf'])
        arrays=[x,r,l,relit if relit is not None else np.zeros_like(x),
                np.stack([v['clean_reflectance'] for v in g]),np.stack([v['clean_illumination'] for v in g])]
        aux=np.concatenate([v if k in sel else np.zeros_like(v) for k,v in zip(INPUT_OPTIONS[:6],arrays)],axis=-1)
    return as_tensor(aux,a.device),as_tensor(base,a.device),as_tensor(signal,a.device),r,l,base,g

def cfg(a,identity,tr,va):
    return dict(frozen=identity,train=full.fingerprint(tr),validation=full.fingerprint(va),seed=a.seed,
       crop=a.crop,batch=a.batch,epochs=a.epochs,lr=a.lr,width=a.width,pool=a.pool,window=a.window,
       strength=a.strength,loss={'target':'paired normal RGB','charbonnier':a.w_char,'ssim':a.w_ssim,'loss_sha':full.sha(LOSS_DIR/'losses.py')},source_sha=full.sha(Path(__file__)),
       guide_sha=full.sha(Path(__file__).with_name('wiener_residual.py')),input_channels=22 if getattr(a,'inputs',None) is not None else 7,selected_inputs=sorted(a.inputs) if getattr(a,'inputs',None) is not None else ['low','structure'])

def train(a,mode,frozen,protocol,tr,va):
    folder=a.model_dir/mode
    existing=folder.exists()
    if existing and json.loads((folder/'protocol.json').read_text())!=protocol:raise ValueError('Resume protocol mismatch')
    if existing and (folder/'complete.json').is_file():print(mode+' training already complete',flush=True);return folder
    folder.mkdir(parents=True,exist_ok=True)
    if not existing:atomic_json(folder/'protocol.json',protocol)
    random.seed(a.seed);torch.manual_seed(a.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(a.seed)
    model=ResidualRefiner(a.width,aux_channels=18 if getattr(a,'inputs',None) is not None else 3).to(a.device)
    opt=torch.optim.Adam(model.parameters(),lr=a.lr);best=float('inf');history=[]
    start_ep=0
    if existing and (folder/'last.pt').is_file():
        old=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        if (old['mode'],old['protocol'])!=(mode,protocol):raise ValueError('Resume checkpoint mismatch')
        model.load_state_dict(old['model']);opt.load_state_dict(old['optimizer']);start_ep=old['epoch'];history=old['history'];best=old['best']
        print(f'{mode} resume epoch {start_ep}',flush=True)
    for ep in range(start_ep,a.epochs):
        model.train();total=0.;steps=0;start=time.perf_counter()
        for j,(x,y) in enumerate(full.batches(tr,a.batch,a.crop,a.seed,ep),1):
            low,base,hf,*_=make_inputs(x,frozen,a,mode)
            result,_=model(low,base,hf);loss=objective(result,as_tensor(y,a.device),a)
            if not torch.isfinite(loss):raise ValueError('Nonfinite residual loss')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();total+=loss.item();steps+=1
            if j%20==0:print(f'{mode} epoch {ep+1}/{a.epochs} batch {j}',flush=True)
        if not steps:raise ValueError('Train split smaller than batch')
        model.eval();val=0.
        with torch.no_grad():
            for _,p,q in va:
                x,y=full.pair_read(p,q);h,w=x.shape[:2];n=min(a.crop,h,w);i=(h-n)//2;j=(w-n)//2
                x=x[None,i:i+n,j:j+n];y=y[None,i:i+n,j:j+n]
                low,base,hf,*_=make_inputs(x,frozen,a,mode);result,_=model(low,base,hf)
                val+=objective(result,as_tensor(y,a.device),a).item()
        val/=len(va)
        history.append(dict(epoch=ep+1,training_loss=total/steps,validation_loss=val,seconds=time.perf_counter()-start))
        atomic_json(folder/'history.json',history)
        improved=val<best
        if improved:best=val
        state={'mode':mode,'protocol':protocol,'model':model.state_dict(),'epoch':ep+1,'optimizer':opt.state_dict(),'history':history,'best':best}
        if improved:
            tmp=folder/'best.partial';torch.save(state,tmp);tmp.replace(folder/'best.pt')
        tmp=folder/'last.partial';torch.save(state,tmp);tmp.replace(folder/'last.pt')
        print(f'{mode} epoch {ep+1}/{a.epochs} loss={total/steps:.6f} val={val:.6f}',flush=True)
        preview_root=os.environ.get('RETINEX_TRAIN_VISUAL_ROOT','')
        if preview_root:
            try:
                with torch.no_grad():
                    key,p,q=va[0];x,y=full.pair_read(p,q);h,w=x.shape[:2];n=min(a.crop,h,w);i=(h-n)//2;j=(w-n)//2;x=x[None,i:i+n,j:j+n];y=y[None,i:i+n,j:j+n]
                    low,base,hf,r,l,b,g=make_inputs(x,frozen,a,mode);enh,delta=model(low,base,hf)
                    dest=Path(preview_root)/'Refinement'/f'epoch-{ep+1:04d}'/key;dest.mkdir(parents=True,exist_ok=True)
                    for name,v in {'Input':x[0],'Normal':y[0],'Reflectance':r[0],'Illumination':l[0],'Base':b[0],'Enhanced':as_array(enh)[0],'Residual':as_array(delta)[0]}.items():save_map(dest,name,v,name=='Residual')
            except Exception as exc:print('Eğitim haritası atlandı; checkpoint güvenli:',exc,flush=True)

    atomic_json(folder/'complete.json',{'mode':mode,'protocol':protocol,'best_sha':full.sha(folder/'best.pt'),'history':history})
    return folder

def save_map(folder,name,x,signed=False):
    np.save(folder/(name+'.npy'),np.asarray(x,dtype=np.float32))
    z=np.clip(.5+x*4 if signed else x,0,1)
    Image.fromarray((z[...,0]*255).astype(np.uint8) if z.shape[-1]==1 else (z*255).astype(np.uint8)).save(folder/(name+'.png'))

def evaluate(a,mode,frozen,protocol,items):
    source=a.model_dir/mode/'best.pt';state=torch.load(source,map_location='cpu',weights_only=True)
    if state['mode']!=mode or state['protocol']!=protocol:raise ValueError('Residual model protocol mismatch')
    m=ResidualRefiner(a.width,aux_channels=18 if getattr(a,'inputs',None) is not None else 3).to(a.device);m.load_state_dict(state['model']);m.eval()
    out=a.output/mode
    if out.exists():
        if (out/'complete.json').is_file():
            prior=json.loads((out/'complete.json').read_text())
            if (prior['protocol'],prior['metrics'],prior['test'],prior['checkpoint_sha'])==(protocol,list(a.metrics),full.fingerprint(items),full.sha(source)):return prior['means']
        raise FileExistsError(out)
    tmp=out.with_name(out.name+'.partial')
    if tmp.exists():tmp.rename(tmp.with_name(tmp.name+'-'+str(time.time_ns())))
    tmp.mkdir(parents=True)
    if 'ssim' in a.metrics:from skimage.metrics import structural_similarity
    if 'lpips' in a.metrics:
        import lpips
        perceptual=lpips.LPIPS(net='alex').to(a.device).eval()
    rows=[]
    with torch.no_grad():
        for k,p,q in items:
            x,y=full.pair_read(p,q)
            if 'performance' in a.metrics:
                frozen(x[None]);t0=time.perf_counter();frozen(x[None]);base_ms=1000*(time.perf_counter()-t0)
                warm=make_inputs(x[None],frozen,a,mode);m(*warm[:3])
                if a.device.startswith('cuda'):torch.cuda.synchronize()
            start=time.perf_counter()
            low,base,hf,r,l,b,g=make_inputs(x[None],frozen,a,mode)
            result,delta=m(low,base,hf)
            if a.device.startswith('cuda'):torch.cuda.synchronize()
            elapsed=1000*(time.perf_counter()-start)
            result,delta=as_array(result)[0],as_array(delta)[0]
            folder=tmp/k;folder.mkdir()
            for name,value in dict(input=x,normal=y,reflectance=r[0],illumination=l[0],enhanced_base=b[0],
                refined=result,residual=delta,**g[0]).items():save_map(folder,name,value,name in ('residual','raw_hf','wiener_hf','selected_hf'))
            for kind,v in [('base',b[0]),('refined',result)]:
                row={'image':k,'mode':mode,'output':kind}
                if 'psnr' in a.metrics:
                    mse=float(np.mean((v-y)**2));row['psnr_db']=None if mse==0 else -10*math.log10(mse)
                if 'ssim' in a.metrics:row['ssim']=float(structural_similarity(v,y,channel_axis=-1,data_range=1.))
                if 'lpips' in a.metrics:row['lpips']=float(perceptual(as_tensor(v[None],a.device)*2-1,as_tensor(y[None],a.device)*2-1).item())
                if 'noise' in a.metrics:row['noise_proxy_pct']=full.noise(v,full.flat_mask(x))
                if 'performance' in a.metrics:row['pipeline_ms']=elapsed if kind=='refined' else base_ms
                rows.append(row)
            print(f'{mode} test {k}',flush=True)
    with (tmp/'per_image.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    means=[]
    for kind in ('base','refined'):
        rs=[v for v in rows if v['output']==kind]
        means.append(dict(mode=mode,output=kind,images=len(rs),**{k:sum(vals)/len(vals) if vals else None
          for k in rows[0] if k not in ('image','mode','output') for vals in [[r[k] for r in rs if r[k] is not None]]}))
    atomic_json(tmp/'complete.json',{'protocol':protocol,'mode':mode,'test':full.fingerprint(items),'metrics':list(a.metrics),
        'residual_params':sum(p.numel() for p in m.parameters()),'means':means,'checkpoint_sha':full.sha(source)})
    tmp.rename(out)
    return means

def compare(a):
    results=[json.loads((a.output/m/'complete.json').read_text()) for m in a.modes]
    if any((r['protocol'],r['test'],r['metrics'])!=(results[0]['protocol'],results[0]['test'],results[0]['metrics']) for r in results):
        raise ValueError('Incomparable experiments')
    rows=[x for r in results for x in r['means']]
    with (a.output/'mean_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    gains=[];per=[]
    for r in results:
        mode=r['mode'];b,z=r['means']
        for metric in b:
            if metric in ('mode','output','images') or b[metric] is None or z[metric] is None:continue
            sign=1 if metric in ('psnr_db','ssim') else -1
            d=sign*(z[metric]-b[metric])
            gains.append(dict(mode=mode,metric=metric,base=b[metric],refined=z[metric],improvement=d,improvement_pct=100*d/b[metric] if b[metric] else None,n=b['images']))
        with (a.output/mode/'per_image.csv').open() as f:
            records=list(csv.DictReader(f))
        for b,z in zip(records[::2],records[1::2]):
            if b['image']!=z['image'] or b['output']!='base' or z['output']!='refined':raise ValueError('Unmatched rows')
            for metric in b:
                if metric in ('image','mode','output') or not b[metric] or not z[metric]:continue
                bv,zv=float(b[metric]),float(z[metric]);sign=1 if metric in ('psnr_db','ssim') else -1
                per.append(dict(mode=mode,image=b['image'],metric=metric,base=bv,refined=zv,improvement=sign*(zv-bv)))
        if 'performance' in r['metrics']:
            bms,zms=r['means'][0]['pipeline_ms'],r['means'][1]['pipeline_ms']
            gains.append(dict(mode=mode,metric='fps',base=1000/bms,refined=1000/zms,improvement=1000/zms-1000/bms,improvement_pct=100*(bms/zms-1),n=r['means'][0]['images']))
            gains.append(dict(mode=mode,metric='additional_residual_parameters',base=0,refined=r['residual_params'],improvement=-r['residual_params'],improvement_pct=None,n=r['means'][0]['images']))
        if 'visual' in r['metrics']:
            dest=a.output/'Visuals'/mode;dest.mkdir(parents=True,exist_ok=True)
            for key in r['test']:
                kinds=['input','reflectance','illumination','selected_hf','enhanced_base','refined','normal']
                ims=[Image.open(a.output/mode/key/(k+'.png')).convert('RGB') for k in kinds]
                # Two rows, large readable panels; normal on final row.
                w,h=ims[0].size;gap=8;head=24
                sheet=Image.new('RGB',(4*(w+gap)+gap,2*(h+head+gap)+gap),'white');draw=ImageDraw.Draw(sheet)
                labels=['Low','Reflectance','Illumination','Wiener HF','RetinexNet 3C','Refined','Normal']
                for i,im in enumerate(ims):
                    x=gap+(i%4)*(w+gap);y=gap+(i//4)*(h+head+gap)
                    draw.text((x,y),labels[i],fill='black');sheet.paste(im,(x,y+head))
                sheet.save(dest/(key+'.png'))
    for name,rs in [('mean_improvement.csv',gains),('per_image_improvement.csv',per)]:
        if rs:
            with (a.output/name).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    print(json.dumps(gains,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('dataset','frozen-model','upstream-cache','model-dir','output'):p.add_argument('--'+x,type=Path,required=True)
    p.add_argument('--modes',choices=MODES,nargs='+',default=['wiener-hf'])
    p.add_argument('--inputs',choices=INPUT_OPTIONS,nargs='*',default=['low','structure'])
    p.add_argument('--smoke',action='store_true')
    for x in ('train','test','compare'):p.add_argument('--'+x,action='store_true')
    for x,d in [('epochs',120),('batch',16),('crop',48),('width',32),('pool',15),('window',3),('seed',42)]:p.add_argument('--'+x,type=int,default=d)
    p.add_argument('--strength',type=float,default=1.);p.add_argument('--lr',type=float,default=.001);p.add_argument('--val-ratio',type=float,default=.1)
    p.add_argument('--w-char',type=float,default=1.0);p.add_argument('--w-ssim',type=float,default=.35)
    p.add_argument('--device',default='cuda');p.add_argument('--metrics',choices=['psnr','ssim','lpips','noise','performance','visual'],nargs='*',default=['psnr','ssim','lpips','noise'])
    a=p.parse_args()
    if not all(math.isfinite(v) and v>=0 for v in (a.w_char,a.w_ssim)) or a.w_char+a.w_ssim<=0:raise ValueError('Invalid loss weights')
    if not(a.train or a.test or a.compare or a.smoke) or len(set(a.modes))!=len(a.modes) or len(set(a.inputs))!=len(a.inputs):raise ValueError('Select unique modes and actions')
    if a.compare and not(a.train or a.test):compare(a);return
    tr=full.pairs(a.dataset,'Train');te=full.pairs(a.dataset,'Test');print(f'Paired dataset: train={len(tr)}, test={len(te)}; verifying source hashes',flush=True);train_fp=full.fingerprint(tr);test_fp=full.fingerprint(te)
    print('Dataset identity verified; restoring frozen 3C',flush=True)
    if {tuple(v) for v in train_fp.values()}&{tuple(v) for v in test_fp.values()}:raise ValueError('Train/Test overlap')
    identity=checkpoint_identity(a.frozen_model,train_fp);tr,va=partitions(tr,a.seed,a.val_ratio)
    if identity['protocol'].get('validation') and (identity['protocol']['train']!=full.fingerprint(tr) or identity['protocol']['validation']!=full.fingerprint(va)):raise ValueError('Frozen Base split differs from refinement split')
    protocol=cfg(a,identity,tr,va)
    frozen=Frozen(identity,a.upstream_cache,a.seed)
    try:
        if a.smoke:
            x,y=full.pair_read(tr[0][1],tr[0][2]);x=x[:a.crop,:a.crop][None];y=y[:a.crop,:a.crop][None]
            low,base,hf,*_=make_inputs(x,frozen,a,a.modes[0]);model=ResidualRefiner(a.width,18).to(a.device)
            z,_=model(low,base,hf);loss=objective(z,as_tensor(y,a.device),a);loss.backward()
            if not torch.isfinite(loss):raise ValueError('Nonfinite smoke loss')
            print('REAL CHECKPOINT SMOKE PASSED', 'input channels=',low.shape[1]+4,'loss=',float(loss.detach()),flush=True)
        for mode in a.modes:
            if a.train:train(a,mode,frozen,protocol,tr,va)
            if a.test:evaluate(a,mode,frozen,protocol,te)
    finally:frozen.close()
    if a.compare:compare(a)

if __name__=='__main__':main()
