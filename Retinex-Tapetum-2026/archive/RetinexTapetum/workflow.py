"""Joint RetinexTapetum training and independent standard evaluation."""
import argparse,csv,hashlib,json,math,random,shutil,statistics,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from model import RetinexTapetum,TapetumAttention
from joint_losses import joint_objective,WEIGHTS,LOSS_PROTOCOL
from losses import charbonnier_loss,ssim_loss
from config import JOINT_DEFAULTS,load_profile
import evaluate_metrics as ev
from inference_controls import switches,subset_name,ablation_result_path,infer,bypass_notes,MAP_NAMES

HERE=Path(__file__).resolve().parent
MODEL='RetinexTapetum'
FULL=('psnr','ssim','lpips')
BLIND=('niqe','brisque','pi','loe')
NOISE=('reflectance-noise','illumination-noise','relit-noise','enhanced-noise')
OPTIONS=FULL+BLIND+NOISE+('performance','visual')
EVAL_PIN='c7cdef4a1ab0e470a675980b31d868dcb7a24aa6'
SOURCE_FILES=('model.py','joint_losses.py','losses.py','config.py','config/config.py','workflow.py','evaluate_metrics.py')
# Explicit historical 25-channel training sources; accepted ONLY for inference.
# Resume remains the strict current architecture/loss/source protocol.
LEGACY_INFERENCE_SOURCES = [('ba204b9284a32ebb1c305c8f4aef59917b1861c2',
  'joint-rgb-tapetum-structure-v1',
  {'config.py': 'd34010da6628b7ca63e438cb0dbae9736770e2f72b71cf41e52055fe3adde79d',
   'evaluate_metrics.py': '63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae',
   'joint_losses.py': '0b770e3d88eb3e2c40d05d6f1c158d573d2402b7676e47439b5ae6542f76f4de',
   'losses.py': '50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6',
   'model.py': '343219529acd82db7f091465ee75d3ff9cdf11480a0a1c09ee55f30492009651',
   'workflow.py': '2b75df4eeb30f0c0b4c88564a5cc14f3861b31f2f731c84886d4b4e7ac74a4e5'}),
 ('bd6b946c9a0eccbfca94407d0f4adc7b0693abd7',
  'joint-rgb-tapetum-structure-chroma1-v2',
  {'config.py': 'd34010da6628b7ca63e438cb0dbae9736770e2f72b71cf41e52055fe3adde79d',
   'evaluate_metrics.py': '63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae',
   'joint_losses.py': '95b120e4e33b03cafb5f9b1321c22a9f856afa12b09a626d3c9460056ad0daf0',
   'losses.py': '50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6',
   'model.py': '343219529acd82db7f091465ee75d3ff9cdf11480a0a1c09ee55f30492009651',
   'workflow.py': '2b75df4eeb30f0c0b4c88564a5cc14f3861b31f2f731c84886d4b4e7ac74a4e5'}),
 ('3b78cc94c9b70dc0e6a92aff1583939190496c02',
  'joint-rgb-tapetum-structure-chroma1-v2',
  {'config.py': 'd34010da6628b7ca63e438cb0dbae9736770e2f72b71cf41e52055fe3adde79d',
   'evaluate_metrics.py': '63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae',
   'joint_losses.py': '95b120e4e33b03cafb5f9b1321c22a9f856afa12b09a626d3c9460056ad0daf0',
   'losses.py': '50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6',
   'model.py': '343219529acd82db7f091465ee75d3ff9cdf11480a0a1c09ee55f30492009651',
   'workflow.py': 'c28a18b86765e7f4a92ef7e8bc459ed050d8aa3d41dc0890bce5fffd833b08bb'})]
HF26_SOURCE={'model.py':'5cec59852a5e8f3499b26dfdab2e6dd52dafd4c1f2f54dc645776e639a77eabf',
 'joint_losses.py':'abf4f61b2ae97cfe972c05bdb098f9b5314106372e1607ee568e50fc916165a2',
 'losses.py':'50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6',
 'config.py':'d34010da6628b7ca63e438cb0dbae9736770e2f72b71cf41e52055fe3adde79d',
 'workflow.py':'27570d1118eef41888ac44f7edb4475890670eadac6ce53859b15fe186361683',
 'evaluate_metrics.py':'63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae'}
V7_SOURCE={'model.py':'a780c744dea3296b4fa4b22e4b1774075d859fe1c73a0cff89135e16b0c9822b',
 'joint_losses.py':'c62129e5aad4b7556ab19f04976eecce32580957950688576fb591e50df77903',
 'losses.py':'50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6',
 'config.py':'d34010da6628b7ca63e438cb0dbae9736770e2f72b71cf41e52055fe3adde79d',
 'workflow.py':'03241738d6bdc40ad1b2377412e18ee71bd499f52d7494476ae2d313e358d184',
 'evaluate_metrics.py':'63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae'}
STAGED_LOSS_PROTOCOL=LOSS_PROTOCOL+'-staged-v1'
STAGED_V1_SOURCE={'model.py':'1efc991765c8bc8eda4bd59ba0b8e2aa58e6881ef0a9c6ff02301df2423c58fa',
'joint_losses.py':'2fc43dce64477803524af10920598b6646175d51524b5b5b7b537f8a7b9d7083',
'losses.py':'50d810b5f99de0f3a0e44d15510b53e5c7e4eee9c337c938a65be24252bd6',
'config.py':'d34010da6628b7ca63e438cb0dbae9736770e2f72b71cf41e52055fe3adde79d',
'workflow.py':'af03f9a0f398229fd4d9854ca19096e03a5a8853006e0319c89bbbe9db237488',
'evaluate_metrics.py':'63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae'}
STAGED_V1_SOURCE['losses.py']='50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6'

def checkpoint_attention_hf(proto):
    """Return True for historical HF26; False for exact current and historical 25-channel sources."""
    if proto['architecture']==RetinexTapetum.ARCHITECTURE and ((proto.get('loss_protocol') in (LOSS_PROTOCOL,STAGED_LOSS_PROTOCOL) and proto['sources']==sources()) or (proto.get('loss_protocol')==LOSS_PROTOCOL and proto['sources']==V7_SOURCE) or (proto.get('loss_protocol') in (LOSS_PROTOCOL,STAGED_LOSS_PROTOCOL) and proto['sources']==STAGED_V1_SOURCE)):
        return False
    if proto['architecture']==RetinexTapetum.HF26_ARCHITECTURE and proto.get('loss_protocol')=='joint-rgb-tapetum-structure-chroma1-v2' and proto['sources']==HF26_SOURCE:
        return True
    if proto['architecture']==RetinexTapetum.LEGACY_ARCHITECTURE and any(proto.get('loss_protocol')==loss and proto['sources']==source for _,loss,source in LEGACY_INFERENCE_SOURCES):
        return False
    raise ValueError('Checkpoint architecture, loss protocol or source differs; use the exact historic training source.')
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
            context=TapetumAttention.global_features(tensor(x[None],'cpu'))
            rows.append((aug(x),aug(y),context))
        xy=[tensor(np.stack(z),device) for z in zip(*[(x,y) for x,y,_ in rows])]
        yield xy[0],xy[1],torch.cat([c for _,_,c in rows]).to(device)
def center(p,q,crop,device):
    x,y=pair_read(p,q);h,w=x.shape[:2];n=min(crop,h,w);i=(h-n)//2;j=(w-n)//2
    return tensor(x[i:i+n,j:j+n][None],device),tensor(y[i:i+n,j:j+n][None],device),TapetumAttention.global_features(tensor(x[None],'cpu')).to(device)

def export_pngs(folder,out,x,y,intermediate,map_selection=None,raw_intermediates=False):
    folder.mkdir(parents=True,exist_ok=True)
    values={'Input':array(x)[0],'Enhanced':array(out['enhanced'])[0]}
    if y is not None:values['Normal']=array(y)[0]
    raw_values={}
    if intermediate:
        mapping={'Reflectance':'reflectance_low','Illumination':'illumination_low','RelitIllumination':'illumination_t',
          'Base':'base_enhanced','RGBAttentionMap':'tapetum_attention','DarknessGatedSpatialAmplificationMap':'lambda_map',
          'DarknessPrior':'dark_prior','SpatialStrength':'spatial_strength','IlluminationHeadroom':'headroom','SelectedGate':'selected_gate','TapetumIncrement':'tapetum_increment','CleanReflectance':'clean_reflectance','CleanIllumination':'clean_illumination',
          'WienerHighFrequency':'frequency_high','Residual':'residual'}
        for name,key in mapping.items():
            if map_selection is not None and name not in map_selection:continue
            v=array(out[key])[0]
            raw_values[name]=v
            if name=='WienerHighFrequency':v=.5+v/2
            elif name=='Residual':v=.5+v/(2*.08)
            values[name]=v
    for name,v in values.items():
        if not np.isfinite(v).all():raise ValueError('Nonfinite image '+name)
        # Signed maps retain negative values in NPY; PNG zero is mid-gray.
        # İşaretli haritaların ham NPY değeri korunur; PNG'de sıfır orta gridir.
        preview = (v + 1.0) / 2.0 if name in ('SpatialStrength','TapetumIncrement','DarknessGatedSpatialAmplificationMap') else v
        z=(np.clip(preview,0,1)*255).astype(np.uint8)
        Image.fromarray(z[...,0] if z.shape[-1]==1 else z).save(folder/(name+'.png'))
        if intermediate and name in raw_values and (raw_intermediates or name in ('RGBAttentionMap','SpatialStrength','IlluminationHeadroom','SelectedGate','TapetumIncrement','DarknessGatedSpatialAmplificationMap','Illumination','RelitIllumination')):
            np.save(folder/(name+'.npy'),raw_values[name].astype(np.float32))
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
def train(dataset,out,epochs=JOINT_DEFAULTS['epochs'],batch_size=JOINT_DEFAULTS['batch_size'],crop=JOINT_DEFAULTS['crop'],seed=JOINT_DEFAULTS['seed'],lr=JOINT_DEFAULTS['lr'],base=JOINT_DEFAULTS['base'],
          resume=True,overwrite=False,backup=True,png=False,device='cuda',refinement_epochs=0,profile='default'):
    if refinement_epochs<0:raise ValueError('Invalid Refinement epochs')
    if min(epochs,batch_size,base)<1 or crop<16 or not 0<lr:raise ValueError('Invalid settings')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU required')
    items=pairs(dataset,'Train');ids=list(items);random.Random(seed).shuffle(ids)
    n=max(1,round(len(ids)*.1));tr,va=ids[n:],ids[:n]
    if not tr:raise ValueError('Need at least two Train pairs')
    protocol=dict(architecture=RetinexTapetum.ARCHITECTURE,loss_protocol=LOSS_PROTOCOL,train=fingerprint(tr),validation=fingerprint(va),epochs=epochs,
          batch=batch_size,crop=crop,seed=seed,lr=lr,base=base,illumination_update="L+T*H*where(H<0,min_RGB(L),1-max_RGB(L)); H,G,Lambda are one spatial channel; T 25->64->64->3; global context calculated before crop; signed Wiener HF only in Refinement; Tapetum edge-aware noise weight 0.05; H 12->64->64->64->64->1 contrast-rich dilated CNN, detached signed least-squares target",weights=WEIGHTS,sources=sources(),
          optimizer='Adam; one joint loss and optimizer',dataset=dataset.name)
    chosen=load_profile(profile,dataset.name)
    from copy import deepcopy
    original=deepcopy(WEIGHTS)
    WEIGHTS.clear();WEIGHTS.update(chosen['weights'])
    protocol['weights']=deepcopy(WEIGHTS);protocol['profile']={k:v for k,v in chosen.items() if k!='domains'}
    staged=refinement_epochs>0
    if staged:
        protocol.update(loss_protocol=STAGED_LOSS_PROTOCOL,training_mode='staged',refinement_epochs=refinement_epochs,
            optimizer='Adam independently per stage; phase 1 best frozen; phase 2 refiner only')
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
    model=RetinexTapetum(base=base).to(device)
    model.refine_net.alpha=chosen['defaults']['refinement_alpha']
    def configure(phase):
        for name,net in [('DecomNet',model.decom_net),('T',model.tapetum_net),('H',model.lambda_map_net),('Refinement',model.refine_net)]:
            active=phase=='joint' or (phase=='base' and name!='Refinement') or (phase=='refinement' and name=='Refinement')
            net.requires_grad_(active)
        return torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=lr)
    def forward_loss(x,y,context,phase):
        if phase=='refinement':
            with torch.no_grad():
                v=model(x,attention_context=context,refinement_enabled=False)
                features=torch.cat([x,v['base_enhanced'],v['tapetum_attention'],v['lambda_map'].expand_as(v['tapetum_attention']),v['frequency_high']],1)
            residual=model.refine_net(features)
            final=v['base_enhanced']+residual
            loss=WEIGHTS['Refinement']['charbonnier']*charbonnier_loss(final,y)+WEIGHTS['Refinement']['ssim']*ssim_loss(final,y)
            return loss,{'Refinement':float(loss.detach())}
        v=model(x,y,attention_context=context,refinement_enabled=phase!='base')
        return joint_objective(v,x,y,model.tapetum_net,model.lambda_map_net,context,include_refinement=phase!='base')
    first=0;best=float('inf');history=[];phase='base' if staged else 'joint';opt=configure(phase)
    if (stage/'last.pt').is_file():
        state=torch.load(stage/'last.pt',map_location=device,weights_only=True)
        if state['protocol']!=protocol:raise ValueError('Resume protocol mismatch')
        model.load_state_dict(state['model']);first=state['epoch'];history=state['history'];best=state['best']
        phase=state.get('phase',phase);opt=configure(phase);opt.load_state_dict(state['optimizer'])
    total=epochs+refinement_epochs
    for epoch in range(first,total):
        if staged and epoch>=epochs and phase=='base':
            frozen=torch.load(stage/'base-best.pt',map_location=device,weights_only=True)
            model.load_state_dict(frozen['model']);phase='refinement';best=float('inf');opt=configure(phase)
            print('Aşama 2/2: En iyi Base checkpoint yüklendi; DecomNet, T ve H donduruldu. Yalnız Refinement öğreniyor.',flush=True)
        model.train()
        if phase=='refinement':
            for net in (model.decom_net,model.tapetum_net,model.lambda_map_net):net.eval()
        scores=[];groups={}
        for x,y,context in batch(tr,batch_size,crop,seed,epoch,device):
            opt.zero_grad(set_to_none=True);loss,terms=forward_loss(x,y,context,phase);loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],chosen['defaults']['grad_clip'],error_if_nonfinite=True);opt.step()
            scores.append(float(loss.detach()))
            for k,z in terms.items():groups.setdefault(k,[]).append(z)
        model.eval();vals=[]
        with torch.no_grad():
            for k,p,q in va:
                x,y,context=center(p,q,crop,device);loss,_=forward_loss(x,y,context,phase);vals.append(float(loss))
        val=statistics.mean(vals);record=dict(epoch=epoch+1,train=statistics.mean(scores),validation=val,losses={k:statistics.mean(v) for k,v in groups.items()})
        if staged:record.update(phase=phase,phase_epoch=epoch+1 if phase=='base' else epoch+1-epochs)
        history.append(record)
        improved=val<best;best=min(best,val)
        state=dict(protocol=protocol,epoch=epoch+1,phase=phase,model=model.state_dict(),optimizer=opt.state_dict(),history=history,best=best)
        if improved:atomic_pt(stage/('base-best.pt' if phase=='base' else 'best.pt'),state)
        atomic_pt(stage/'last.pt',state)
        if staged:
            phase_n=epochs if phase=='base' else refinement_epochs
            print(f'{phase} | Epoch {record["phase_epoch"]}/{phase_n} | loss {record["train"]:.6f} | val {val:.6f}',flush=True)
        else:print(f'Epoch {epoch+1}/{epochs} | loss {record["train"]:.6f} | val {val:.6f}',flush=True)
        # A visualization is optional; never let it prevent saving an epoch.
        if png:
            try:
                with torch.no_grad():
                    k,p,q=va[0];x,y,context=center(p,q,crop,device);v=model(x,y,attention_context=context,refinement_enabled=phase!='base')
                    target=stage/'TrainingVisuals'/f'epoch-{epoch+1:04d}'/k
                    names=export_pngs(target,v,x,y,True)
                    ev.montage(target/'Preview.png',[(n,target/(n+'.png')) for n in names])
                    from map_preview import make_preview
                    try:
                        preview=make_preview(target)
                    except Exception as exc:
                        print('Formül önizlemesi oluşturulamadı:',exc,flush=True)
                        preview=target/'Preview.png'
                    print('PNG_PREVIEW:'+str(preview),flush=True)
            except Exception as exc:
                print('Eğitim görseli atlandı; checkpoint kaydedildi:',exc,flush=True)
    atomic_json(stage/'Hyperparameters.json',protocol);atomic_json(stage/'history.json',history)
    receipt=dict(protocol=protocol,best_sha=sha(stage/'best.pt'),history=history)
    if staged:receipt['base_best_sha']=sha(stage/'base-best.pt')
    atomic_json(stage/'complete.json',receipt)
    promote(stage,out,backup);WEIGHTS.clear();WEIGHTS.update(original);print('Eğitim tamamlandı:',out,flush=True)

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
def test(dataset,weights,out,paired,metrics,png=True,overwrite=False,backup=True,device='cuda',
         rgb_attention=True,spatial_amplification=True,refinement=True,wiener_high_frequency=True,maps=None):
    selected=switches(rgb_attention,spatial_amplification,refinement,wiener_high_frequency)
    if maps is not None and (set(maps)-set(MAP_NAMES)):raise ValueError('Unknown intermediate map')
    subset=not all(selected.values())
    out=ablation_result_path(out,selected)
    print('Test networks:',subset_name(selected),'output:',out,flush=True)
    if set(metrics)-set(OPTIONS):raise ValueError('Unknown metric')
    metrics=tuple(k for k in metrics if paired or k not in FULL)
    if not metrics:raise ValueError('Select metrics')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU required')
    if out.exists() and not overwrite:raise FileExistsError('Existing results preserved')
    done=json.loads((weights/'complete.json').read_text());proto=done['protocol']
    attention_hf=checkpoint_attention_hf(proto)
    if sha(weights/'best.pt')!=done['best_sha']:raise ValueError('Checkpoint hash differs')
    state=torch.load(weights/'best.pt',map_location=device,weights_only=True)
    if state['protocol']!=proto:raise ValueError('Checkpoint protocol differs')
    m=RetinexTapetum(base=proto['base'],attention_high_frequency=attention_hf).to(device)
    m.load_state_dict(state['model'],strict=True);m.refine_net.alpha=proto.get('profile',{}).get('defaults',{}).get('refinement_alpha',.08);m.eval()
    items=pairs(dataset,'Test') if paired else [(k,p,None) for k,p in index(dataset/'Test'/'Low' if (dataset/'Test'/'Low').is_dir() else dataset/'Low' if (dataset/'Low').is_dir() else dataset).items()]
    evm=ev.MetricEngine([k for k in metrics if k in FULL+BLIND],device)
    stage=out.parent/('.pending-test-'+stamp());stage.mkdir(parents=True)
    rows=[];receipts=[];timing=[]
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    with torch.no_grad():
        for i,(k,p,q) in enumerate(items,1):
            x=load(p);y=load(q) if q else None
            if y is not None and x.shape!=y.shape:raise ValueError('Pair shape differs')
            xx=tensor(x[None],device);yy=tensor(y[None],device) if q else None
            infer(m,xx,selected);sync();t=time.perf_counter();v=infer(m,xx,selected);sync();ms=1000*(time.perf_counter()-t);timing.append(ms)
            dest=stage/'Images'/k;names=export_pngs(dest,v,xx,yy,png,maps,raw_intermediates=subset or maps is not None)
            if subset or maps is not None or not attention_hf:
                atomic_json(dest/'NetworkSwitches.json',dict(selected=selected,bypasses=bypass_notes(selected,attention_hf),attention_high_frequency=attention_hf))
            row={'image':k,**evm.score(ev.rgb(dest/'Enhanced.png'),ev.rgb(dest/'Input.png'),ev.rgb(dest/'Normal.png') if q else None)}
            mask=flat_mask(x) if set(metrics)&set(NOISE) else None
            for key,src in zip(NOISE,('reflectance_low','illumination_low','illumination_t','enhanced')):
                if key in metrics:row[key]=noise(np.clip(array(v[src])[0],0,1),mask)
            if 'performance' in metrics:row['inference_ms']=ms
            rows.append(row);receipts.append(dict(image=k,low_sha256=sha(p),normal_sha256=sha(q) if q else None,enhanced_sha256=sha(dest/'Enhanced.png')))
            if 'visual' in metrics:
                (stage/'Visuals').mkdir(exist_ok=True);ev.montage(stage/'Visuals'/(k+'.png'),[(n+(' ['+bypass_notes(selected,attention_hf)[n]+']' if n in bypass_notes(selected,attention_hf) else ''),dest/(n+'.png')) for n in names])
                if subset and png:
                    from map_preview import make_preview
                    make_preview(dest,stage/'Visuals'/(k+'-Formulas.png'))
            print(f'Test {i}/{len(items)}: {k}',flush=True)
    summary={'images':len(rows),**{k:statistics.mean(r[k] for r in rows) for k in rows[0] if k!='image'}}
    summary['parameters']=sum(p.numel() for p in m.parameters())
    if 'performance' in metrics:summary['FPS']=1000*len(timing)/sum(timing)
    for name,data in [('per_image.csv',rows),('summary.csv',[summary])]:
        with (stage/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    result_protocol=dict(source=proto['sources'],loss_protocol=proto['loss_protocol'],metric_source=EVAL_PIN,paired=paired,metrics=metrics,
        metric_convention='RGB 8-bit exports; noise relative luminance RMS proxy on common input mask; no target in inference',
        model_training=proto,checkpoint_hashes={'best.pt':done['best_sha']},test=receipts,intermediate_png=png,
        timing_protocol='One warmup then model inference; batch 1; CUDA synchronized; no IO' if subset else 'One warmup then full model inference; batch 1; CUDA synchronized; no IO')
    if subset or proto['sources']!=sources():
        result_protocol['inference_source']=dict(sources(),**{'inference_controls.py':sha(HERE/'inference_controls.py')})
    if maps is not None:result_protocol['intermediate_maps']=list(maps)
    if subset:
        result_protocol['inference_ablation']=dict(selected=selected,subset=subset_name(selected),bypasses=bypass_notes(selected,attention_hf),checkpoint_unchanged=True,attention_high_frequency=attention_hf)
    atomic_json(stage/'protocol.json',result_protocol)
    atomic_json(stage/'Hyperparameters.json',proto);atomic_json(stage/'complete.json',summary)
    promote(stage,out,backup);print('Test tamamlandı:',out,flush=True)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    t=sub.add_parser('train'); t.add_argument('--dataset',type=Path,required=True);t.add_argument('--output',type=Path,required=True)
    for name in ('epochs','batch_size','crop','seed','base','lr'):
        default=JOINT_DEFAULTS[name]
        t.add_argument('--'+name.replace('_','-'),type=type(default),default=None,dest=name)
    t.add_argument('--profile',default='default');t.add_argument('--refinement-epochs',type=int,default=0);t.add_argument('--resume',action='store_true');t.add_argument('--overwrite',action='store_true');t.add_argument('--backup',action='store_true')
    t.add_argument('--png',action='store_true');t.add_argument('--device',default='cuda')
    q=sub.add_parser('test')
    for name in ('dataset','weights','output'):q.add_argument('--'+name,type=Path,required=True)
    q.add_argument('--paired',action='store_true');q.add_argument('--metrics',nargs='+',choices=OPTIONS,required=True)
    q.add_argument('--disable-rgb-attention',action='store_false',dest='rgb_attention');q.add_argument('--disable-spatial-amplification',action='store_false',dest='spatial_amplification');q.add_argument('--disable-refinement',action='store_false',dest='refinement');q.add_argument('--disable-wiener-high-frequency',action='store_false',dest='wiener_high_frequency');q.add_argument('--maps',nargs='*',choices=MAP_NAMES);
    q.add_argument('--png',action='store_true');q.add_argument('--overwrite',action='store_true');q.add_argument('--backup',action='store_true');q.add_argument('--device',default='cuda')
    a=vars(p.parse_args(argv));action=a.pop('action');a['out']=a.pop('output')
    if action=='train':
        selected=load_profile(a['profile'],a['dataset'].name)['defaults']
        for name in ('epochs','batch_size','crop','seed','base','lr'):
            if a[name] is None:a[name]=selected[name]
    (train if action=='train' else test)(**a)
if __name__=='__main__': main()
