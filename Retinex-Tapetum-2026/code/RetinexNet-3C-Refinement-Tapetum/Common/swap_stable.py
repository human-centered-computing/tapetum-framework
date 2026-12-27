"""5.3.1–3: isolate Tapetum replacement with original 3C decomposition and Wiener refiner frozen."""
import argparse,csv,hashlib,json,math,os,random,sys,time,shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image,ImageDraw
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Tests'/'7-Tapetum-Pipeline'))
from tapetum_pipeline import (Pipeline, NativeDecomposition, full, as_tensor, as_array,
    canonical_id, checkpoint_identity, partitions, atomic_json, save_pt, warm_sync,
    get_lpips, objective, freeze, validate_weights, DEFAULT_LOSSES)

CASES={'rgb':(True,False,False),'spatial':(False,True,False),'both':(True,True,False)}
METRICS=('psnr','ssim','lpips','noise','performance','visual')

def progress(stage, message):
    print(f"[{time.strftime('%H:%M:%S')}] {stage} | {message}", flush=True)

def fingerprint_with_progress(items, label):
    result={}
    n=len(items)
    progress("Doğrulama", f"{label}: 0/{n} görüntü çifti")
    for i,(k,p,q) in enumerate(items,1):
        result[k]=[full.sha(p),full.sha(q)]
        if i==1 or i%25==0 or i==n:
            progress("Doğrulama", f"{label}: {i}/{n} ({100*i/n:.1f}%)")
    return result

def make_model(protocol,mode,device,seed=42):
    torch.manual_seed(seed)
    model=Pipeline(base=128,lambda_max=1.35,fixed_gain=1.,residual_width=protocol['width'],
                   refiner_inputs=tuple(protocol['selected_inputs']),pool=protocol['pool'],
                   window=protocol['window'],wiener_strength=protocol['strength']).to(device)
    # Same architecture as 5.3; fresh near-neutral logits reduce initial saturation.
    for head in (model.rgb.fuse[-1],model.spatial.net[-2]):
        torch.nn.init.normal_(head.weight,std=.001);torch.nn.init.zeros_(head.bias)
    return model

def configure(model,mode,training):
    active=CASES[mode][:2]
    for name,on in zip(('rgb','spatial'),active):freeze(getattr(model,name),training and on)
    freeze(model.refine,False)
    return [p for p in model.parameters() if p.requires_grad]

def predict(model,mode,x,r,l):
    out=model(x,r,l,CASES[mode])
    # Exact 5.2 base clipping and fixed refiner input ordering.
    base=out['base'].clamp(0,1)
    aux,hf=model.fixed_aux(x.detach(),r.detach(),l.detach(),out['L_t'].detach(),base.detach())
    enhanced,delta=model.refine(aux,base,hf)
    # START — Changed by Murat Delen
    # Title: Train on the unclipped residual output
    # Description: Clipping the final training tensor can eliminate gradients in saturated pixels. Use the pre-clamp residual sum for the same approved losses; evaluation remains clipped exactly as in the frozen 5.2 refiner.
    # Original: return {**out,'base':base,'raw':enhanced,'enhanced':enhanced,'residual':delta,'hf':hf}
    return {**out,'base':base,'raw':base+delta,'enhanced':enhanced,'residual':delta,'hf':hf}
    # END — Changed by Murat Delen

def check_array(a,shape):
    if a.shape!=shape or a.dtype!=np.float32 or not np.isfinite(a).all():
        raise ValueError('Cached decomposition tensor mismatch')
    return a

def array_save(path,array):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:np.save(f,array.astype(np.float32,copy=False))
    os.replace(tmp,path)

def cache_training(a,items,identity):
    # Complete DecomNet is NOT retrained. Training full-image tensors are computed once
    # if never saved; random crops are drawn from these immutable cached tensors.
    uid=canonical_id({'decom':identity['files']['Decom']['hashes'],'train':fingerprint_with_progress(items,'R/L önbellek kimliği'),
                      'workflow':full.sha(ROOT/'Tests'/'6-RetinexNet-Full'/'workflow.py')})
    folder=a.cache/uid[:16];folder.mkdir(parents=True,exist_ok=True)
    progress('R/L önbelleği', f'Boyutlar kontrol ediliyor: {len(items)} çift')
    dims=[]
    for k,p,q in items:
        with Image.open(p) as im:w,h=im.size
        dims.append((k,p,q,h,w))
    missing=sum(h*w*6*4 for k,p,q,h,w in dims if not (folder/k/'R.npy').is_file() or not (folder/k/'L.npy').is_file())
    if missing>shutil.disk_usage(folder).free*.9:raise RuntimeError('Train R/L cache needs more Colab disk space; no silent protocol change.')
    progress('R/L önbelleği', f'{len(items)} çift; eksik alan {missing/2**30:.2f} GiB')
    native=None
    try:
        for i,(k,p,q,h,w) in enumerate(dims,1):
            sub=folder/k;sub.mkdir(exist_ok=True);paths=[sub/'R.npy',sub/'L.npy']
            if all(f.is_file() for f in paths):
                for f in paths:check_array(np.load(f,mmap_mode='r',allow_pickle=False),(h,w,3))
            else:
                if native is None:native=NativeDecomposition(identity,a.upstream,a.seed)
                x,_=full.pair_read(p,q);r,l=native.decom(x[None])
                for f,v in zip(paths,(r[0],l[0])):array_save(f,v)
            if i==1 or i%25==0 or i==len(items):progress('R/L önbelleği', f'{i}/{len(items)} ({100*i/len(items):.1f}%)')
    finally:
        if native is not None:native.close()
    return folder,uid

def patch_batch(items,cache,a,ep,validation=False):
    rng=random.Random(a.seed+ep)
    ids=list(range(len(items)))
    if not validation:rng.shuffle(ids)
    batch=1 if validation else a.batch
    for start in range(0,len(ids) if validation else len(ids)-batch+1,batch):
        rows=[]
        for i in ids[start:start+batch]:
            k,p,q=items[i];x,y=full.pair_read(p,q)
            r,l=(np.load(cache/k/(name+'.npy'),mmap_mode='r',allow_pickle=False) for name in ('R','L'))
            h,w=x.shape[:2];n=a.crop
            if min(h,w)<n:raise ValueError('Image smaller than crop')
            u,v=((h-n)//2,(w-n)//2) if validation else (rng.randrange(h-n+1),rng.randrange(w-n+1))
            aug=0 if validation else rng.randrange(8)
            rows.append([full.aug(z[u:u+n,v:v+n],aug) for z in (x,r,l,y)])
        yield [as_tensor(np.stack(z),a.device) for z in zip(*rows)]

def train(a,model,mode,cache,tr,va,protocol,folder,weights):
    folder.mkdir(parents=True,exist_ok=True)
    pf=folder/'protocol.json'
    if pf.exists():
        if json.loads(pf.read_text())!=protocol:raise ValueError('Protocol mismatch; choose a new experiment.')
    elif any(folder.iterdir()):raise ValueError('Unexpected checkpoint files')
    else:atomic_json(pf,protocol)
    if (folder/'complete.json').is_file():
        load_best(model,mode,protocol,folder)
        print('Already trained, no restart');return
    params=configure(model,mode,True)
    opt=torch.optim.Adam(params,lr=a.lr)
    first,best,history=0,float('inf'),[]
    if (folder/'last.pt').is_file():
        old=torch.load(folder/'last.pt',map_location=a.device,weights_only=True)
        if old['protocol']!=protocol:raise ValueError('Resume mismatch')
        for name in ('rgb','spatial'):getattr(model,name).load_state_dict(old[name])
        opt.load_state_dict(old['optimizer']);first,best,history=old['epoch'],old['best'],old['history']
    progress('Eğitim', f'{mode}: {first}/{a.epochs} epoch tamamlandı; {len(tr)} eğitim, {len(va)} doğrulama çifti')
    for ep in range(first,a.epochs):
        progress('Eğitim', f'{mode}: epoch {ep+1}/{a.epochs} başladı')
        configure(model,mode,True)
        total=steps=0;begin=time.perf_counter()
        for x,r,l,y in patch_batch(tr,cache,a,ep):
            out=predict(model,mode,x,r,l)
            loss,_=objective(out,x,y,weights)
            opt.zero_grad(set_to_none=True);loss.backward()
            grads=[p.grad for p in params if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):raise RuntimeError('Nonfinite or missing gradient')
            # START — Changed by Murat Delen
            # Title: Detect saturation and bound gradient updates
            # Description: Preserve the zero-gradient guard, report attention and output saturation for a meaningful failure, and cap finite gradient norms to reduce destabilizing parameter updates.
            # Original: if not any(torch.any(g!=0) for g in grads):raise RuntimeError('Tapetum gradient is zero; training stopped')
            # Original: opt.step();total+=float(loss.detach());steps+=1
            if not any(torch.any(g!=0) for g in grads):
                attn=float((out['T'].abs()>=.99).float().mean()) if CASES[mode][0] else None
                limits=float(((out['raw']<=0)|(out['raw']>=1)).float().mean())
                raise RuntimeError(f'Tapetum gradient is zero: {mode}, epoch {ep+1}, batch {steps+1}, attention saturation={attn}, output outside [0,1]={limits:.6f}; training stopped')
            grad_norm=torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
            opt.step();total+=float(loss.detach());steps+=1
            # END — Changed by Murat Delen
            if steps==1 or steps%25==0 or steps==len(tr)//a.batch:progress('Training', f'{mode}: epoch {ep+1}/{a.epochs}, batch {steps}/{len(tr)//a.batch}, loss {total/steps:.6f}, grad norm {float(grad_norm):.6g}')
        if not steps:raise ValueError('No training batches')
        progress('Doğrulama', f'{mode}: epoch {ep+1}/{a.epochs}, {len(va)} çift')
        configure(model,mode,False);val=sat=0.
        with torch.no_grad():
            for x,r,l,y in patch_batch(va,cache,a,ep,True):
                out=predict(model,mode,x,r,l);loss,_=objective(out,x,y,weights)
                val+=float(loss)
                if CASES[mode][0]:sat+=float((out['T'].abs()>=.99).float().mean())
        val/=len(va);sat/=len(va)
        if not math.isfinite(val):raise ValueError('Nonfinite validation loss')
        improved=val<best;best=min(best,val)
        history.append(dict(epoch=ep+1,training_loss=total/steps,validation_loss=val,
                            rgb_saturation=sat if CASES[mode][0] else None,seconds=time.perf_counter()-begin))
        state=dict(protocol=protocol,epoch=ep+1,best=best,history=history,optimizer=opt.state_dict(),
                   rgb=model.rgb.state_dict(),spatial=model.spatial.state_dict())
        if improved:save_pt(folder/'best.pt',state)
        save_pt(folder/'last.pt',state);atomic_json(folder/'history.json',history)
        print(mode,ep+1,a.epochs,'loss',total/steps,'val',val,'saturation',sat,flush=True)
    atomic_json(folder/'complete.json',dict(protocol=protocol,best_sha=full.sha(folder/'best.pt'),history=history))

def load_best(model,mode,protocol,folder):
    done=json.loads((folder/'complete.json').read_text());p=folder/'best.pt'
    if done['protocol']!=protocol or done['best_sha']!=full.sha(p):raise ValueError('Checkpoint mismatch')
    state=torch.load(p,map_location='cpu',weights_only=True)
    if state['protocol']!=protocol:raise ValueError('Checkpoint protocol differs')
    model.rgb.load_state_dict(state['rgb']);model.spatial.load_state_dict(state['spatial'])
    configure(model,mode,False)
    return done['best_sha']

def evaluate(a,model,mode,items,native_test,baseline,protocol,checkpoint_sha):
    out=a.output/mode
    if out.exists():raise FileExistsError('Existing test preserved; use a new experiment to repeat.')
    tmp=out.with_name(out.name+'.partial')
    if tmp.exists():raise FileExistsError('Partial result preserved; use a new experiment or review.')
    tmp.mkdir(parents=True);(tmp/'Images').mkdir()
    from skimage.metrics import structural_similarity
    perceptual=get_lpips(a.device) if 'lpips' in a.metrics else None
    rows=[];base_rows=[]
    with (baseline/'per_image.csv').open(newline='') as f:old={r['image']:r for r in csv.DictReader(f) if r['output']=='refined'}
    if set(old)!=set(k for k,_,_ in items):raise ValueError('Baseline image set differs')
    with torch.no_grad():
        for i,(k,p,q) in enumerate(items,1):
            x,y=full.pair_read(p,q)
            sub=native_test/k
            # Reuse exact 5.1 saved test decomposition. No test DecomNet inference.
            r,l=[check_array(np.load(sub/(n+'.npy'),allow_pickle=False),x.shape) for n in ('Reflectance','Illumination')]
            xx,rr,ll=[as_tensor(z[None],a.device) for z in (x,r,l)]
            warm_sync(a.device);predict(model,mode,xx,rr,ll);warm_sync(a.device)
            begin=time.perf_counter();v=predict(model,mode,xx,rr,ll);warm_sync(a.device)
            ms=1000*(time.perf_counter()-begin)
            z=as_array(v['enhanced'])[0]
            row={'image':k}
            if 'psnr' in a.metrics:row['psnr_db']=-10*math.log10(max(float(np.mean((z-y)**2)),1e-12))
            if 'ssim' in a.metrics:row['ssim']=float(structural_similarity(z,y,channel_axis=-1,data_range=1.))
            if perceptual is not None:row['lpips']=float(perceptual(as_tensor(z[None],a.device)*2-1,as_tensor(y[None],a.device)*2-1).item())
            if 'noise' in a.metrics:row['noise_proxy_pct']=full.noise(z,full.flat_mask(x))
            if 'performance' in a.metrics:row['post_decom_ms']=ms
            rows.append(row);base_rows.append({m:float(old[k][m]) for m in row if m not in ('image','post_decom_ms')})
            if 'visual' in a.metrics:
                Image.fromarray((z*255).astype(np.uint8)).save(tmp/'Images'/(k+'.png'))
                if k=='741_uhd_ll':
                    oldim=Image.open(baseline/k/'refined.png').convert('RGB')
                    ims=[Image.fromarray((x*255).astype(np.uint8)),oldim,Image.fromarray((z*255).astype(np.uint8)),Image.fromarray((y*255).astype(np.uint8))]
                    w,h=ims[0].size;sheet=Image.new('RGB',(4*w,h+32),'white');draw=ImageDraw.Draw(sheet)
                    for i,(im,label) in enumerate(zip(ims,('Low','RetinexNet 3C + refinement',mode+' + refinement','Normal'))):
                        sheet.paste(im,(i*w,32));draw.text((i*w+5,5),label,fill='black')
                    sheet.save(tmp/'741_comparison.png')
            progress('Test', f'{mode}: {i}/{len(items)} ({100*i/len(items):.1f}%) — {k}')
    mean={m:sum(r[m] for r in rows)/len(rows) for m in rows[0] if m!='image'}
    base_mean={m:sum(r[m] for r in base_rows)/len(base_rows) for m in base_rows[0]}
    gains={m:100*(mean[m]-v)/(v if m in ('psnr_db','ssim') else -v) for m,v in base_mean.items() if v}
    with (tmp/'per_image.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic_json(tmp/'complete.json',dict(protocol=protocol,tapetum_sha=checkpoint_sha,images=len(rows),
        mean=mean,baseline=base_mean,improvement_pct=gains,timing_scope='post-decomposition only; not comparable to prior end-to-end FPS',
        active_parameters=sum(p.numel() for name,on in zip(('rgb','spatial'),CASES[mode][:2]) if on for p in getattr(model,name).parameters()),
        refiner_parameters=sum(p.numel() for p in model.refine.parameters()), test_fingerprint=fingerprint_with_progress(items,'Test sonuç doğrulaması')))
    tmp.rename(out);print('RESULT:',json.dumps(mean),json.dumps(gains),flush=True)

def run(a):
    a.device='cuda' if torch.cuda.is_available() else 'cpu'
    progress('Başlangıç', f'{a.mode}: {a.device}; veri seti taranıyor')
    train_items=full.pairs(a.dataset,'Train');test_items=full.pairs(a.dataset,'Test')
    progress('Başlangıç', f'{len(train_items)} train, {len(test_items)} test çifti bulundu')
    train_fp=fingerprint_with_progress(train_items,'Eğitim veri seti')
    progress('Ağırlıklar', 'Sabit DecomNet ve Wiener refinement doğrulanıyor')
    identity=checkpoint_identity(a.frozen,train_fp)
    old=json.loads((a.refiner/'complete.json').read_text());proto=old['protocol']
    ref=a.refiner/'best.pt'
    if old['mode']!='wiener-hf' or old['best_sha']!=full.sha(ref) or proto['frozen']!=identity:
        raise ValueError('Fixed refiner provenance mismatch')
    if sorted(proto['selected_inputs'])!=['low','structure'] or proto['input_channels']!=22:
        raise ValueError('Unexpected 5.2 inputs')
    if proto['guide_sha']!=full.sha(ROOT/'Tests'/'5-RetinexNet-3C-Detail'/'wiener_residual.py'):raise ValueError('Wiener guide source mismatch')
    tr,va=partitions(train_items,proto['seed'],.1)
    if proto['train']!=fingerprint_with_progress(tr,'Train bölmesi') or proto['validation']!=fingerprint_with_progress(va,'Validation bölmesi'):raise ValueError('Split differs from 5.2')
    tests=fingerprint_with_progress(test_items,'Test bölmesi');mt=json.loads((a.native_test/'complete.json').read_text());bt=json.loads((a.baseline/'complete.json').read_text())
    if mt['test']!=tests or mt['protocol']!=identity['protocol'] or bt['test']!=tests or bt['checkpoint_sha']!=full.sha(ref) or bt['protocol']!=proto:raise ValueError('Test or baseline provenance differs')
    a.seed=proto['seed'];a.crop=proto['crop'];a.batch=proto['batch']
    progress('Model', 'Sabit ağırlıklar yükleniyor; Tapetum hazırlanıyor')
    model=make_model(proto,a.mode,a.device,a.seed)
    state=torch.load(ref,map_location='cpu',weights_only=True)
    if state['protocol']!=proto or state['mode']!='wiener-hf':raise ValueError('Refiner checkpoint mismatch')
    model.refine.load_state_dict(state['model'],strict=True);freeze(model.refine,False)
    weights=json.loads(a.losses)
    if not weights or set(weights)-set(DEFAULT_LOSSES['rgb'])-set(DEFAULT_LOSSES['spatial']):raise ValueError('Invalid loss selection')
    if any(type(w) not in (int,float) or not math.isfinite(w) or w<=0 for w in weights.values()):raise ValueError('Invalid loss weight')
    if a.epochs<1 or a.lr<=0 or not math.isfinite(a.lr):raise ValueError('Invalid training settings')
    protocol=dict(mode=a.mode,refine_sha=full.sha(ref),native=identity,train=proto['train'],validation=proto['validation'],
                  epochs=a.epochs,lr=a.lr,crop=a.crop,batch=a.batch,seed=a.seed,losses=weights,source=full.sha(Path(__file__)),
                  training_cache='frozen full-image R/L; only random crops are trained',refine='frozen exact 5.2; base clipped; training on pre-clamp residual sum',gradient_clip=1.0)
    folder=a.models/(a.mode+'__'+canonical_id(protocol)[:16])
    if a.train:
        if not (folder/'complete.json').exists():
            cache,uid=cache_training(a,train_items,identity)
            train(a,model,a.mode,cache,tr,va,protocol,folder,weights)
        else:print('Existing training checkpoint preserved.')
    if a.test:
        progress('Test', f'{a.mode}: {len(test_items)} görüntü çifti; en iyi ağırlık yükleniyor')
        checkpoint_sha=load_best(model,a.mode,protocol,folder)
        evaluate(a,model,a.mode,test_items,a.native_test,a.baseline,protocol,checkpoint_sha)
    progress('Tamamlandı', f'{a.mode}: {a.output}')


def comparison(a):
    progress('Karşılaştırma', 'Dört kayıtlı model sonucu doğrulanıyor')
    baseline=json.loads((a.baseline/'complete.json').read_text())
    base=next(x for x in baseline['means'] if x['output']=='refined')
    results=[json.loads((a.output/m/'complete.json').read_text()) for m in CASES]
    for m,r in zip(CASES,results):
        if r['protocol']['mode']!=m or r['test_fingerprint']!=baseline['test'] or r['protocol']['refine_sha']!=baseline['checkpoint_sha'] or r['protocol']['native']!=baseline['protocol']['frozen']:
            raise ValueError('Comparison provenance differs: '+m)
    common=lambda p:{k:v for k,v in p.items() if k not in ('mode','losses')}
    if any(common(r['protocol'])!=common(results[0]['protocol']) for r in results):raise ValueError('Training conditions differ')
    dest=a.output/'Comparison'
    if dest.exists():raise FileExistsError('Existing Comparison preserved')
    dest.mkdir(parents=True)
    metrics=[k for k in ('psnr_db','ssim','lpips','noise_proxy_pct') if k in base and all(k in r['mean'] for r in results)]
    rows=[dict(model='RetinexNet-3C + Wiener refinement',**{k:base[k] for k in metrics},pipeline_ms=base.get('pipeline_ms',''),post_decom_ms='')]
    for m,r in zip(CASES,results):
        rows.append(dict(model=m+' + frozen refinement',**{k:r['mean'][k] for k in metrics},pipeline_ms='',post_decom_ms=r['mean'].get('post_decom_ms','')))
    with (dest/'mean_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (dest/'improvement_vs_baseline.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['model','metric','baseline','value','improvement_pct']);w.writeheader()
        for row in rows[1:]:
            for k in metrics:
                b,v=base[k],row[k];sign=1 if k in ('psnr_db','ssim') else -1
                w.writerow(dict(model=row['model'],metric=k,baseline=b,value=v,improvement_pct=100*sign*(v-b)/b if b else ''))
    # Visuals use the stored outputs, never run old RetinexNet inference.
    p=a.baseline/'741_uhd_ll'
    ims=[p/'input.png',p/'refined.png',*(a.output/m/'Images'/'741_uhd_ll.png' for m in CASES),p/'normal.png']
    if all(x.is_file() for x in ims):
        pics=[Image.open(x).convert('RGB') for x in ims];w,h=pics[0].size
        sheet=Image.new('RGB',(w*3,(h+34)*2),'white');draw=ImageDraw.Draw(sheet)
        for i,(im,label) in enumerate(zip(pics,('Low','RetinexNet 3C + refinement','RGB + refinement','Spatial + refinement','Both + refinement','Normal'))):
            u,v=(i%3)*w,(i//3)*(h+34);sheet.paste(im,(u,v+34));draw.text((u+8,v+8),label,fill='black')
        sheet.save(dest/'741_comparison.png')
    atomic_json(dest/'complete.json',dict(rows=rows,n=len(baseline['test']),timing_scope='baseline full pipeline; new post-decomposition only. Not comparable.'))
    print(rows,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('dataset','frozen','refiner','native-test','baseline','upstream','cache','models','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--mode',choices=CASES,required=True);p.add_argument('--epochs',type=int,default=120)
    # START — Changed by Murat Delen
    # Title: Conservative step size
    # Description: The previous RGB run reached zero gradients during epoch 1. Use a tenfold smaller initial Adam learning rate for all three new controlled runs. This is a new experiment, not a continuation of the old protocol.
    # Original: p.add_argument('--lr',type=float,default=.001);p.add_argument('--losses',required=True)
    p.add_argument('--lr',type=float,default=.0001);p.add_argument('--losses',required=True)
    # END — Changed by Murat Delen
    p.add_argument('--metrics',nargs='+',choices=METRICS,default=list(METRICS))
    p.add_argument('--train',action='store_true');p.add_argument('--test',action='store_true');p.add_argument('--compare',action='store_true');a=p.parse_args()
    if a.compare:comparison(a)
    else:
        if not a.train and not a.test:raise ValueError('Select Train or Test.')
        run(a)
