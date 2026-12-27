"""Train/evaluate 6.2 on frozen RetinexNet-3C with two independent signals."""
from pathlib import Path
import argparse,csv,json,math,random,sys
import torch
from torch.utils.data import Dataset,DataLoader
SOURCE=Path(__file__).resolve().parents[2]
DEV=SOURCE/'Developer'
for path in (SOURCE,DEV,DEV/'1-DecomNet'):
    sys.path.insert(0,str(path))
from tensor_io import pair_samples,read_image,digest,write_stage
from detail import DetailRefinement,MODES,luminance,high_frequency
from decomnet import tf3c_checkpoint,tf_checkpoint_id

def safe_name(s):
    if not s or s in ('.','..') or any(x in s for x in ('/','\\')):raise ValueError('Unsafe experiment name')
    return s

def config(mode,hidden,pool,shrink,target):
    return dict(mode=mode,hidden=hidden,pool=pool,shrink=shrink,target=target,algorithm="local-mad-energy-v1",source_sha256=digest(Path(__file__).with_name("detail.py")))

def target_image(low,normal,target):
    if target=='low':return low
    # Normal exposure is matched to low luminance globally; not a physical
    # same-exposure noise-free ground truth. Only paired reference is used.
    if normal is None or normal.shape!=low.shape:raise ValueError('Paired normal required')
    scale=luminance(low).mean(dim=(-2,-1),keepdim=True)/luminance(normal).mean(dim=(-2,-1),keepdim=True).clamp_min(1e-6)
    return (normal*scale).clamp(0,1)

class Pairs(Dataset):
    def __init__(self,items,crop,target):
        self.items=items;self.crop=crop;self.target=target
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        k,p,q=self.items[i]
        x=read_image(p); y=target_image(x,read_image(q) if q else None,self.target)
        if x.shape!=y.shape:raise ValueError('Image shape mismatch: '+k)
        x=x[0];y=y[0]
        if self.crop:
            h,w=x.shape[-2:];n=self.crop
            if min(h,w)<n:raise ValueError('Crop exceeds image dimensions: '+k)
            a=random.randrange(h-n+1);b=random.randrange(w-n+1)
            x=x[:,a:a+n,b:b+n];y=y[:,a:a+n,b:b+n]
        return k,x,y

def split_train(items,seed,ratio):
    if len(items)<2:raise ValueError('Training requires at least two samples.')
    if not 0<ratio<.5:raise ValueError('Validation fraction must be between 0 and .5')
    pool=list(items);random.Random(seed).shuffle(pool)
    n=max(1,min(len(pool)-1,round(len(pool)*ratio)))
    return pool[n:],pool[:n]

def fingerprint(items):
    return {k:{'low':digest(p),'normal':digest(q) if q else None} for k,p,q in items}

def model_for(cfg,device):
    return DetailRefinement(cfg['mode'],cfg['hidden'],cfg['pool'],cfg['shrink']).to(device)

def save_atomic(obj,path):
    p=Path(path);tmp=p.with_suffix(p.suffix+'.partial');torch.save(obj,tmp);tmp.replace(p)

def frozen_parts(decom,x):
    # No training or gradient path through DecomNet.
    with torch.no_grad(): R,L=decom(x)
    if R.shape!=x.shape or L.shape!=x.shape:raise ValueError('Require exact RGB 3C decomposition')
    return R,L

def train(train_items,val_items,decom,cfg,model_dir,identity,*,epochs,batch,crop,lr,seed,device):
    if model_dir.exists():raise FileExistsError('Choose new experiment: '+str(model_dir))
    if epochs<1 or batch<1 or crop<3 or lr<=0:raise ValueError('Invalid training settings')
    model_dir.mkdir(parents=True)
    torch.manual_seed(seed);random.seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    m=model_for(cfg,device); opt=torch.optim.Adam(m.parameters(),lr=lr)
    train_loader=DataLoader(Pairs(train_items,crop,cfg['target']),batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(seed),num_workers=0)
    validation=Pairs(val_items,None,cfg['target']);best=float('inf')
    protocol={'config':cfg,'decom_checkpoint':identity,'epochs':epochs,'batch':batch,'crop':crop,'lr':lr,'seed':seed,'train':fingerprint(train_items),'validation':fingerprint(val_items)}
    (model_dir/'protocol.json').write_text(json.dumps(protocol,indent=2,sort_keys=True))
    for epoch in range(epochs):
        m.train();total=0.;count=0
        for j,(_,x,y) in enumerate(train_loader,1):
            x,y=x.to(device),y.to(device);r,l=frozen_parts(decom,x)
            opt.zero_grad(set_to_none=True)
            loss=(m(x,r,l)['refined']-y).abs().mean()
            loss.backward();opt.step();total+=loss.item()*x.shape[0];count+=x.shape[0]
            if j%20==0 or j==len(train_loader):print(f'Train {cfg["mode"]} epoch {epoch+1}/{epochs} batch {j}/{len(train_loader)}',flush=True)
        # deterministic center crop held-out training subset, never Test.
        m.eval();v=0.
        with torch.no_grad():
            for _,x,y in validation:
                h,w=x.shape[-2:];n=min(crop,h,w);a=(h-n)//2;b=(w-n)//2
                x=x[:,a:a+n,b:b+n][None].to(device);y=y[:,a:a+n,b:b+n][None].to(device)
                r,l=frozen_parts(decom,x);v+=(m(x,r,l)['refined']-y).abs().mean().item()
        v/=len(validation)
        state={'model':m.state_dict(),'config':cfg,'decom_checkpoint':identity,'epoch':epoch+1,'validation_l1':v}
        save_atomic(state,model_dir/'last.pt')
        if v<best:best=v;save_atomic(state,model_dir/'best.pt')
        print(f'Epoch {epoch+1}/{epochs} loss={total/count:.6f} val={v:.6f}',flush=True)
    return model_dir/'best.pt'

def load_model(path,cfg,identity,device):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['config']!=cfg or state['decom_checkpoint']!=identity:raise ValueError('Signal configuration or frozen checkpoint mismatch')
    m=model_for(cfg,device);m.load_state_dict(state['model'],strict=True);return m.eval()

def metrics(a,b):
    e=(a-b).square().mean().item()
    edge=(high_frequency(luminance(a),3)-high_frequency(luminance(b),3)).abs().mean().item()
    return {'mse':e,'psnr_db':None if e==0 else -10*math.log10(e),'exact_match':int(e==0),'mae':(a-b).abs().mean().item(),'edge_hf_mae':edge}

def test(items,decom,cfg,checkpoint,out,identity,device,selected=('psnr','ssim','lpips')):
    if out.exists():raise FileExistsError('Choose new test output: '+str(out))
    m=load_model(checkpoint,cfg,identity,device)
    stage=out.with_name(out.name+'.partial');stage.mkdir(parents=True)
    if 'ssim' in selected:from skimage.metrics import structural_similarity
    if 'lpips' in selected:
        import lpips
        perceptual=lpips.LPIPS(net='alex').to(device).eval()
    rows=[]
    with torch.no_grad():
        for i,(k,x,y) in enumerate(Pairs(items,None,cfg['target']),1):
            x,y=x[None].to(device),y[None].to(device);r,l=frozen_parts(decom,x)
            d=m(x,r,l)
            tensors={'input_image':x,'reference':y,'reflectance':r,'illumination':l,**d}
            write_stage(stage/k,tensors,stage='6.2-structural-information',sample=k,
              provenance={'model':digest(checkpoint),'decom_checkpoint':identity,'config':cfg},
              modes={t:'signed' for t in ('input_hf','structural_information','input_suppressed','illumination_hf','used_input','used_illumination','residual')})
            for name in ('base','refined'):
                a=d[name];v=metrics(a,y)
                if 'psnr' not in selected:v.pop('psnr_db')
                if 'ssim' in selected:
                    from tensor_io import as_numpy
                    aa=as_numpy(a)[0].transpose(1,2,0);bb=as_numpy(y)[0].transpose(1,2,0)
                    if min(aa.shape[:2])<7:raise ValueError('SSIM images smaller than 7.')
                    v['ssim']=float(structural_similarity(aa,bb,channel_axis=-1,data_range=1.))
                if 'lpips' in selected:v['lpips']=float(perceptual(a*2-1,y*2-1).item())
                rows.append({'image':k,'mode':cfg['mode'],'output':name,**v})
            print(f'Test {i}/{len(items)}: {k}',flush=True)
    with (stage/'per_image_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    summary={}
    for name in ('base','refined'):
        rr=[x for x in rows if x['output']==name]
        summary[name]={k:(sum(v)/len(v) if v else None) for k in rr[0] if k not in ('image','mode','output') for v in [[r[k] for r in rr if r[k] is not None]]}
    report={'config':cfg,'images':len(items),'decom_checkpoint':identity,'model_sha256':digest(checkpoint),'test_samples':fingerprint(items),'training_protocol':json.loads((Path(checkpoint).parent/'protocol.json').read_text()),'metrics':summary,'scope':'low reconstruction' if cfg['target']=='low' else 'exposure-matched normal proxy; not noise-free ground truth','structure_claim':'candidate estimate, not ground-truth noise separation'}
    (stage/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    stage.rename(out);print(json.dumps(report,indent=2),flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--decom-prefix',type=Path,required=True)
    p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--train',action='store_true');p.add_argument('--test',action='store_true')
    p.add_argument('--hidden',type=int,default=64);p.add_argument('--pool',type=int,default=15);p.add_argument('--shrink',type=float,default=1.)
    p.add_argument('--target',choices=('low','exposure-matched-normal'),default='low')
    p.add_argument('--epochs',type=int,default=120);p.add_argument('--batch',type=int,default=16);p.add_argument('--crop',type=int,default=48);p.add_argument('--lr',type=float,default=.001);p.add_argument('--seed',type=int,default=42);p.add_argument('--val-ratio',type=float,default=.1)
    p.add_argument('--device',default='cuda');p.add_argument('--metrics',nargs='*',choices=('psnr','ssim','lpips'),default=['psnr','ssim','lpips'])
    a=p.parse_args()
    if not (a.train or a.test):raise ValueError('Select train or test')
    cfg=config(a.mode,a.hidden,a.pool,a.shrink,a.target)
    # TF only reads checkpoint. Disable its GPU allocator before Torch inference.
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    identity=tf_checkpoint_id(a.decom_prefix)
    decom=tf3c_checkpoint(a.decom_prefix,a.device).eval().requires_grad_(False)
    paired=a.target!='low'
    def items(split): return pair_samples(a.dataset/split/'Low',a.dataset/split/'Normal' if paired else None)
    if a.train:
        tr,va=split_train(items('Train'),a.seed,a.val_ratio)
        train(tr,va,decom,cfg,a.model_dir,identity,epochs=a.epochs,batch=a.batch,crop=a.crop,lr=a.lr,seed=a.seed,device=a.device)
    if a.test:
        test(items('Test'),decom,cfg,a.model_dir/'best.pt',a.output,identity,a.device,selected=a.metrics)
if __name__=='__main__':main()
