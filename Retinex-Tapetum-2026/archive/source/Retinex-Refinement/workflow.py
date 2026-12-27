"""Isolated refinement workflow: existing decompositions in, new RGB results out."""
from pathlib import Path
from datetime import datetime
import csv
import hashlib
import json
import shutil
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from model import high_frequency_luminance
from refinement import Refinement

MODELS=("RetinexNet","RetinexNet-3C")

def index_images(folder):
    folder=Path(folder); Image.init()
    supported={e.casefold() for e,f in Image.registered_extensions().items() if f in Image.OPEN}
    files={}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.casefold() in supported:
            key=path.stem.casefold().removesuffix(".png")
            if key in files:raise ValueError("Duplicate image: "+key)
            files[key]=path
    if not files:raise ValueError("No images in "+str(folder))
    return files

def array_tensor(array):
    try:return torch.from_numpy(array.copy())
    except RuntimeError:return torch.tensor(array.tolist())

def read_rgb(path):
    with Image.open(path) as im:
        return array_tensor(np.asarray(im.convert("RGB"))).float().permute(2,0,1)/255.0

def read_hf(path):
    field=np.load(path,allow_pickle=False)
    if field.ndim!=2 or not np.isfinite(field).all():raise ValueError("Invalid signed high frequency: "+str(path))
    return array_tensor(field).float().unsqueeze(0)

def save_rgb(path,tensor):
    x=tensor.detach().cpu().clamp(0,1).mul(255).round().to(torch.uint8).permute(1,2,0).contiguous()
    try:Image.fromarray(x.numpy()).save(path)
    except RuntimeError:Image.frombytes('RGB',(x.shape[1],x.shape[0]),bytes(x.reshape(-1).tolist())).save(path)

def signed_hf(illumination):
    return high_frequency_luminance(illumination.unsqueeze(0)).squeeze(0)

def require_keys(*maps):
    if any(set(m)!=set(maps[0]) for m in maps[1:]):raise ValueError("Image identifiers do not match across paired folders.")

class RefinementPairs(Dataset):
    def __init__(self,decomposition,target_folder,*,branch,split,crop=None,hf_folder=None,image_id=None):
        if branch not in MODELS or split not in ("Train","Test"):raise ValueError("Invalid model or split")
        root=Path(decomposition)
        self.base=index_images(root/"Reconstruction")
        self.illumination=index_images(root/"Illumination")
        self.target=index_images(target_folder)
        require_keys(self.base,self.illumination,self.target)
        self.keys=sorted(self.base);self.crop=crop;self.branch=branch
        if image_id:
            key=Path(image_id).stem.casefold()
            if key not in self.keys:raise FileNotFoundError("Image ID not found: "+key)
            self.keys=[key]
        self.hf_folder=Path(hf_folder) if hf_folder else None
        if self.hf_folder:
            for k in self.keys:
                if not (self.hf_folder/f"{k}_{branch}_signed.npy").is_file():raise FileNotFoundError(f"Signed high-frequency image missing: {k}")
    def __len__(self): return len(self.keys)
    def __getitem__(self,i):
        k=self.keys[i];base=read_rgb(self.base[k]);target=read_rgb(self.target[k])
        hf=signed_hf(read_rgb(self.illumination[k]))
        if self.hf_folder:
            cached=read_hf(self.hf_folder/f"{k}_{self.branch}_signed.npy")
            if cached.shape!=hf.shape or not torch.allclose(cached,hf,atol=2e-6,rtol=1e-5):raise ValueError("Saved high-frequency data does not match current illumination: "+k)
            hf=cached
        if base.shape!=target.shape or base.shape[-2:]!=hf.shape[-2:]:raise ValueError("Unpaired image dimensions: "+k)
        if self.crop:
            h,w=base.shape[-2:]; n=self.crop
            if min(h,w)<n:raise ValueError("Crop exceeds image dimensions: "+k)
            y=random.randrange(h-n+1);x=random.randrange(w-n+1)
            base=base[:,y:y+n,x:x+n];hf=hf[:,y:y+n,x:x+n];target=target[:,y:y+n,x:x+n]
        return k,base,hf,target

def publish(stage,dest):
    stage=Path(stage);dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    backup=None
    if dest.exists():
        backup=dest.with_name(dest.name+"_yedek_"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        dest.rename(backup)
    try:stage.rename(dest)
    except Exception:
        if backup is not None and not dest.exists():backup.rename(dest)
        raise

def stage_dir(dest):
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    stage=dest.with_name(".stage_"+dest.name+"_"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    stage.mkdir();return stage

def train_branch(pairs,checkpoint,*,branch,dataset,target_kind,epochs=120,batch_size=16,crop=48,lr=0.001,seed=42,device="cpu"):
    if not len(pairs):raise ValueError("Empty training split")
    torch.manual_seed(seed);random.seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    model=Refinement().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(pairs,batch_size=batch_size,shuffle=True,generator=generator,num_workers=0)
    destination=Path(checkpoint);stage=stage_dir(destination)
    for epoch in range(epochs):
        model.train();total=0.;n=0
        for _,base,hf,target in loader:
            base,hf,target=[t.to(device) for t in (base,hf,target)]
            opt.zero_grad(set_to_none=True)
            loss=(model(base,hf)["refined"]-target).abs().mean()
            loss.backward(); opt.step();total+=float(loss.detach())*len(base);n+=len(base)
        print(f"{branch} Refinement: {epoch+1}/{epochs} L1={total/n:.6f}",flush=True)
        if (epoch+1)%20==0 or epoch+1==epochs:
            torch.save({'model':model.state_dict(),'branch':branch,'dataset':dataset,'target':target_kind,'epochs':epoch+1,'batch_size':batch_size,'crop':crop,'lr':lr,'seed':seed},stage/'refinement.pt')
    publish(stage,destination)
    return destination/'refinement.pt'

def test_branch(pairs,checkpoint,destination,*,branch,dataset,target_kind,device="cpu"):
    checkpoint=Path(checkpoint)
    if not checkpoint.is_file():raise FileNotFoundError("Train the independent refinement branch first: "+str(checkpoint))
    state=torch.load(checkpoint,map_location=device,weights_only=True)
    if any(state.get(k)!=v for k,v in {'branch':branch,'dataset':dataset,'target':target_kind}.items()):raise ValueError("Refinement checkpoint identity mismatch")
    model=Refinement().to(device);model.load_state_dict(state['model']);model.eval()
    stage=stage_dir(destination)
    for folder in ("Base","High_Frequency","Residual","Refined","Comparison"):(stage/folder).mkdir()
    rows=[]
    with torch.no_grad():
        for key,base,hf,target in pairs:
            out=model(base.unsqueeze(0).to(device),hf.unsqueeze(0).to(device))
            refined=out["refined"].squeeze(0).cpu();residual=out["residual"].squeeze(0).cpu()
            save_rgb(stage/"Base"/f"{key}.png",base)
            save_rgb(stage/"Refined"/f"{key}.png",refined)
            save_rgb(stage/"Residual"/f"{key}.png",(residual/0.16+0.5).clamp(0,1))
            save_rgb(stage/"High_Frequency"/f"{key}.png",(hf/0.10+0.5).clamp(0,1).repeat(3,1,1))
            save_rgb(stage/"Comparison"/f"{key}.png",torch.cat([base,refined,target],dim=2))
            def psnr(x):
                mse=float((x-target).square().mean())
                return -10*np.log10(mse) if mse else float("inf")
            rows.append({'image':key,'Base PSNR':psnr(base),'Refined PSNR':psnr(refined)})
    with (stage/'per_image_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (stage/'report.json').write_text(json.dumps({'branch':branch,'dataset':dataset,'target':target_kind,'images':len(rows),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'target_psnr_base':float(np.mean([r['Base PSNR'] for r in rows])),'target_psnr_refined':float(np.mean([r['Refined PSNR'] for r in rows]))},indent=2))
    publish(stage,destination)
    return destination


def compare_refinement(outputs,target_folder,destination,*,dataset,target_kind,psnr=True,ssim=True,lpips_enabled=True,visual=True,device='cpu'):
    """Matched, held-out evaluation for the two refinement branches."""
    import math
    import pandas as pd
    from PIL import ImageDraw
    from skimage.metrics import structural_similarity
    from IPython.display import display
    metrics=[name for name,on in [('PSNR',psnr),('SSIM',ssim),('LPIPS',lpips_enabled)] if on]
    if not metrics and not visual:return None
    if lpips_enabled:
        import lpips
        perceptual=lpips.LPIPS(net='alex').to(device).eval()
    else:perceptual=None
    target=index_images(target_folder)
    data={branch:{kind:index_images(Path(outputs[branch])/kind) for kind in ('Base','Refined')} for branch in MODELS}
    require_keys(target,*(data[b][k] for b in MODELS for k in ('Base','Refined')))
    stage=stage_dir(destination)
    if visual:(stage/'Visual').mkdir()
    rows=[];baseline=[]
    def values(a,b):
        ans={}
        a=a.astype(np.float32)/255.;b=b.astype(np.float32)/255.
        if psnr:
            e=float(np.mean((a-b)**2));ans['PSNR']=float('inf') if e==0 else -10*math.log10(e)
        if ssim:ans['SSIM']=float(structural_similarity(a,b,data_range=1.,channel_axis=-1))
        if perceptual is not None:
            with torch.no_grad():
                x=array_tensor(a).permute(2,0,1)[None].to(device)*2-1
                y=array_tensor(b).permute(2,0,1)[None].to(device)*2-1
                ans['LPIPS']=float(perceptual(x,y).item())
        return ans
    def image_array(path):
        with Image.open(path) as im:return np.asarray(im.convert('RGB')).copy()
    for key in sorted(target):
        t=image_array(target[key]);h,w=t.shape[:2];m=10;label=110;head=28
        if visual:
            sheet=Image.new('RGB',(label+3*w+4*m,2*h+head+3*m),(245,245,245));draw=ImageDraw.Draw(sheet)
            for k,title in enumerate(('Reference','I_base','Refined')):draw.text((label+m+k*(w+m),m),title,fill=(20,20,20))
        for i,branch in enumerate(MODELS):
            base=image_array(data[branch]['Base'][key]);refined=image_array(data[branch]['Refined'][key])
            if base.shape!=t.shape or refined.shape!=t.shape:raise ValueError('Image dimensions mismatch: '+key)
            rows.append({'image':key,'model':branch,**values(t,refined)})
            baseline.append({'image':key,'model':branch,**values(t,base)})
            if visual:
                y=head+m+i*(h+m);draw.text((m,y+4),branch,fill=(20,20,20))
                for k,im in enumerate((t,base,refined)):sheet.paste(Image.fromarray(im),(label+m+k*(w+m),y))
        if visual:sheet.save(stage/'Visual'/f'{key}.png')
    if metrics:
        frame=pd.DataFrame(rows);base=pd.DataFrame(baseline)
        mean=frame.groupby('model',sort=False)[metrics].mean().reset_index()
        mean.insert(1,'images',len(target))
        mean.to_csv(stage/'mean_metrics.csv',index=False);frame.to_csv(stage/'per_image_metrics.csv',index=False)
        base.groupby('model',sort=False)[metrics].mean().reset_index().to_csv(stage/'baseline_mean_metrics.csv',index=False)
        base.to_csv(stage/'baseline_per_image_metrics.csv',index=False)
        styled=mean.style
        for m in metrics:
            styled=(styled.highlight_min if m=='LPIPS' else styled.highlight_max)(subset=[m],axis=0,props='font-weight:bold;')
        styled=styled.format({m:'{:.4f}' for m in metrics})
        (stage/'mean_metrics.html').write_text(styled.to_html(),encoding='utf-8');display(styled)
        wide=frame.pivot(index='image',columns='model',values=metrics).reindex(columns=pd.MultiIndex.from_product([metrics,MODELS]))
        wide.columns=[f'{metric} | {model}' for metric,model in wide.columns];wide.to_csv(stage/'per_image_comparison.csv')
        styled=wide.style
        for m in metrics:
            styled=(styled.highlight_min if m=='LPIPS' else styled.highlight_max)(subset=[f'{m} | {b}' for b in MODELS],axis=1,props='font-weight:bold;')
        styled=styled.format('{:.4f}');(stage/'per_image_comparison.html').write_text(styled.to_html(),encoding='utf-8');display(styled)
    (stage/'report.json').write_text(json.dumps({'dataset':dataset,'target':target_kind,'images':len(target),'models':list(MODELS),'metrics':metrics,'scope':'Refined versus selected reference, also reporting base for contribution.'},indent=2))
    publish(stage,destination)
    if visual:
        for path in sorted((Path(destination)/'Visual').glob('*.png')):
            print(path.stem)
            with Image.open(path) as im:
                preview=im.copy();preview.thumbnail((1600,1000));display(preview)
    return Path(destination)
