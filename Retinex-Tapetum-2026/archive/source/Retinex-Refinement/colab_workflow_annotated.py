# START — Changed by Murat Delen
# Title: Add independent reconstruction refinement
# Description: Original RetinexNet has no residual refinement. This independent experiment reuses the Retinex-Tapetum residual head with RGB reconstruction and one signed high-frequency map; its frozen decomposition, training, and comparison stages are retained verbatim.
import torch
import torch.nn as nn
import torch.nn.functional as F

def rgb_to_luminance(x):
    """Convert RGB tensors to luminance while leaving single-channel maps unchanged."""
    if x.size(1) == 1:
        return x
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def high_frequency_luminance(x, pool_size=15):
    """Extract local detail by subtracting a blurred luminance map from luminance."""
    y = rgb_to_luminance(x)
    y_low = F.avg_pool2d(y, kernel_size=pool_size, stride=1, padding=pool_size // 2)
    return y - y_low


class DepthwiseSeparableConv(nn.Module):
    """
    Efficient convolution block.

    The depthwise convolution extracts spatial patterns per channel, then the
    1x1 pointwise convolution mixes channels. This keeps the model fast while
    preserving most of the representational power needed for enhancement.
    """

    def __init__(self, in_ch, out_ch, activation=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch),
            nn.Conv2d(in_ch, out_ch, 1),
        ]
        if activation:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    """Residual feature block used to refine features without losing input detail."""

    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            DepthwiseSeparableConv(channels, channels),
            DepthwiseSeparableConv(channels, channels, activation=False),
        )

    def forward(self, x):
        return F.relu(x + self.body(x), inplace=True)


class ChannelGate(nn.Module):
    """Channel attention block that learns which feature channels matter most."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)



class ColorRefinement(nn.Module):
    """
    Residual head that repairs color and fine detail after Retinex reconstruction.

    The tanh output is scaled by 0.08 so this branch makes controlled corrections
    instead of overwriting the physically motivated R * L_t reconstruction.
    """

    def __init__(self, in_ch=13, base=24):
        super().__init__()
        self.net = nn.Sequential(
            DepthwiseSeparableConv(in_ch, base),
            ResidualBlock(base),
            ChannelGate(base),
            nn.Conv2d(base, 3, 3, 1, 1),
        )

    def forward(self, x):
        return 0.08 * torch.tanh(self.net(x))



"""Independent Test 4: residual refinement of an already reconstructed image."""

import torch
from torch import nn




class Refinement(nn.Module):
    """Exactly two inputs: RGB I_base and signed single-channel high frequency.

    The original ColorRefinement architecture is reused; only its input
    width is changed from 13 to 4. With base=128 in the prior full model,
    the refinement head used 64 hidden channels.
    """
    def __init__(self, hidden_channels: int = 64):
        super().__init__()
        # START — Changed by Murat Delen
        # Title: Four-channel refinement input
        # Description: Isolate reconstruction refinement from RGB attention, darkness and spatial amplification.
        # Original Retinex-Tapetum: self.refine_net = ColorRefinement(in_ch=13, base=max(base // 2, 16))
        self.refine_net = ColorRefinement(in_ch=4, base=hidden_channels)
        # END — Changed by Murat Delen

    def forward(self, i_base: torch.Tensor, high_frequency: torch.Tensor):
        if i_base.ndim != 4 or i_base.shape[1] != 3:
            raise ValueError("I_base must be [N, 3, H, W].")
        if high_frequency.ndim != 4 or high_frequency.shape[1] != 1:
            raise ValueError("High frequency must be [N, 1, H, W].")
        if i_base.shape[0] != high_frequency.shape[0] or i_base.shape[2:] != high_frequency.shape[2:]:
            raise ValueError("I_base and high frequency must have matching batch and spatial dimensions.")
        if i_base.device != high_frequency.device or i_base.dtype != high_frequency.dtype:
            raise ValueError("I_base and high frequency must have matching device and dtype.")

        # START — Changed by Murat Delen
        # Title: Two refinement inputs
        # Description: Feed only the reconstructed RGB and signed single-channel structural detail.
        # Original Retinex-Tapetum: refine_input = torch.cat([low, base_enh, T, lambda_map, y_high], dim=1)
        refine_input = torch.cat([i_base, high_frequency], dim=1)
        # END — Changed by Murat Delen
        residual = self.refine_net(refine_input)
        refined = torch.clamp(i_base + residual, 0.0, 1.0)

        return {
            "base": i_base,
            "high_frequency": high_frequency,
            "residual": residual,
            "refined": refined,
        }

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


# Same independent residual model for both branches; only training data and
# saved checkpoint directories differ.
from google.colab import drive
import os, sys, subprocess
from IPython.display import display
ROOT=Path('/content/Retinex-Tapetum-2026')
DRIVE=Path('/content/drive/MyDrive/Retinex-Tapetum-2026')
PRIVATE=Path('/content/drive/MyDrive/RetinexTapetum_2026')
PARTS=DATASET.split(' / ')
TARGET_KIND='Low'
EPOCHS=120; BATCH_SIZE=16; CROP_SIZE=48; LEARNING_RATE=0.001; SEED=42
REF='9440565e3ad89c8fde8900223b4a1de163a81ac6'

def existing(local,remote):
    for p in (local,remote):
        if p.is_dir():return p
    raise FileNotFoundError(f'Neither {local} nor {remote} exists.')

def cache_train_decomposition(branch,dataset,checkpoint):
    tag='1C' if branch=='RetinexNet' else '3C'
    source=ROOT/'research-source'/('RetinexNet-'+tag+'-image-io-'+REF[:8])
    if not (source/'main.py').is_file():
        raise FileNotFoundError('Önce seçilen veri setinde 6.1.1 ve 6.1.2 çalıştırın: '+str(source))
    if not (checkpoint/'Decom'/'checkpoint').is_file():
        raise FileNotFoundError('Önce DecomNet eğitimini tamamlayın: '+str(checkpoint))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((checkpoint/'Decom').glob('*')) if p.is_file()}
    target=ROOT/'_work'/'Refinement'/branch
    target=target.joinpath(*PARTS,'Train')
    fingerprint={'checkpoint':hashes,'images':sorted(index_images(dataset/'Train'/'Low'))}
    report=target/'cache.json'
    if report.is_file() and json.loads(report.read_text())==fingerprint:
        try:
            require_keys(index_images(target/'Reconstruction'),index_images(target/'Illumination'),index_images(dataset/'Train'/'Low'))
            print('Training decomposition cache:',target);return target
        except (ValueError,FileNotFoundError):pass
    stage=stage_dir(target)
    entry='import runpy,sys; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0])["main"](None)'
    env=dict(os.environ,TF_USE_LEGACY_KERAS='1',PYTHONUNBUFFERED='1')
    # Inference only, never re-train or update the DecomNet.
    command=[sys.executable,'-c',entry,str(source/'main.py'),'--phase=test','--dataset='+DATASET,
             '--dataset_root='+str(dataset),'--checkpoint_dir='+str(checkpoint),'--test_dir='+str(dataset/'Train'/'Low'),
             '--save_dir='+str(stage),'--decom=1']
    from collections import deque
    tail=deque(maxlen=35)
    with subprocess.Popen(command,cwd=source,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
        for line in proc.stdout:
            tail.append(line.rstrip())
        if proc.wait()!=0:raise RuntimeError('Frozen DecomNet inference failed:\n'+'\n'.join(tail))
    require_keys(index_images(stage/'Reconstruction'),index_images(stage/'Illumination'),index_images(dataset/'Train'/'Low'))
    # Only this experiment's temporary, newly generated files are pruned.
    for folder in ('Input','Reflectance','Comparison'):
        if (stage/folder).is_dir():shutil.rmtree(stage/folder)
    (stage/'cache.json').write_text(json.dumps(fingerprint,indent=2))
    publish(stage,target);return target

def copy_verified(source,dest):
    stage=stage_dir(dest)
    shutil.copytree(source,stage,dirs_exist_ok=True)
    def inventory(p):return {str(f.relative_to(p)):(f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest()) for f in p.rglob('*') if f.is_file()}
    if inventory(source)!=inventory(stage):raise RuntimeError('Driver kayıt doğrulaması başarısız.')
    publish(stage,dest)

if RUN_TRAIN or RUN_TEST:
    if not Path('/content/drive/MyDrive').is_dir():drive.mount('/content/drive')
    dataset=existing(ROOT.joinpath('datasets',*PARTS),DRIVE.joinpath('datasets',*PARTS))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if RUN_TRAIN:
        if device!='cuda' or 'T4' not in torch.cuda.get_device_name(0):raise RuntimeError('T4 GPU seçin.')
    # Preflight both branches before writing any result.
    runs=[]
    for branch in MODELS:
        decom_checkpoint=PRIVATE.joinpath('models',branch,*PARTS,'checkpoints')
        if not (decom_checkpoint/'Decom'/'checkpoint').is_file():
            decom_checkpoint=ROOT.joinpath('models',branch,*PARTS,'checkpoints')
        if RUN_TRAIN and not (decom_checkpoint/'Decom'/'checkpoint').is_file():
            raise FileNotFoundError('Önce DecomNet eğitimi: '+str(decom_checkpoint))
        model_root=PRIVATE/'models' if SAVE_TO_DRIVE else ROOT/'models'
        checkpoint=model_root.joinpath(branch+'-Refinement',*PARTS,'checkpoints')
        if not RUN_TRAIN and RUN_TEST and not (checkpoint/'refinement.pt').is_file():raise FileNotFoundError('Önce Refinement eğitimi: '+str(checkpoint))
        test_root=None
        if RUN_TEST:
            test_root=existing(ROOT.joinpath('tests','1-DecomNet',branch,*PARTS,'Test'),DRIVE.joinpath('tests','1-DecomNet',branch,*PARTS,'Test'))
            require_keys(index_images(test_root/'Reconstruction'),index_images(test_root/'Illumination'),index_images(dataset/'Test'/TARGET_KIND))
        runs.append((branch,decom_checkpoint,checkpoint,test_root))
    outputs={}
    for branch,decom_checkpoint,checkpoint,test_root in runs:
        if RUN_TRAIN:
            train_root=cache_train_decomposition(branch,dataset,decom_checkpoint)
            train_data=RefinementPairs(train_root,dataset/'Train'/TARGET_KIND,branch=branch,split='Train',crop=CROP_SIZE)
            train_branch(train_data,checkpoint,branch=branch,dataset=DATASET,target_kind=TARGET_KIND,epochs=EPOCHS,batch_size=BATCH_SIZE,crop=CROP_SIZE,lr=LEARNING_RATE,seed=SEED,device=device)
        if RUN_TEST:
            # Read previously computed signed high-frequency maps if available.
            loc=ROOT.joinpath('tests','1-DecomNet','compare','RetinexNet-vs-RetinexNet-3C',*PARTS,'Test','Illumination_High_Frequency')
            rem=DRIVE.joinpath('tests','1-DecomNet','compare','RetinexNet-vs-RetinexNet-3C',*PARTS,'Test','Illumination_High_Frequency')
            hf_folder=next((p for p in (loc,rem) if p.is_dir() and all((p/f'{k}_{branch}_signed.npy').is_file() for k in index_images(test_root/'Reconstruction'))),None)
            test_data=RefinementPairs(test_root,dataset/'Test'/TARGET_KIND,branch=branch,split='Test',hf_folder=hf_folder)
            output=Path(OUTPUT_ROOT).joinpath(branch,*PARTS,'Test')
            test_branch(test_data,checkpoint/'refinement.pt',output,branch=branch,dataset=DATASET,target_kind=TARGET_KIND,device=device)
            if SAVE_TO_DRIVE:copy_verified(output,Path(DRIVE_OUTPUT_ROOT).joinpath(branch,*PARTS,'Test'))
            print(branch,json.loads((output/'report.json').read_text()))
            outputs[branch]=output
    if RUN_TEST and any((VISUAL_COMPARISON,CALCULATE_PSNR,CALCULATE_SSIM,CALCULATE_LPIPS)):
        if CALCULATE_LPIPS:
            import importlib.util
            if importlib.util.find_spec('lpips') is None:subprocess.run([sys.executable,'-m','pip','install','-q','lpips'],check=True)
        compare_path=Path(OUTPUT_ROOT).joinpath('compare','RetinexNet-vs-RetinexNet-3C',*PARTS,'Test')
        compare_refinement(outputs,dataset/'Test'/TARGET_KIND,compare_path,dataset=DATASET,target_kind=TARGET_KIND,
                           psnr=CALCULATE_PSNR,ssim=CALCULATE_SSIM,lpips_enabled=CALCULATE_LPIPS,visual=VISUAL_COMPARISON,device=device)
        if SAVE_TO_DRIVE:copy_verified(compare_path,Path(DRIVE_OUTPUT_ROOT).joinpath('compare','RetinexNet-vs-RetinexNet-3C',*PARTS,'Test'))
else:print('Refinement hazır. Eğitim ve/veya test kutularını seçin.')
# END — Changed by Murat Delen
