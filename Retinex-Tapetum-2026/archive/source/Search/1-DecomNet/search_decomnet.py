"""Stage 1: independently train/search only DecomNet on paired Train images.
No Tapetum, auxiliary signals or reconstruction refinement; no Test access.
"""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import sys
SOURCE_ROOT=Path(__file__).resolve().parents[2]
if str(SOURCE_ROOT) not in sys.path:sys.path.insert(0,str(SOURCE_ROOT))
import json,math
import torch
from torch.utils.data import DataLoader
from model import DecomNet,rgb_to_luminance
from model_decomnet_rgb import RetinexNetRGBDecom
from losses import charbonnier_loss,illumination_smoothness_loss
from dataset import RetinexDataset
from train import (split_train,train_manifest,PairedCrops,seed_epoch,choose_device,
                   atomic_save,latest_checkpoint,load_checkpoint,file_digest)
from metrics import image_metrics
from PIL import Image
import torch.nn.functional as F

@dataclass(frozen=True)
class DecomSearchConfig:
    dataset_root:str
    run_dir:str
    base:int=64
    epochs:int=120
    batch_size:int=16
    crop_size:int=48
    learning_rate:float=.001
    min_lr:float=.0001
    seed:int=42
    split_seed:int=42
    val_ratio:float=.10
    w_recon_low:float=1.00
    w_recon_high:float=1.0
    w_reflect:float=.01
    w_smooth_low:float=.1
    w_smooth_high:float=.1
    loss_profile:str="retinexnet-code"
    w_cross_low:float=.001
    w_cross_high:float=.001
    architecture:str="retinexnet-rgb"
    device:str="auto"

    def validate(self):
        if min(self.base,self.epochs,self.batch_size,self.crop_size)<1 or self.crop_size<2 or not 0<self.val_ratio<1 or not 0<self.min_lr<=self.learning_rate:raise ValueError("Invalid DecomNet configuration")
        if self.architecture not in ("legacy","retinexnet-rgb","retinexnet-single") or (self.architecture.startswith("retinexnet-") and self.base!=64):raise ValueError("RetinexNet architecture has exactly 64 channels")
        if self.loss_profile not in PROFILES:raise ValueError("Unknown decomposition loss profile")
        if self.loss_profile=="tapetum-five" and (self.w_cross_low or self.w_cross_high):raise ValueError("Five-term profile excludes cross reconstruction")
        if any(not math.isfinite(getattr(self,k)) or getattr(self,k)<0 for k in ALL_WEIGHT_KEYS):raise ValueError("Nonnegative finite loss weights required")
        if self.w_recon_low<=0 or self.w_recon_high<=0:raise ValueError("Both reconstruction anchors must stay positive")
        return self

WEIGHT_KEYS=("w_recon_low","w_recon_high","w_reflect","w_smooth_low","w_smooth_high")
LOSS_KEYS=("recon_low","recon_high","reflect","smooth_low","smooth_high")
ALL_WEIGHT_KEYS=WEIGHT_KEYS+("w_cross_low","w_cross_high")
ALL_LOSS_KEYS=LOSS_KEYS+("cross_low","cross_high")
PROFILES=("tapetum-five","retinexnet-paper","retinexnet-code")

def profile_config(cfg,profile):
    if profile not in PROFILES:raise ValueError("Unknown decomposition profile")
    if profile=="tapetum-five":return replace(cfg,loss_profile=profile,w_recon_low=1.,w_recon_high=.85,w_reflect=.06,w_smooth_low=.08,w_smooth_high=.08,w_cross_low=0.,w_cross_high=0.)
    return replace(cfg,loss_profile=profile,w_recon_low=1.,w_recon_high=1.,w_reflect=.001 if profile=="retinexnet-paper" else .01,w_smooth_low=.1,w_smooth_high=.1,w_cross_low=.001,w_cross_high=.001)
# A fixed reference score for comparing different training weights. This is
# a provisional proxy, NOT a proof of physically unique R/L decomposition.
REFERENCE=(1.0,.85,.06,.08,.08)
RETINEX_CODE_REFERENCE=(1.,1.,.01,.1,.1,.001,.001)

def _reflect_guided_smooth(L,R,pooled):
    """RGB-extension of RetinexNet structure-aware smoothness, no copied upstream code."""
    if not pooled:
        return illumination_smoothness_loss(L,R)
    # Reproduce the mathematical 2x2 forward differences with SAME zero boundary,
    # then local 3x3 averaging of the reflectance gradient (author-code profile).
    def gradients(t):
        padded=F.pad(t,(0,1,0,1))
        dx=(padded[:,:,1:,1:]-padded[:,:,1:,:-1]).abs()
        dy=(padded[:,:,1:,1:]-padded[:,:,:-1,1:]).abs()
        return dx,dy
    a,b=gradients(L);g,h=gradients(.2989*R[:,0:1]+.587*R[:,1:2]+.114*R[:,2:3])
    g=F.avg_pool2d(g,3,stride=1,padding=1,count_include_pad=False)
    h=F.avg_pool2d(h,3,stride=1,padding=1,count_include_pad=False)
    return (a*torch.exp(-10*g)+b*torch.exp(-10*h)).mean()

def components(model,low,normal,profile="tapetum-five"):
    if profile not in PROFILES:raise ValueError("Unknown profile")
    rl,ll=model(low);rh,lh=model(normal)
    il,ih=rl*ll,rh*lh
    if profile=="tapetum-five":
        values=dict(recon_low=charbonnier_loss(il,low),recon_high=charbonnier_loss(ih,normal),
                    reflect=F.l1_loss(rl,rh),smooth_low=illumination_smoothness_loss(ll,low),
                    smooth_high=illumination_smoothness_loss(lh,normal))
    else:
        pooled=profile=="retinexnet-code"
        values=dict(recon_low=F.l1_loss(il,low),recon_high=F.l1_loss(ih,normal),
                    reflect=F.l1_loss(rl,rh),smooth_low=_reflect_guided_smooth(ll,rl,pooled),
                    smooth_high=_reflect_guided_smooth(lh,rh,pooled),
                    cross_low=F.l1_loss(rh*ll,low),cross_high=F.l1_loss(rl*lh,normal))
    return values,il,ih

def objective(values,cfg):
    return sum(getattr(cfg,w)*values[k] for w,k in zip(ALL_WEIGHT_KEYS,ALL_LOSS_KEYS) if k in values)

def validation(model,dataset,indices,device,profile="tapetum-five"):
    model.eval();rows=[]
    with torch.no_grad():
        for i in indices:
            item=dataset[i];lo,hi=[item[k].unsqueeze(0).to(device) for k in ("low","normal")]
            parts,il,ih=components(model,lo,hi)
            row={k:float(v.item()) for k,v in parts.items()}
            row.update(psnr_low=image_metrics(il,lo)["psnr"],psnr_high=image_metrics(ih,hi)["psnr"])
            if profile!="tapetum-five":
                trained,_,_=components(model,lo,hi,profile)
                row.update({"profile_"+k:float(v.item()) for k,v in trained.items()})
            rows.append(row)
    metrics={k:sum(r[k] for r in rows)/len(rows) for k in rows[0]}
    metrics["fixed_reference_score"]=sum(w*metrics[k] for w,k in zip(REFERENCE,LOSS_KEYS))
    if profile=="retinexnet-code":
        metrics["retinexnet_reference_score"]=sum(w*metrics["profile_"+k] for w,k in zip(RETINEX_CODE_REFERENCE,ALL_LOSS_KEYS))
    return metrics

def fit(cfg,*,start=False):
    if not start:raise ValueError("Explicit start required")
    cfg.validate()
    root,run=Path(cfg.dataset_root).resolve(),Path(cfg.run_dir).resolve()
    if root==run or root in run.parents or run in root.parents:raise ValueError("Separate run and dataset trees")
    if (root/"intervention-manifest.json").exists():raise ValueError("Diagnostic dataset not eligible")
    dataset=RetinexDataset(root,"Train",paired=True)
    train_ids,val_ids=split_train(dataset,cfg.val_ratio,cfg.split_seed)
    device=choose_device(cfg.device)
    settings=asdict(cfg);[settings.pop(k) for k in ("dataset_root","run_dir","device")]
    files=("search_decomnet.py","model.py","model_decomnet_rgb.py","losses.py","config.py","dataset.py","train.py","metrics.py")
    compatibility=dict(settings=settings,manifest=train_manifest(dataset,train_ids,val_ids),
                       source_hashes={n:file_digest(Path(__file__) if n=="search_decomnet.py" else SOURCE_ROOT/n) for n in files},
                       device_type=device.type,torch_version=str(torch.__version__))
    seed_epoch(cfg.seed,0);model=(RetinexNetRGBDecom(1 if cfg.architecture=="retinexnet-single" else 3) if cfg.architecture.startswith("retinexnet-") else DecomNet(base=cfg.base)).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=cfg.learning_rate)
    sched=(torch.optim.lr_scheduler.LambdaLR(opt, lambda epoch: 1.0 if epoch<20 else cfg.min_lr/cfg.learning_rate)
           if cfg.loss_profile=="retinexnet-code" else torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg.epochs,eta_min=cfg.min_lr))
    prior=latest_checkpoint(run);history=[]
    if prior:
        saved=load_checkpoint(prior)
        if saved.get("format")!="decomnet-stage1-v1" or saved["compatibility"]!=compatibility:raise ValueError("Incompatible DecomNet checkpoint; use another run")
        model.load_state_dict(saved["model"]);opt.load_state_dict(saved["optimizer"]);sched.load_state_dict(saved["scheduler"]);history=saved["history"]
    elif run.exists() and any(run.iterdir()):raise FileExistsError("Use fresh run directory")
    run.mkdir(parents=True,exist_ok=True)
    for epoch in range(len(history)+1,cfg.epochs+1):
        seed_epoch(cfg.seed,epoch);model.train();total=0.
        loader=DataLoader(PairedCrops(dataset,train_ids,cfg.crop_size,cfg.seed,epoch),batch_size=cfg.batch_size,shuffle=True,generator=torch.Generator().manual_seed(cfg.seed+epoch),num_workers=0)
        for lo,hi in loader:
            lo,hi=lo.to(device),hi.to(device);opt.zero_grad(set_to_none=True)
            parts,_,_=components(model,lo,hi,cfg.loss_profile);loss=objective(parts,cfg)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite DecomNet loss")
            loss.backward()
            if cfg.loss_profile!="retinexnet-code":torch.nn.utils.clip_grad_norm_(model.parameters(),3.0)
            opt.step();total+=loss.item()*lo.shape[0]
        val=validation(model,dataset,val_ids,device,cfg.loss_profile);sched.step()
        history.append(dict(epoch=epoch,train_loss=total/len(train_ids),val=val))
        score="retinexnet_reference_score" if cfg.loss_profile=="retinexnet-code" else "fixed_reference_score"
        best=min(history,key=lambda r:r["val"][score])["epoch"]
        print(f"{cfg.architecture} epoch {epoch}/{cfg.epochs} | train {history[-1]['train_loss']:.6f} | validation {val[score]:.6f}",flush=True)
        atomic_save(dict(format="decomnet-stage1-v1",compatibility=compatibility,epoch=epoch,best_epoch=best,
                         model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=history),run/f"epoch-{epoch:06d}.pt")
    return history

def search_decomnet(cfg,candidates,*,start=False):
    if not start:raise ValueError("Explicit start required")
    valid=set(ALL_WEIGHT_KEYS)|{"loss_profile","base","learning_rate","min_lr","batch_size","crop_size"}
    if not candidates or any(not isinstance(c,dict) or set(c)-valid for c in candidates):raise ValueError("Provide reviewed DecomNet candidates only")
    rows=[]
    for i,c in enumerate(candidates,1):
        overrides=dict(c)
        selected=profile_config(cfg,overrides.pop("loss_profile")) if "loss_profile" in overrides else cfg
        trial=replace(selected,**overrides,run_dir=str(Path(cfg.run_dir)/f"candidate-{i:03d}"))
        h=fit(trial,start=True);score="retinexnet_reference_score" if trial.loss_profile=="retinexnet-code" else "fixed_reference_score"
        best=min(h,key=lambda r:r["val"][score])
        rows.append(dict(candidate_id=i,candidate=c,loss_profile=trial.loss_profile,architecture=trial.architecture,weights={k:getattr(trial,k) for k in ALL_WEIGHT_KEYS},best_epoch=best["epoch"],validation=best["val"]))
    result={"stage":"DecomNet","selection":"fixed five-term validation proxy (lower better); not unique decomposition ground truth","reference_weights":dict(zip(WEIGHT_KEYS,REFERENCE)),"records":rows}
    (Path(cfg.run_dir)/"decomnet-search.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

def search_retinex_pair(cfg,candidates=None,*,start=False):
    """Matched one- and three-channel experiment; candidate weights shared."""
    if not start:raise ValueError("Explicit start required")
    if cfg.loss_profile!="retinexnet-code" or cfg.base!=64:
        raise ValueError("Pair comparison uses fixed author-code objective and 64-channel internal width")
    candidates=[{}] if candidates is None else candidates
    if not candidates or any(not isinstance(c,dict) or set(c)-set(ALL_WEIGHT_KEYS) for c in candidates):
        raise ValueError("Only shared loss weight candidates allowed in this comparison")
    records=[]
    for i,c in enumerate(candidates,1):
        for architecture in ("retinexnet-single","retinexnet-rgb"):
            trial=replace(cfg,**c,architecture=architecture,run_dir=str(Path(cfg.run_dir)/f"candidate-{i:03d}"/architecture))
            h=fit(trial,start=True);best=min(h,key=lambda r:r["val"]["retinexnet_reference_score"])
            records.append(dict(candidate_id=i,illumination_channels=1 if architecture=="retinexnet-single" else 3,
                                architecture=architecture,weights={k:getattr(trial,k) for k in ALL_WEIGHT_KEYS},
                                best_epoch=best["epoch"],validation=best["val"]))
    result={"stage":"DecomNet","controlled_variable":"illumination output channels 1 vs 3",
            "loss_profile":"retinexnet-code","selection":"fixed original author-code objective on common validation pairs; individual terms and cross recon metrics reported","records":records}
    (Path(cfg.run_dir)/"retinex-channel-search.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

def export_validation_maps(cfg,trial_run,output_dir,*,limit=None):
    """Export only frozen Train-held-out samples, no Test access or color rescaling."""
    root=Path(cfg.dataset_root).resolve();out=Path(output_dir).resolve()
    if out==root or root in out.parents or out in root.parents:raise ValueError("Separate visual output and dataset")
    latest=latest_checkpoint(trial_run)
    if latest is None:raise FileNotFoundError("No trained checkpoint")
    final=load_checkpoint(latest)
    if final["epoch"]!=cfg.epochs:raise ValueError("Complete requested training before best-epoch comparison")
    state=load_checkpoint(Path(trial_run)/f"epoch-{final['best_epoch']:06d}.pt")
    settings=state["compatibility"]["settings"]
    ds=RetinexDataset(root,"Train",paired=True)
    ids,val_ids=split_train(ds,settings["val_ratio"],settings["split_seed"])
    if train_manifest(ds,ids,val_ids)!=state["compatibility"]["manifest"]:raise ValueError("Train split or source changed")
    model=RetinexNetRGBDecom(1 if settings["architecture"]=="retinexnet-single" else 3).to(choose_device(cfg.device))
    model.load_state_dict(state["model"],strict=True);model.eval()
    if out.exists():raise FileExistsError("Visual output exists; preserve prior results")
    out.mkdir(parents=True)
    def save(x,p):
        a=(x.detach().cpu()[0].clamp(0,1)*255).round().to(torch.uint8)
        if a.shape[0]==1:
            img=Image.frombytes("L",(a.shape[2],a.shape[1]),bytes(a.flatten().tolist()))
        else:
            img=Image.frombytes("RGB",(a.shape[2],a.shape[1]),bytes(a.permute(1,2,0).contiguous().flatten().tolist()))
        img.save(p)
    for name in (f"{role}/{kind}" for role in ("Low","Normal") for kind in ("Input","Reflectance","Illumination","Reconstruction")):
        (out/name).mkdir(parents=True)
    selected=val_ids if limit is None else val_ids[:limit]
    with torch.no_grad():
        for idx in selected:
            item=ds[idx]
            for name,role in (("Low","low"),("Normal","normal")):
                inp=item[role].unsqueeze(0).to(next(model.parameters()).device)
                r,l=model(inp)
                save(inp,out/name/"Input"/(item["name"]+".png"))
                save(r*l,out/name/"Reconstruction"/(item["name"]+".png"))
                save(r,out/name/"Reflectance"/(item["name"]+".png"))
                save(l,out/name/"Illumination"/(item["name"]+".png"))
    manifest={"architecture":settings["architecture"],"selected_checkpoint_epoch":state["epoch"],
              "dataset_split":"Train-held-out validation","samples":[ds.names[i] for i in selected],"visualization":"native channel count, quantized PNG without min-max rescaling"}
    (out/"visual_manifest.json").write_text(json.dumps(manifest,indent=2))
    return manifest

def comparison_contact_sheets(single_dir,rgb_dir,output_dir):
    """Aligned visual grids: same sample, source, R/L and R*L for both models."""
    from PIL import ImageDraw
    directories=[Path(single_dir),Path(rgb_dir)]
    manifests=[json.loads((p/"visual_manifest.json").read_text()) for p in directories]
    if manifests[0]["samples"]!=manifests[1]["samples"]:raise ValueError("Visual samples differ")
    out=Path(output_dir)
    if out.exists():raise FileExistsError("Preserve prior comparison output")
    out.mkdir(parents=True)
    kinds=["Input","Reflectance","Illumination","Reconstruction"]
    for role in ("Low","Normal"):
        (out/role).mkdir()
        for name in manifests[0]["samples"]:
            fname=name+".png"
            panels=[]
            for d in directories:
                panels.append([Image.open(d/role/kind/fname).convert("RGB") for kind in kinds])
            w,h=panels[0][0].size
            if any(im.size!=(w,h) for row in panels for im in row):raise ValueError("Image size mismatch")
            margin=8;label_height=32
            sheet=Image.new("RGB",(4*w+5*margin,2*(h+label_height)+3*margin),(245,245,245))
            draw=ImageDraw.Draw(sheet)
            for row,items in enumerate(panels):
                for col,im in enumerate(items):
                    x=margin+col*(w+margin);y=margin+row*(h+label_height+margin)
                    name_model="RetinexNet 1ch" if row==0 else "RetinexTapetum 3ch"
                    draw.text((x,y+4),name_model+" | "+kinds[col],fill=(20,20,20))
                    sheet.paste(im,(x,y+label_height))
            sheet.save(out/role/fname)
    return {"sample_count":len(manifests[0]["samples"]),"sets":["Low","Normal"],"source":"Train-held-out validation"}
