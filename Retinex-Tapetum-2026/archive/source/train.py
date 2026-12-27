"""Train paired original images with epoch-boundary resume and Train-only validation."""
import argparse
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import random
import os
import tempfile
import errno

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from config import TrainConfig, VARIANTS
from dataset import RetinexDataset
from model_signed import create_model
from losses import total_loss_fn, simple_loss_fn
from metrics import image_metrics

def split_train(dataset, ratio, seed):
    if dataset.split!="Train" or not dataset.paired:
        raise ValueError("Only paired Train is eligible for fitting and validation.")
    if len(dataset)<2:
        raise ValueError("At least two Train pairs are required.")
    indices=list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    n=min(len(indices)-1,max(1,round(len(indices)*ratio)))
    return sorted(indices[n:]),sorted(indices[:n])

def file_digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def train_manifest(dataset, train_indices, val_indices):
    return {"pairs":[{"name":name,"low_sha256":file_digest(dataset.low[name]),
                      "normal_sha256":file_digest(dataset.normal[name])} for name in dataset.names],
            "train_names":[dataset.names[i] for i in train_indices],
            "validation_names":[dataset.names[i] for i in val_indices]}

class PairedCrops(Dataset):
    """Synchronized deterministic crop, flips and rotation; input files untouched."""
    def __init__(self,dataset,indices,crop_size,seed,epoch):
        self.dataset,self.indices,self.crop_size=dataset,indices,crop_size
        self.seed,self.epoch=seed,epoch

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,i):
        item=self.dataset[self.indices[i]]
        low,normal=item["low"],item["normal"]
        size=self.crop_size
        h,w=low.shape[-2:]
        if h<size or w<size:
            new_size=(max(h,size),max(w,size))
            low,normal=[F.interpolate(x.unsqueeze(0),size=new_size,mode="bilinear",align_corners=False).squeeze(0) for x in (low,normal)]
        h,w=low.shape[-2:]
        rng=random.Random(f"{self.seed}:{self.epoch}:{self.indices[i]}")
        y,x=rng.randrange(h-size+1),rng.randrange(w-size+1)
        low,normal=[v[:,y:y+size,x:x+size] for v in (low,normal)]
        if rng.random()<.5:
            low,normal=[v.flip(-1) for v in (low,normal)]
        if rng.random()<.5:
            low,normal=[v.flip(-2) for v in (low,normal)]
        k=rng.randrange(4)
        low,normal=[torch.rot90(v,k,(-2,-1)) for v in (low,normal)]
        return low,normal

def choose_device(device):
    if device=="auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)

def build_perceptual(cfg,device):
    if cfg.lpips_weight==0:
        return None
    try:
        import lpips
    except ImportError as exc:
        raise RuntimeError("Install lpips explicitly, or choose an explicit zero LPIPS weight.") from exc
    cached=Path(torch.hub.get_dir())/"checkpoints"/"alexnet-owt-7be5be79.pth"
    if not cached.is_file() and not cfg.allow_lpips_download:
        raise RuntimeError("AlexNet weights are not cached. Explicitly allow pretrained LPIPS weight download or choose zero LPIPS weight.")
    model=lpips.LPIPS(net="alex").to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model

def seed_epoch(seed,epoch):
    random.seed(seed+epoch)
    torch.manual_seed(seed+epoch)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed+epoch)

def atomic_save(value,path):
    """Create an immutable checkpoint; never replace an earlier epoch."""
    path=Path(path)
    if path.exists():
        raise FileExistsError(path)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".epoch-",suffix=".tmp")
    os.close(fd)
    try:
        torch.save(value,tmp)
        # Exclusive creation protects against accidentally overwriting another run.
        try:
            os.link(tmp,path)
        except OSError as exc:
            # Some mounted drives do not support hard links. Serialize the
            # same-epoch rename with an exclusive lock; never overwrite.
            if exc.errno not in (errno.EOPNOTSUPP,errno.ENOSYS,errno.EPERM,errno.EXDEV):
                raise
            lock=path.with_suffix(".lock")
            lock.mkdir()
            try:
                if path.exists():
                    raise FileExistsError(path)
                os.rename(tmp,path)
            finally:
                lock.rmdir()
    finally:
        Path(tmp).unlink(missing_ok=True)

def load_checkpoint(path):
    return torch.load(path,map_location="cpu",weights_only=True)

def latest_checkpoint(run_dir):
    paths=sorted(Path(run_dir).glob("epoch-*.pt"))
    return paths[-1] if paths else None

def evaluate_validation(model,dataset,indices,device):
    model.eval()
    rows=[]
    with torch.no_grad():
        for i in indices:
            sample=dataset[i]
            low,normal=[sample[k].unsqueeze(0).to(device) for k in ("low","normal")]
            rows.append(image_metrics(model(low)["enhanced"],normal))
    return {k:sum(r[k] for r in rows)/len(rows) for k in ("psnr","ssim")}

def train(cfg, *, resume=True, stop_after=None):
    cfg.validate()
    if stop_after is not None and not (1<=stop_after<=cfg.epochs):
        raise ValueError("stop_after must be within the original schedule.")
    root,run=Path(cfg.dataset_root).resolve(),Path(cfg.run_dir).resolve()
    if run==root or root in run.parents or run in root.parents:
        raise ValueError("Run directory must be separate from the dataset tree.")
    if (root/"intervention-manifest.json").exists():
        raise ValueError("Reference-assisted diagnostic datasets must not be used for fitting.")
    dataset=RetinexDataset(root,"Train",paired=True)
    train_indices,val_indices=split_train(dataset,cfg.val_ratio,cfg.split_seed)
    manifest=train_manifest(dataset,train_indices,val_indices)
    settings=cfg.experiment_settings()
    device=choose_device(cfg.device)
    source_dir=Path(__file__).resolve().parent
    source_hashes={name:file_digest(source_dir/name) for name in ("model.py","model_signed.py","config.py","dataset.py","losses.py","train.py","metrics.py")}
    if cfg.variant.startswith("refine-"):
        source_hashes["model_refinement.py"]=file_digest(source_dir/"model_refinement.py")
    compatibility={"settings":settings,"manifest":manifest,"device_type":device.type,"torch_version":str(torch.__version__),"source_hashes":source_hashes}
    prior=latest_checkpoint(run)
    if run.exists() and any(run.iterdir()) and (not resume or prior is None):
        raise FileExistsError("Use a fresh run directory for a new experiment.")
    previous=load_checkpoint(prior) if prior else None
    if previous and previous["compatibility"]!=compatibility:
        raise ValueError("Checkpoint settings, Train content or split are incompatible.")
    perceptual=build_perceptual(cfg,device)
    seed_epoch(cfg.seed,0)
    model=create_model(cfg.variant,cfg.base,cfg.lambda_max).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg.learning_rate,betas=(.9,.999))
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg.epochs,eta_min=cfg.min_lr)
    history=[]
    if previous:
        model.load_state_dict(previous["model"],strict=True)
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        history=previous["history"]
    start=len(history)+1
    run.mkdir(parents=True,exist_ok=True)
    best_epoch=max(history,key=lambda row:row["val"]["psnr"])["epoch"] if history else 0
    if history and history[-1]["epoch"]-best_epoch>=cfg.patience:
        return history
    for epoch in range(start,(stop_after or cfg.epochs)+1):
        seed_epoch(cfg.seed,epoch)
        generator=torch.Generator().manual_seed(cfg.seed+epoch)
        loader=DataLoader(PairedCrops(dataset,train_indices,cfg.crop_size,cfg.seed,epoch),
                          batch_size=cfg.batch_size,shuffle=True,generator=generator,num_workers=0)
        model.train()
        total=0.0
        for low,normal in loader:
            low,normal=low.to(device),normal.to(device)
            optimizer.zero_grad(set_to_none=True)
            output=model(low,normal)
            loss,_=simple_loss_fn(output,low,normal) if cfg.objective=="simple" else total_loss_fn(output,low,normal,perceptual,cfg.lpips_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip)
            optimizer.step()
            total+=loss.item()*low.shape[0]
        validation=evaluate_validation(model,dataset,val_indices,device)
        lr=optimizer.param_groups[0]["lr"]
        scheduler.step()
        history.append({"epoch":epoch,"train_loss":total/len(train_indices),"val":validation,"lr":lr})
        best_epoch=max(history,key=lambda row:row["val"]["psnr"])["epoch"]
        atomic_save({"format":"retinex-tapetum-2026-v1","compatibility":compatibility,
                     "epoch":epoch,"best_epoch":best_epoch,"model":model.state_dict(),
                     "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
                     "history":history},run/f"epoch-{epoch:06d}.pt")
        if epoch-best_epoch>=cfg.patience:
            break
    return history

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root",required=True)
    p.add_argument("--run-dir",required=True)
    p.add_argument("--variant",choices=VARIANTS,default="full")
    p.add_argument("--epochs",type=int,default=120)
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--crop-size",type=int,default=256)
    p.add_argument("--base",type=int,default=128)
    p.add_argument("--learning-rate",type=float,default=0.00046948014087030786)
    p.add_argument("--min-lr",type=float,default=2.12826357198832e-05)
    p.add_argument("--lpips-weight",type=float,default=.08)
    p.add_argument("--objective",choices=("full","simple"),default="full")
    p.add_argument("--allow-lpips-download",action="store_true")
    p.add_argument("--device",default="auto")
    p.add_argument("--new-run",action="store_true")
    p.add_argument("--stop-after",type=int)
    p.add_argument("--start",action="store_true",help="Explicitly start or resume the experiment.")
    args=vars(p.parse_args())
    start=args.pop("start");resume=not args.pop("new_run");stop=args.pop("stop_after")
    if not start:
        p.error("Training requires --start. No experiment was started.")
    print(json.dumps(train(TrainConfig(**args),resume=resume,stop_after=stop),indent=2))

if __name__=="__main__":
    main()
