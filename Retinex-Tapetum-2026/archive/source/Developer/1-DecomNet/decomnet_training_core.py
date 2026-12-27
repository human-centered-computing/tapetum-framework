"""Developer-only controlled training wrapper, diagnostic variants explicitly labelled."""
import search_decomnet as research_source
from search_decomnet import *

def fit(cfg,*,start=False,allow_reference_assisted=False):
    if not start:raise ValueError("Explicit start required")
    cfg.validate()
    root,run=Path(cfg.dataset_root).resolve(),Path(cfg.run_dir).resolve()
    if root==run or root in run.parents or run in root.parents:raise ValueError("Separate run and dataset trees")
    diagnostic=(root/"intervention-manifest.json").exists()
    if diagnostic and not allow_reference_assisted:raise ValueError("Explicit reference-assisted training permission required")
    dataset=RetinexDataset(root,"Train",paired=True)
    train_ids,val_ids=split_train(dataset,cfg.val_ratio,cfg.split_seed)
    device=choose_device(cfg.device)
    settings=asdict(cfg);[settings.pop(k) for k in ("dataset_root","run_dir","device")]
    files=("search_decomnet.py","model.py","model_decomnet_rgb.py","losses.py","config.py","dataset.py","train.py","metrics.py")
    compatibility=dict(diagnostic_reference_assisted=diagnostic,developer_training_core_sha256=file_digest(Path(__file__)),settings=settings,manifest=train_manifest(dataset,train_ids,val_ids),
                       source_hashes={n:file_digest(Path(research_source.__file__) if n=="search_decomnet.py" else SOURCE_ROOT/n) for n in files},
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
