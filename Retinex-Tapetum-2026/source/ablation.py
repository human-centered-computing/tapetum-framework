"""Separate trained architectural factorial runs and reference-assisted diagnostic."""
from dataclasses import replace
from pathlib import Path
import torch
from config import TRAINED_ABLATION
from train import train
from dataset import RetinexDataset
from evaluate import load_trained_model
from intervention import mix_channels, channel_mae_8bit

def trained_plan(cfg):
    """Four independent fixed-epoch runs (disable early stopping for matched schedule)."""
    return [replace(cfg,variant=v,patience=cfg.epochs,run_dir=str(Path(cfg.run_dir)/v)) for v in TRAINED_ABLATION]

def train_ablation(cfg,*,start=False):
    if not start:
        raise ValueError("Explicit start required for trained ablation.")
    return {c.variant:train(c) for c in trained_plan(cfg)}

def reference_assisted_diagnostic(dataset_root,full_run,no_rgb_run,*,split="Test",device="auto"):
    """Normal reference channels leak target information: diagnostic only."""
    ds=RetinexDataset(dataset_root,split,paired=True)
    full,dev,full_state=load_trained_model(full_run,device)
    without,_,without_state=load_trained_model(no_rgb_run,device)
    a,b=full_state["compatibility"],without_state["compatibility"]
    if a["settings"]["variant"]!="full" or b["settings"]["variant"]!="no-rgb":
        raise ValueError("Expected full and independently trained no-rgb checkpoints.")
    if a["manifest"]!=b["manifest"] or a["source_hashes"]!=b["source_hashes"] or {k:v for k,v in a["settings"].items() if k!="variant"}!={k:v for k,v in b["settings"].items() if k!="variant"}:
        raise ValueError("Comparisons require matched training provenance and schedule.")
    rows=[]
    with torch.no_grad():
        for sample in ds:
            low,normal=[sample[k].unsqueeze(0).to(dev) for k in ("low","normal")]
            for choice in ("NONE","R","G","B","RG","RB","GB","RGB"):
                hybrid=mix_channels(low,normal,choice)
                full_result,without_result=full(hybrid),without(hybrid)
                attention=full_result["tapetum_attention"]
                rows.append(dict(name=sample["name"],channels=choice,
                    unprocessed_mae_rgb_8bit=channel_mae_8bit(hybrid,normal),
                    full_mae_rgb_8bit=channel_mae_8bit(full_result["enhanced"],normal),
                    no_rgb_mae_rgb_8bit=channel_mae_8bit(without_result["enhanced"],normal),
                    full_attention_mean_rgb=attention.mean(dim=(0,2,3)).tolist(),
                    full_attention_abs_mean_rgb=attention.abs().mean(dim=(0,2,3)).tolist(),
                    full_attention_negative_fraction_rgb=(attention<0).float().mean(dim=(0,2,3)).tolist()))
    return {"protocol":"reference_assisted_rgb_intervention_NOT_BENCHMARK","split":split,"images":rows}

def main():
    import argparse
    from dataclasses import asdict
    import json
    from config import TrainConfig
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for action in ("plan","train"):
        parser=sub.add_parser(action)
        parser.add_argument("--dataset-root",required=True);parser.add_argument("--run-dir",required=True)
        parser.add_argument("--epochs",type=int,default=120)
        parser.add_argument("--lpips-weight",type=float,default=.08)
        parser.add_argument("--allow-lpips-download",action="store_true")
        parser.add_argument("--device",default="auto")
        if action=="train":parser.add_argument("--start",action="store_true")
    d=sub.add_parser("diagnostic")
    d.add_argument("--dataset-root",required=True);d.add_argument("--full-run",required=True);d.add_argument("--no-rgb-run",required=True)
    d.add_argument("--split",choices=("Train","Test"),default="Test");d.add_argument("--device",default="auto");d.add_argument("--start",action="store_true")
    a=vars(p.parse_args());mode=a.pop("mode")
    if mode=="diagnostic":
        if not a.pop("start"):p.error("Explicit --start required.")
        result=reference_assisted_diagnostic(**a)
    else:
        start=a.pop("start",False);cfg=TrainConfig(**a)
        result=[asdict(c) for c in trained_plan(cfg)] if mode=="plan" else train_ablation(cfg,start=start)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
