"""Explicit candidate search over Train-only validation. Never reads Test."""
from dataclasses import replace
from pathlib import Path
from train import train

def search(cfg,candidates,*,start=False):
    """Candidate list must be supplied and reviewed; no automatic search range."""
    if not start:
        raise ValueError("Explicit start required for hyperparameter search.")
    allowed={"base","learning_rate","min_lr","lambda_max","batch_size","crop_size","lpips_weight"}
    if not candidates or any(not c or set(c)-allowed for c in candidates):
        raise ValueError("Provide explicit supported candidate settings.")
    records=[]
    for i,candidate in enumerate(candidates):
        trial=replace(cfg,**candidate,run_dir=str(Path(cfg.run_dir)/f"trial-{i+1:03d}"))
        history=train(trial)
        best=max(history,key=lambda x:x["val"]["psnr"])
        records.append({"candidate":candidate,"best_epoch":best["epoch"],"validation_psnr":best["val"]["psnr"]})
    return sorted(records,key=lambda x:x["validation_psnr"],reverse=True)

def main():
    import argparse,json
    from config import TrainConfig
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root",required=True);p.add_argument("--run-dir",required=True)
    p.add_argument("--candidates-json",required=True,help="Explicit reviewed JSON list of candidate overrides.")
    p.add_argument("--epochs",type=int,default=120);p.add_argument("--lpips-weight",type=float,default=.08)
    p.add_argument("--allow-lpips-download",action="store_true");p.add_argument("--device",default="auto")
    p.add_argument("--start",action="store_true")
    a=vars(p.parse_args());start=a.pop("start");candidates=json.loads(a.pop("candidates_json"))
    if not start:p.error("Explicit --start required.")
    if not isinstance(candidates,list) or any(not isinstance(c,dict) for c in candidates):p.error("Candidate list must contain JSON objects.")
    print(json.dumps(search(TrainConfig(**a),candidates,start=start),indent=2))
if __name__=="__main__":main()
