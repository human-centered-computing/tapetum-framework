"""Paired refinement search. Validation is exclusively carved from Train."""
from dataclasses import replace
from pathlib import Path
import json
from train import train
from model_refinement import REFINE_VARIANTS

def search_refinement(cfg, candidates, *, variants=("refine-hf","refine-sis"), start=False):
    if not start: raise ValueError("Explicit start required.")
    variants=tuple(variants)
    if not variants or len(set(variants))!=len(variants) or not set(variants)<=set(REFINE_VARIANTS):
        raise ValueError("Choose distinct refinement variants.")
    allowed={"base","learning_rate","min_lr","lambda_max","batch_size","crop_size","lpips_weight"}
    if not candidates or any(not isinstance(c,dict) or set(c)-allowed for c in candidates):
        raise ValueError("Use a reviewed shared candidate list.")
    records=[]
    for i,candidate in enumerate(candidates,1):
        for variant in variants:
            trial=replace(cfg,**candidate,variant=variant,run_dir=str(Path(cfg.run_dir)/f"candidate-{i:03d}"/variant))
            history=train(trial)
            best=max(history,key=lambda row:row["val"]["psnr"])
            records.append(dict(candidate_id=i,candidate=candidate,variant=variant,seed=cfg.seed,split_seed=cfg.split_seed,
                                best_epoch=best["epoch"],epochs_completed=len(history),
                                validation_psnr=best["val"]["psnr"],validation_ssim=best["val"]["ssim"]))
    # Retain paired, unranked individual rows; Test is never accessed here.
    path=Path(cfg.run_dir)/"refinement-search.json"
    result={"selection":"Train-only validation PSNR; matched settings for every variant",
            "variants":list(variants),"objective":cfg.objective,"records":records}
    path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result
