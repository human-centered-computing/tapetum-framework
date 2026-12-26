"""Explicit Test inference on original low-light inputs; no training or tuning."""
import argparse
from pathlib import Path
import json
import torch
from PIL import Image
from dataset import RetinexDataset
from train import load_checkpoint, choose_device, latest_checkpoint, build_perceptual
from config import TrainConfig
from model_signed import create_model
from metrics import image_metrics

def load_trained_model(run_dir,device="auto",best=True):
    path=latest_checkpoint(run_dir)
    if path is None:
        raise FileNotFoundError("No checkpoint.")
    state=load_checkpoint(path)
    if best:
        path=Path(run_dir)/f"epoch-{state['best_epoch']:06d}.pt"
        state=load_checkpoint(path)
    settings=state["compatibility"]["settings"]
    device=choose_device(device)
    model=create_model(settings["variant"],settings["base"],settings["lambda_max"]).to(device)
    model.load_state_dict(state["model"],strict=True)
    return model.eval(),device,state

def save_png(tensor,path):
    # PNG is lossless for the quantized output, not for the original float tensor.
    x=(tensor.detach().cpu().clamp(0,1)*255).round().to(torch.uint8).permute(1,2,0).contiguous()
    Image.frombytes("RGB",(x.shape[1],x.shape[0]),bytes(x.flatten().tolist())).save(path)

def evaluate(dataset_root,run_dir,output_dir,*,paired=True,device="auto",compute_lpips=False,allow_lpips_download=False):
    root,out=Path(dataset_root).resolve(),Path(output_dir).resolve()
    if out==root or root in out.parents or out in root.parents:
        raise ValueError("Output must be separate from dataset.")
    if (root/"intervention-manifest.json").exists():
        raise ValueError("Reference-assisted diagnostic datasets must not be reported as benchmarks.")
    ds=RetinexDataset(root,"Test",paired=paired)
    model,dev,state=load_trained_model(run_dir,device)
    if compute_lpips and not paired:
        raise ValueError("Reference metrics require paired Test images.")
    perceptual=build_perceptual(TrainConfig(str(root),str(run_dir),allow_lpips_download=allow_lpips_download),dev) if compute_lpips else None
    if out.exists():
        raise FileExistsError("Choose a new output directory.")
    out.mkdir(parents=True)
    rows=[]
    with torch.no_grad():
        for sample in ds:
            low=sample["low"].unsqueeze(0).to(dev)
            pred=model(low)["enhanced"]
            name=sample["name"]+".png" # prevent different original extensions colliding
            save_png(pred[0],out/name)
            row={"name":sample["name"],"output":name}
            if paired:
                target=sample["normal"].unsqueeze(0).to(dev)
                row.update(image_metrics(pred,target))
                row["png_metrics"]=image_metrics((pred*255).round()/255,target)
                if perceptual is not None:
                    row["lpips"]=float(perceptual(pred*2-1,target*2-1).mean().item())
            rows.append(row)
    result={"protocol":"original_test_raw_float_metrics","variant":state["compatibility"]["settings"]["variant"],
            "checkpoint_epoch":state["epoch"],"paired":paired,"lpips_status":"COMPUTED_FULL_RESOLUTION" if compute_lpips else "NOT_COMPUTED","images":rows}
    if paired:
        result["mean"]={k:sum(r[k] for r in rows)/len(rows) for k in ("psnr","ssim")}
        result["png_mean"]={k:sum(r["png_metrics"][k] for r in rows)/len(rows) for k in ("psnr","ssim")}
        if compute_lpips:result["mean"]["lpips"]=sum(r["lpips"] for r in rows)/len(rows)
    (out/"metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root",required=True);p.add_argument("--run-dir",required=True);p.add_argument("--output-dir",required=True)
    p.add_argument("--device",default="auto");p.add_argument("--unpaired",action="store_true")
    p.add_argument("--start",action="store_true");p.add_argument("--lpips",action="store_true");p.add_argument("--allow-lpips-download",action="store_true")
    a=p.parse_args()
    if not a.start:p.error("Evaluation requires --start.")
    print(json.dumps(evaluate(a.dataset_root,a.run_dir,a.output_dir,paired=not a.unpaired,device=a.device,compute_lpips=a.lpips,allow_lpips_download=a.allow_lpips_download),indent=2))
if __name__=="__main__":
    main()
