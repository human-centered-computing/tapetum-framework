"""Shared evaluation of exported, aligned RGB images; no model-specific changes."""
# START — Changed by Murat Delen
# Title: Common evaluation protocol
# Description: Apply identical metric conventions, alignment checks and provenance
# to all independently produced model results; never infer performance from files.
import argparse, csv, hashlib, importlib.metadata, json, math, statistics
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

FULL = ("psnr", "ssim", "lpips")
BLIND = ("niqe", "brisque", "pi")
METRICS = FULL + BLIND + ("loe",)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
PROTOCOL = "rgb-export-v1"

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def index_images(root):
    root = Path(root).resolve()
    if not root.is_dir(): raise FileNotFoundError(root)
    result = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            k = p.relative_to(root).with_suffix("").as_posix()
            if k in result: raise ValueError(f"Duplicate image key: {k}")
            result[k] = p
    if not result: raise ValueError(f"No images: {root}")
    return result

def align(given, expected, label):
    missing, extra = set(expected)-set(given), set(given)-set(expected)
    if missing or extra:
        raise ValueError(f"{label}: {len(missing)} missing ({sorted(missing)[:5]}), "
                         f"{len(extra)} extra ({sorted(extra)[:5]})")

def rgb(path):
    with Image.open(path) as im:
        if im.mode != "RGB":
            raise ValueError(f"Expected exported RGB image, got {im.mode}: {path}")
        return np.asarray(im, dtype=np.float32)/255.0

def psnr(a,b):
    mse = np.mean((a.astype(np.float64)-b)**2)
    return 100.0 if mse == 0 else float(-10*np.log10(mse))

def ssim(a,b):
    # Valid Gaussian 11x11 window, RGB channel mean; distinct from padded legacy SSIM.
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a,b,data_range=1.0,channel_axis=-1,
          gaussian_weights=True,sigma=1.5,win_size=11,use_sample_covariance=False))

def loe(a,b, target=100):
    """Input-relative lightness order error, normalized pair disagreement [0,1].
    Downsample largest dimension to 100, fixed bilinear; lightness = max RGB.
    No normal-light ground truth required. Not interchangeable with raw LOE sums."""
    h,w=a.shape[:2]; factor=min(1., target/max(h,w)); size=(max(1,round(w*factor)),max(1,round(h*factor)))
    def light(x):
        im=Image.fromarray(np.rint(x*255).astype(np.uint8)).resize(size,Image.Resampling.BILINEAR)
        return np.asarray(im).max(axis=2).reshape(-1)
    x,y=light(a),light(b); n=len(x); total=0
    for start in range(0,n,128):
        total += np.count_nonzero((x[start:start+128,None]>=x[None,:]) != (y[start:start+128,None]>=y[None,:]))
    return float(total/(n*n))

def version(pkg):
    try: return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError: return None

class MetricEngine:
    def __init__(self, selected, device="cpu"):
        self.selected=tuple(selected); self.device=device; self.backends={}
        if "lpips" in self.selected:
            import lpips
            self.backends["lpips"]=lpips.LPIPS(net="alex",version="0.1").to(device).eval()
        for name in BLIND:
            if name in self.selected:
                import pyiqa
                self.backends[name]=pyiqa.create_metric(name,device=device)
    def tensor(self,a):
        import torch
        return torch.frombuffer(memoryview(np.ascontiguousarray(a)),dtype=torch.float32).reshape(a.shape).permute(2,0,1)[None].to(self.device)
    def score(self, enhanced, low, normal):
        out={}
        for name in self.selected:
            if name in FULL and normal is None: out[name]=None; continue
            if name=="psnr": val=psnr(enhanced,normal)
            elif name=="ssim": val=ssim(enhanced,normal)
            elif name=="loe": val=loe(low,enhanced)
            else:
                import torch
                with torch.inference_mode():
                    result=self.backends[name](self.tensor(enhanced),self.tensor(normal),normalize=True) if name=="lpips" else self.backends[name](self.tensor(enhanced))
                    val=float(result.item())
            if not math.isfinite(val): raise ValueError(f"Nonfinite {name}: {val}")
            out[name]=val
        return out

def montage(path, named):
    thumbs=[]
    for name,p in named:
        with Image.open(p) as im:
            im=im.convert("RGB"); im.thumbnail((320,220),Image.Resampling.LANCZOS); thumbs.append((name,im.copy()))
    # One row (preserve readability for eight models).
    width=340; height=260
    canvas=Image.new("RGB",(width*len(thumbs),height),"white"); draw=ImageDraw.Draw(canvas)
    for k,(label,im) in enumerate(thumbs):
        draw.text((k*width+8,5),label,fill="black")
        canvas.paste(im,(k*width+(width-im.width)//2,30))
    canvas.save(path)

def evaluate(manifest, output, metrics=METRICS, visual=0, device="cpu", performance=False):
    metrics=tuple(dict.fromkeys(metrics))
    if set(metrics)-set(METRICS): raise ValueError("Unknown metric")
    low=index_images(manifest["low"]); normal=index_images(manifest["normal"]) if manifest.get("normal") else None
    if normal is not None: align(normal,low,"Normal")
    models=manifest["models"]
    if not models: raise ValueError("Select at least one model")
    keys=set(); preds={}
    for m in models:
        key=(m["name"],m["mode"])
        if key in keys or m["mode"] not in ("original","custom"): raise ValueError(f"Invalid or duplicate model/mode: {key}")
        keys.add(key); pred=index_images(m["enhanced"]); align(pred,low,str(key)); preds[key]=pred
    active=[m for m in metrics if normal is not None or m not in FULL]
    print(f"Validated {len(low)} images, {len(models)} model/mode selections; initializing {active}",flush=True)
    engine=MetricEngine(active,device)
    if normal is None and set(metrics)&set(FULL): print("No normal reference: full-reference metrics marked N/A.",flush=True)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    rows=[]; checks=[]; summary=[]
    for m in models:
        key=(m["name"],m["mode"]); pred=preds[key]
        print(f"Evaluating {key}",flush=True)
        group=[]
        for i,k in enumerate(sorted(low),1):
            l=rgb(low[k]); e=rgb(pred[k]); ref=rgb(normal[k]) if normal else None
            if l.shape!=e.shape or (ref is not None and l.shape!=ref.shape):
                raise ValueError(f"Shape mismatch {key}/{k}; no automatic resize or crop")
            scores=engine.score(e,l,ref)
            row={"model":key[0],"mode":key[1],"reference_assisted":m.get("reference_assisted","unknown"),"image":k,**{metric:scores.get(metric) for metric in metrics}}
            rows.append(row); group.append(row)
            checks.append({"model":key[0],"mode":key[1],"image":k,"low_sha256":sha(low[k]),"enhanced_sha256":sha(pred[k]),"normal_sha256":sha(normal[k]) if normal else None})
            if i==1 or i%10==0 or i==len(low): print(f"  {i}/{len(low)}",flush=True)
        item={"model":key[0],"mode":key[1],"reference_assisted":m.get("reference_assisted","unknown"),"n":len(group),**{metric:statistics.mean([r[metric] for r in group if r[metric] is not None]) if any(r[metric] is not None for r in group) else None for metric in metrics}}
        if performance:
            p=m.get("performance",{})
            # A genuine benchmark must be separately recorded and comparable.
            ms=p.get("mean_inference_ms"); documented=all(p.get(x) for x in ("device","measurement_protocol","input_shape","source_commit","samples"))
            item.update(parameters=p.get("parameters"),mean_inference_ms=ms if documented and isinstance(ms,(int,float)) and math.isfinite(ms) and ms>0 else None,fps=1000/ms if documented and isinstance(ms,(int,float)) and math.isfinite(ms) and ms>0 else None)
        summary.append(item)
    def write_csv(name, data):
        with (output/name).open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    write_csv("per_image.csv",rows); write_csv("summary.csv",summary)
    with (output/"image_hashes.json").open("w") as f: json.dump(checks,f,indent=2)
    record={"protocol":PROTOCOL,"dataset":manifest["dataset"],"metrics":metrics,"paired":normal is not None,
            "metric_conventions":{"psnr":"RGB 8-bit exports scaled [0,1]; per-image mean; exact match 100 dB",
             "ssim":"RGB Gaussian 11x11 sigma1.5 valid window; population covariance",
             "lpips":"AlexNet v0.1 normalize=True", "niqe":"pyiqa default","brisque":"pyiqa default", "pi":"pyiqa Perceptual Index default",
             "loe":"input-relative normalized pairwise ordering disagreement; max RGB; resize <=100 pixels longest dimension"},
             "device":device,"packages":{x:version(x) for x in ("numpy","Pillow","scikit-image","torch","lpips","pyiqa")},
             "limitations":["Exported 8-bit image evaluation differs from raw-float or reference-brightness protocols.",
             "Published paper numbers are not directly comparable unless protocols match.",
             "Performance is not derived from images; missing or undocumented timings stay N/A."],"model_runs":models}
    (output/"protocol.json").write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding="utf-8")
    if visual:
        for i,k in enumerate(sorted(low)[:visual],1):
            named=[("Input",low[k])]+[(f"{name} / {mode}",preds[(name,mode)][k]) for name,mode in preds]
            if normal: named.append(("Normal",normal[k]))
            montage(output/f"comparison_{i:03d}.png",named)
    (output/"complete.json").write_text(json.dumps({"protocol":PROTOCOL,"images":len(low),"runs":len(models)},indent=2))
    print(f"Complete: {output}",flush=True)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True); p.add_argument("--output",required=True)
    p.add_argument("--metrics",nargs="+",choices=METRICS,default=list(METRICS)); p.add_argument("--visual",type=int,default=0)
    p.add_argument("--device",default="cpu"); p.add_argument("--performance",action="store_true")
    a=p.parse_args(); evaluate(json.loads(Path(a.manifest).read_text()),a.output,a.metrics,a.visual,a.device,a.performance)

if __name__=="__main__": main()
# END — Changed by Murat Delen
