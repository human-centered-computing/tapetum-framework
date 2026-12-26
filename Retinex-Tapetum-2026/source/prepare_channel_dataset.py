"""Explicit reference-assisted dataset generator (diagnostic, not benchmark input)."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
import torch
from dataset import RetinexDataset
from intervention import mix_channels

def decoded_rgb(path):
    with Image.open(path) as image:
        rgb=image.convert("RGB")
        return torch.frombuffer(bytearray(rgb.tobytes()),dtype=torch.uint8).reshape(rgb.height,rgb.width,3).permute(2,0,1)

def write_exact_png(rgb,path):
    x=rgb.permute(1,2,0).contiguous()
    Image.frombytes("RGB",(x.shape[1],x.shape[0]),bytes(x.flatten().tolist())).save(path)

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def generate(root,output,channels="B",splits=("Train","Test"),*,start=False):
    if not start:raise ValueError("Explicit start is required to create diagnostic files.")
    root,out=Path(root).resolve(),Path(output).resolve()
    if out.exists() or out==root or root in out.parents or out in root.parents:
        raise ValueError("Choose an unused output directory separate from the original dataset.")
    if not splits or len(set(splits))!=len(splits) or any(s not in ("Train","Test") for s in splits):
        raise ValueError("Select distinct Train and/or Test splits.")
    # Exact standardized filenames, never normalize them again or merge splits.
    datasets=[RetinexDataset(root,s,True) for s in splits]
    for ds in datasets:ds.check(verify_images=True)
    mix_channels(torch.zeros(3,1,1,dtype=torch.uint8),torch.zeros(3,1,1,dtype=torch.uint8),channels)
    out.mkdir(parents=True)
    rows=[]
    for ds in datasets:
        folder=out/ds.split
        (folder/"Low").mkdir(parents=True);(folder/"Normal").mkdir()
        for name in ds.names:
            low,normal=decoded_rgb(ds.low[name]),decoded_rgb(ds.normal[name])
            hybrid=mix_channels(low,normal,channels)
            output_name=name+".png"
            write_exact_png(hybrid,folder/"Low"/output_name)
            write_exact_png(normal,folder/"Normal"/output_name)
            rows.append({"split":ds.split,"source_name":name,"output_name":output_name,
                         "original_low_sha256":sha(ds.low[name]),"original_normal_sha256":sha(ds.normal[name]),
                         "hybrid_png_sha256":sha(folder/"Low"/output_name),"normal_png_sha256":sha(folder/"Normal"/output_name)})
    manifest={"protocol":"REFERENCE_ASSISTED_DIAGNOSTIC_NOT_BENCHMARK_OR_TRAINING","selected_normal_channels":channels,
              "pixel_domain":"decoded uint8 RGB, lossless PNG output","pairs":rows}
    (out/"intervention-manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root",required=True);p.add_argument("--output-dir",required=True);p.add_argument("--channels",default="B")
    p.add_argument("--splits",nargs="+",choices=("Train","Test"),default=["Train","Test"])
    p.add_argument("--start",action="store_true")
    a=p.parse_args()
    if not a.start:p.error("Generation requires --start; no files were created.")
    print(json.dumps(generate(a.dataset_root,a.output_dir,a.channels,tuple(a.splits),start=True),indent=2))
if __name__=="__main__":main()
