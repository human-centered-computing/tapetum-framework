"""RetinexNet author checkpoint vs existing Retinex-Tapetum DecomNet; inference only."""
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
import ast,hashlib,json,urllib.request
from PIL import Image,ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

OFFICIAL_COMMIT="fdc15ebc179209d17c77371a825df351a5be3ff5"
OFFICIAL_BLOBS={
 "model.py":"ad784fbd80cc1eea6cd36fe6ced4944c77fd4af0",
 "model/Decom/RetinexNet-tensorflow.index":"d87517ac5fa3e667efdb874203204426f32c90a4",
 "model/Decom/RetinexNet-tensorflow.data-00000-of-00001":"5baa91f45280cd797d3ddb67481574f7097e4889",
}
def blob_sha(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()

def official_files(cache):
    cache=Path(cache)
    for rel,expected in OFFICIAL_BLOBS.items():
        p=cache/rel;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            url=f"https://raw.githubusercontent.com/weichen582/RetinexNet/{OFFICIAL_COMMIT}/{rel}"
            with urllib.request.urlopen(url,timeout=60) as response:data=response.read()
            if blob_sha(data)!=expected:raise RuntimeError("Official blob hash differs: "+rel)
            p.write_bytes(data)
        if blob_sha(p.read_bytes())!=expected:raise RuntimeError("Existing official file differs: "+rel)
    return cache/"model.py",cache/"model/Decom/RetinexNet-tensorflow"

def load_author_decom(cache):
    """Execute the pinned authors' own DecomNet function; use TF checkpoint tensors.
    The layer bridge supplies checkpoint weights directly to eager TensorFlow,
    so no TF1/Keras legacy graph or RelightNet is constructed.
    """
    import tensorflow as tf
    source,prefix=official_files(cache)
    reader=tf.train.load_checkpoint(str(prefix));names=reader.get_variable_to_shape_map()
    def conv(x,filters,kernel_size,padding,activation=None,name=None,**kwargs):
        k=f"DecomNet/{name}/kernel";b=f"DecomNet/{name}/bias"
        if k not in names or b not in names:raise ValueError(f"Author checkpoint missing {name}")
        weight=tf.convert_to_tensor(reader.get_tensor(k),dtype=tf.float32)
        bias=tf.convert_to_tensor(reader.get_tensor(b),dtype=tf.float32)
        if tuple(weight.shape)!=(kernel_size,kernel_size,int(x.shape[-1]),filters) or tuple(bias.shape)!=(filters,):raise ValueError("Author checkpoint tensor shape mismatch: "+name)
        y=tf.nn.bias_add(tf.nn.conv2d(x,weight,strides=[1,1,1,1],padding=padding.upper()),bias)
        return activation(y) if activation else y
    bridge=SimpleNamespace(reduce_max=tf.reduce_max,concat=tf.concat,sigmoid=tf.sigmoid,nn=tf.nn,
                           AUTO_REUSE=None,variable_scope=lambda *a,**kw:nullcontext(),
                           layers=SimpleNamespace(conv2d=conv))
    tree=ast.parse(source.read_text())
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {"concat","DecomNet"}]
    if {x.name for x in selected}!={"concat","DecomNet"}:raise ValueError("Original DecomNet functions missing")
    env={"tf":bridge};exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),"exec"),env)
    def infer(rgb):
        with tf.device("/CPU:0"):
            rr,ll=env["DecomNet"](tf.convert_to_tensor(rgb.permute(0,2,3,1).cpu().numpy()),layer_num=5)
        return [torch.from_numpy(x.numpy()).permute(0,3,1,2).contiguous() for x in (rr,ll)]
    return infer,{"commit":OFFICIAL_COMMIT,"source_blob":OFFICIAL_BLOBS["model.py"],"checkpoint_blobs":{k:v for k,v in OFFICIAL_BLOBS.items() if k!="model.py"}}

def load_tapetum_decom(model_file,checkpoint):
    """Read user's existing PyTorch source and strictly load only DecomNet."""
    source,checkpoint=Path(model_file),Path(checkpoint)
    if not source.is_file() or not checkpoint.is_file():raise FileNotFoundError("Specify old Retinex-Tapetum model.py and trained best.pth")
    data=torch.load(checkpoint,map_location="cpu",weights_only=True)
    weights=data.get("model",data.get("state_dict",data.get("model_state_dict",data)))
    if not isinstance(weights,dict):raise ValueError("Unsupported checkpoint")
    filtered={k.removeprefix("decom_net."):v for k,v in weights.items() if k.startswith("decom_net.")}
    if "head.weight" not in filtered:raise ValueError("Checkpoint does not contain the trained Retinex-Tapetum DecomNet")
    tree=ast.parse(source.read_text())
    required={"DepthwiseSeparableConv","ResidualBlock","ChannelGate","DecomNet"}
    selected=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in required]
    if {n.name for n in selected}!=required:raise ValueError("Retinex-Tapetum DecomNet source classes differ")
    env={"torch":torch,"nn":nn,"F":F};exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),"exec"),env)
    model=env["DecomNet"](base=filtered["head.weight"].shape[0]);model.load_state_dict(filtered,strict=True);model.eval()
    def infer(rgb):
        with torch.no_grad():return model(rgb.cpu())
    fingerprint=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    return infer,{"source_sha256":fingerprint(source),"checkpoint_sha256":fingerprint(checkpoint),"epoch":data.get("epoch"),"best_epoch":data.get("best_epoch")}

def _rgb_tensor(im):
    rgb=im.convert("RGB")
    return torch.frombuffer(bytearray(rgb.tobytes()),dtype=torch.uint8).reshape(rgb.height,rgb.width,3).permute(2,0,1).unsqueeze(0).float()/255

def _png(t):
    a=(t[0].detach().cpu().clamp(0,1)*255).round().to(torch.uint8)
    if a.shape[0]==1:return Image.frombytes("L",(a.shape[2],a.shape[1]),bytes(a.flatten().tolist()))
    return Image.frombytes("RGB",(a.shape[2],a.shape[1]),bytes(a.permute(1,2,0).contiguous().flatten().tolist()))

def compare_images(input_dir,output_dir,author_infer,tapetum_infer,*,limit=0,provenance=None):
    in_dir,out=Path(input_dir).resolve(),Path(output_dir).resolve()
    if out==in_dir or in_dir in out.parents or out in in_dir.parents:raise ValueError("Use separate output directory")
    paths=sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png",".jpg",".jpeg",".bmp",".tif",".tiff",".webp"})
    if not paths:raise ValueError("No input images")
    if limit<0:raise ValueError("Limit must be nonnegative")
    paths=paths[:limit] if limit else paths
    if out.exists():raise FileExistsError("Keep old outputs; choose new folder")
    directories=["Input","RetinexNet/Reflectance","RetinexNet/Illumination","RetinexNet/Reconstruction","RetinexTapetum/Reflectance","RetinexTapetum/Illumination","RetinexTapetum/Reconstruction","Comparison"]
    for folder in directories:(out/folder).mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,p in enumerate(paths,1):
        with Image.open(p) as im:x=_rgb_tensor(im)
        fname=p.name+".png";base=_png(x);base.save(out/"Input"/fname)
        comparisons=[];row={"image":p.name}
        for model,infer,channels in [("RetinexNet",author_infer,1),("RetinexTapetum",tapetum_infer,3)]:
            r,l=infer(x)
            if r.shape!=x.shape or l.shape!=(x.shape[0],channels,*x.shape[-2:]) or not (torch.isfinite(r).all() and torch.isfinite(l).all()):raise ValueError(f"{model}: unexpected component output")
            y=r*l
            imgs=[_png(z) for z in (r,l,y)]
            for kind,im in zip(("Reflectance","Illumination","Reconstruction"),imgs):im.save(out/model/kind/fname)
            comparisons.append([base,*imgs])
            err=(y-x).square().mean().item()
            row[model]={"reconstruction_mae":(y-x).abs().mean().item(),"reconstruction_psnr":float(-10*torch.log10(torch.tensor(max(err,1e-12))).item())}
        w,h=base.size;m=8;label=30;canvas=Image.new("RGB",(4*w+5*m,2*(h+label)+3*m),(245,245,245));d=ImageDraw.Draw(canvas)
        for ri,items in enumerate(comparisons):
            for ci,img in enumerate(items):
                px=m+ci*(w+m);py=m+ri*(h+label+m)
                d.text((px,py+4),("RetinexNet" if ri==0 else "RetinexTapetum")+" | "+("Input","R","L","R x L")[ci],fill=(20,20,20))
                canvas.paste(img.convert("RGB"),(px,py+label))
        canvas.save(out/"Comparison"/fname);rows.append(row);print(f"{i}/{len(paths)} {p.name}",flush=True)
    report={"protocol":"pretrained decomposition diagnostic; no retraining; not illumination-channel causal comparison","provenance":provenance or {},"images":rows}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    return report
