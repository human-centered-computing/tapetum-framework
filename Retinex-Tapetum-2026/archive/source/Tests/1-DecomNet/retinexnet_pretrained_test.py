"""RetinexNet authors' pretrained DecomNet, inference only."""
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
import ast,hashlib,json,urllib.request,re
from PIL import Image,ImageDraw
import numpy as np
OFFICIAL_COMMIT="fdc15ebc179209d17c77371a825df351a5be3ff5"
OFFICIAL_BLOBS={
 "model.py":"ad784fbd80cc1eea6cd36fe6ced4944c77fd4af0",
 "model/Decom/RetinexNet-tensorflow.index":"d87517ac5fa3e667efdb874203204426f32c90a4",
 "model/Decom/RetinexNet-tensorflow.data-00000-of-00001":"5baa91f45280cd797d3ddb67481574f7097e4889",
}
def blob_sha(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
def official_files(cache,include_weights=True):
    cache=Path(cache)
    for rel,expected in OFFICIAL_BLOBS.items():
        if not include_weights and rel!="model.py":continue
        path=cache/rel;path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            url=f"https://raw.githubusercontent.com/weichen582/RetinexNet/{OFFICIAL_COMMIT}/{rel}"
            with urllib.request.urlopen(url,timeout=60) as response:data=response.read()
            if blob_sha(data)!=expected:raise RuntimeError("Yayımlanmış dosya doğrulaması başarısız: "+rel)
            path.write_bytes(data)
        if blob_sha(path.read_bytes())!=expected:raise RuntimeError("Mevcut dosya hash eşleşmedi: "+rel)
    return cache/"model.py",cache/"model/Decom/RetinexNet-tensorflow"
def load_retinexnet(cache,device="auto",trained_checkpoint=None):
    """Call exact pinned upstream DecomNet; eager layer bridge restores author tensors."""
    import tensorflow as tf
    source,prefix=official_files(cache,include_weights=trained_checkpoint is None)
    if trained_checkpoint is not None:
        location=Path(trained_checkpoint)
        if location.is_dir():
            pointer=location/"checkpoint"
            if not pointer.is_file():raise FileNotFoundError("Checkpoint pointer missing: "+str(pointer))
            match=re.search(r'model_checkpoint_path:\s*"([^"]+)"',pointer.read_text())
            if not match:raise ValueError("Checkpoint pointer invalid")
            prefix=str(location/Path(match.group(1)).name)
        else:prefix=str(location).removesuffix(".index")
        if not prefix or not Path(str(prefix)+".index").is_file():raise FileNotFoundError("Önceden eğitilmiş DecomNet checkpoint bulunamadı: "+str(location))
    reader=tf.train.load_checkpoint(str(prefix));names=reader.get_variable_to_shape_map()
    gpu=tf.config.list_logical_devices("GPU")
    if device=="GPU" and not gpu:raise RuntimeError("GPU bağlı değil.")
    target="/GPU:0" if (device=="GPU" or device=="auto" and gpu) else "/CPU:0"
    def conv(x,filters,kernel_size,padding,activation=None,name=None,**kwargs):
        k=f"DecomNet/{name}/kernel";b=f"DecomNet/{name}/bias"
        if k not in names or b not in names:raise ValueError("Checkpoint katmanı eksik: "+name)
        weight=tf.convert_to_tensor(reader.get_tensor(k),dtype=tf.float32)
        bias=tf.convert_to_tensor(reader.get_tensor(b),dtype=tf.float32)
        if tuple(weight.shape)!=(kernel_size,kernel_size,int(x.shape[-1]),filters) or tuple(bias.shape)!=(filters,):raise ValueError("Checkpoint boyutu uyuşmadı: "+name)
        y=tf.nn.bias_add(tf.nn.conv2d(x,weight,strides=[1,1,1,1],padding=padding.upper()),bias)
        return activation(y) if activation else y
    bridge=SimpleNamespace(reduce_max=tf.reduce_max,concat=tf.concat,sigmoid=tf.sigmoid,nn=tf.nn,AUTO_REUSE=None,
        variable_scope=lambda *a,**kw:nullcontext(),layers=SimpleNamespace(conv2d=conv))
    tree=ast.parse(source.read_text());selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {"concat","DecomNet"}]
    if {n.name for n in selected}!={"concat","DecomNet"}:raise ValueError("Özgün DecomNet fonksiyonları eksik")
    env={"tf":bridge};exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),"exec"),env)
    def infer(rgb):
        with tf.device(target):
            r,l=env["DecomNet"](tf.convert_to_tensor(rgb[None],dtype=tf.float32),layer_num=5)
        return r.numpy()[0],l.numpy()[0]
    identity={"upstream_commit":OFFICIAL_COMMIT,"source_blob":OFFICIAL_BLOBS["model.py"],"device":target,"layers":5,"features":64,"kernel":3,"reflectance_channels":3,"illumination_channels":1}
    if trained_checkpoint is None:identity.update(weight_source="AUTHOR_PUBLISHED",official_blobs=OFFICIAL_BLOBS)
    else:
        idx=Path(str(prefix)+".index")
        identity.update(weight_source="USER_TRAINED",checkpoint_name=Path(prefix).name,index_sha256=hashlib.sha256(idx.read_bytes()).hexdigest())
    return infer,identity
def _png(a):
    v=np.clip(a*255+.5,0,255).astype(np.uint8)
    return Image.fromarray(v[:,:,0] if v.shape[-1]==1 else v)
def run_retinexnet(input_dir,output_dir,infer,*,limit=0,provenance=None,illumination_channels=1):
    in_dir,out=Path(input_dir).resolve(),Path(output_dir).resolve()
    if in_dir==out or in_dir in out.parents or out in in_dir.parents:raise ValueError("Sonuçlar veri seti dışında olmalı.")
    if illumination_channels not in (1,3):raise ValueError("Aydınlatma kanal sayısı 1 veya 3 olmalı.")
    if limit<0:raise ValueError("Görüntü sayısı negatif olamaz.")
    paths=sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png",".jpg",".jpeg",".bmp",".tif",".tiff",".webp"})
    if not paths:raise ValueError("Girdi görüntüsü yok.")
    if limit:paths=paths[:limit]
    if out.exists():raise FileExistsError("Mevcut sonuç korunuyor. Yeni sonuç klasörü seçin.")
    for kind in ("Input","Reflectance","Illumination","Reconstruction","Comparison"):(out/kind).mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,path in enumerate(paths,1):
        with Image.open(path) as image:x=np.asarray(image.convert("RGB"),dtype=np.float32)/255.
        r,l=infer(x)
        if r.shape!=x.shape or l.shape!=(*x.shape[:2],illumination_channels) or not (np.isfinite(r).all() and np.isfinite(l).all()):raise ValueError("Beklenmeyen DecomNet çıkışı")
        y=r*l;name=path.name+".png"
        kinds=("Input","Reflectance","Illumination","Reconstruction")
        panels=[_png(a) for a in (x,r,l,y)]
        for kind,im in zip(kinds,panels):im.save(out/kind/name)
        w,h=panels[0].size;m=8;t=24
        sheet=Image.new("RGB",(4*w+5*m,h+t+2*m),(245,245,245));draw=ImageDraw.Draw(sheet)
        for j,(kind,im) in enumerate(zip(kinds,panels)):
            xp=m+j*(w+m);draw.text((xp,m),kind,fill=(10,10,10));sheet.paste(im.convert("RGB"),(xp,m+t))
        sheet.save(out/"Comparison"/name)
        mse=float(np.mean((y-x)**2))
        rows.append({"filename":path.name,"input_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"reconstruction_mae":float(np.mean(np.abs(y-x))),"reconstruction_psnr":float(-10*np.log10(max(mse,1e-12)))})
        print(f"{i}/{len(paths)} {path.name}",flush=True)
    report={"protocol":"DecomNet input reconstruction diagnostic; no enhancement or training in this function", "illumination_channels":illumination_channels,
            "provenance":provenance or {},"images":rows}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report

def publish_result(staging,target):
    """Install a new complete result, date-backup the old result, no deletion."""
    from datetime import datetime
    staging,target=Path(staging),Path(target)
    if not staging.is_dir() or not (staging/"report.json").is_file():raise ValueError("Complete result report missing")
    if staging.resolve()==target.resolve() or staging.parent.resolve()!=target.parent.resolve():raise ValueError("Use a staged sibling of the current result folder")
    backup=None
    if target.exists():
        if not target.is_dir():raise ValueError("Current result is not a directory")
        backup=target.with_name(target.name+"_yedek_"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        if backup.exists():raise FileExistsError(backup)
        target.rename(backup)
    try:
        if target.exists():raise FileExistsError(target)
        staging.rename(target)
    except Exception:
        if backup is not None and not target.exists():backup.rename(target)
        raise
    return {"current":str(target),"backup":str(backup) if backup else None}

def save_result_to_drive(source,target):
    """Copy into sibling stage, verify all bytes, then publish with dated backup."""
    import shutil
    from datetime import datetime
    source,target=Path(source),Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    staged=target.with_name(".stage_"+target.name+"_"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    if staged.exists():raise FileExistsError(staged)
    shutil.copytree(source,staged)
    def inventory(p):
        result={}
        for f in p.rglob("*"):
            if f.is_file():
                h=hashlib.sha256()
                with f.open("rb") as stream:
                    for block in iter(lambda:stream.read(1024*1024),b""):h.update(block)
                result[str(f.relative_to(p))]=(f.stat().st_size,h.hexdigest())
        return result
    if inventory(source)!=inventory(staged):raise RuntimeError("Drive copy verification failed; old result untouched.")
    return publish_result(staged,target)
