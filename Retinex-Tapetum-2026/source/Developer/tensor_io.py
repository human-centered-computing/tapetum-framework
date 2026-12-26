"""Immutable float32 NCHW artifact storage; PNGs are preview-only."""
import hashlib, json, os
from pathlib import Path
import numpy as np
from PIL import Image
import torch

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def as_numpy(x):
    x=x.detach().to(device='cpu',dtype=torch.float32).contiguous()
    try: return x.numpy().copy()
    except (RuntimeError,TypeError): return np.array(x.tolist(),dtype=np.float32)

def as_tensor(x,device='cpu'):
    try: t=torch.from_numpy(x.copy())
    except (RuntimeError,TypeError): t=torch.tensor(x.tolist(),dtype=torch.float32)
    return t.to(device)

def validate(x):
    if x.dtype!=np.float32 or x.ndim!=4 or x.shape[0]!=1 or x.shape[1] not in (1,3) or not np.isfinite(x).all():
        raise ValueError('Expected finite float32 [1,C,H,W], C=1 or 3.')
    return x

def preview(x,path,mode='unit'):
    x=x[0].transpose(1,2,0)
    if mode=='signed':
        scale=max(float(np.abs(x).max()),1e-12)
        x=x/(2*scale)+.5
    elif mode=='positive':
        x=x/max(float(x.max()),1.)
    elif mode!='unit': raise ValueError(mode)
    x=np.rint(np.clip(x,0,1)*255).astype(np.uint8)
    Image.fromarray(x[:,:,0] if x.shape[2]==1 else x).save(path)

def write_stage(folder, tensors, *, stage, sample, provenance, modes=None):
    folder=Path(folder)
    if folder.exists(): raise FileExistsError(f'Artifact already exists: {folder}; choose a new run.')
    folder.parent.mkdir(parents=True,exist_ok=True)
    temp=folder.with_name(folder.name+'.partial')
    temp.mkdir()
    entries={}
    try:
        for name,t in tensors.items():
            if not name.isidentifier(): raise ValueError(name)
            a=validate(as_numpy(t) if isinstance(t,torch.Tensor) else t)
            dest=temp/(name+'.npy'); np.save(dest,a,allow_pickle=False)
            preview(a,temp/(name+'.png'),(modes or {}).get(name,'unit'))
            entries[name]={'shape':list(a.shape),'dtype':'float32','sha256':digest(dest),
                           'min':float(a.min()),'max':float(a.max())}
        manifest={'schema':1,'layout':'NCHW','stage':stage,'sample':sample,'provenance':provenance,'tensors':entries}
        (temp/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
        temp.rename(folder)
    except Exception:
        # Keep partial diagnostics, never overwrite a committed artifact.
        raise
    return read_manifest(folder)

def read_manifest(folder):
    p=Path(folder)/'manifest.json'; m=json.loads(p.read_text())
    if m['schema']!=1 or m['layout']!='NCHW': raise ValueError('Unknown tensor contract')
    return m

def read_stage(folder, names=None, device='cpu', expected_stage=None):
    folder=Path(folder); m=read_manifest(folder)
    if expected_stage is not None and m['stage']!=expected_stage: raise ValueError('Wrong upstream stage.')
    out={}
    for name in names or m['tensors']:
        if not name.isidentifier(): raise ValueError(name)
        entry=m['tensors'][name]; p=folder/(name+'.npy')
        if digest(p)!=entry['sha256']: raise ValueError(f'Corrupt tensor: {p}')
        a=validate(np.load(p,allow_pickle=False))
        if list(a.shape)!=entry['shape']: raise ValueError('Tensor shape mismatch.')
        out[name]=as_tensor(a,device)
    return out,m

def read_image(path,device='cpu'):
    with Image.open(path) as im:
        a=np.asarray(im.convert('RGB'),dtype=np.float32)/255.
    return as_tensor(a.transpose(2,0,1)[None].copy(),device)

def upstream(folder):
    return digest(Path(folder)/'manifest.json')

def code_identity(*paths):
    return {Path(p).name:digest(p) for p in paths}

def pair_samples(path,normal=None):
    def index(root):
        items={}
        for p in sorted(Path(root).iterdir()):
            if not p.is_file() or p.suffix.lower() not in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}:continue
            k=p.stem.casefold()
            if k in items:raise ValueError('Duplicate sample: '+k)
            items[k]=p
        if not items:raise ValueError('No images: '+str(root))
        return items
    low=index(path); high=index(normal) if normal else {}
    if normal and low.keys()!=high.keys():raise ValueError('Low/normal sample IDs differ.')
    return [(k,low[k],high.get(k)) for k in sorted(low)]
