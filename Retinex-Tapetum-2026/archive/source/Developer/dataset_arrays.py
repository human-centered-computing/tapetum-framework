"""Preserve native decoded pixels, plus visual PNG; no precision downgrade for model inputs."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
from tensor_io import digest,as_tensor

RASTER={'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp','.ppm','.pgm'}
RAW={'.arw','.raf','.dng','.cr2','.cr3','.nef','.rw2'}
RESERVED={'Tensors','Visuals'}
MANIFEST='developer-array-manifest.json'
def export(root):
    root=Path(root);manifest=root/MANIFEST
    if manifest.exists():
        data=json.loads(manifest.read_text())
        for name,r in data['images'].items():
            if digest(root/name)!=r['source_sha256'] or digest(root/r['npy'])!=r['npy_sha256']:raise ValueError('Stored Developer data changed: '+name)
        return data
    paths=[p for p in root.rglob('*') if p.is_file() and p.relative_to(root).parts[0] not in RESERVED]
    if any((root/k).exists() for k in RESERVED):raise ValueError('Uncommitted tensor/visual directory exists; choose new dataset.')
    images={};unsupported=[]
    for p in sorted(paths):
        rel=p.relative_to(root);suffix=p.suffix.lower()
        if suffix in RAW:unsupported.append({'path':str(rel),'reason':'Native RAW preserved; explicit RGB development required'});continue
        if suffix not in RASTER:continue
        with Image.open(p) as im:
            # Original files remain byte-identical. NPY stores native decoded array.
            array=np.asarray(im).copy()
            if array.dtype.hasobject:raise ValueError('Non-numeric image pixels.')
            npy=Path('Tensors')/rel.parent/(rel.name+'.npy')
            (root/npy).parent.mkdir(parents=True,exist_ok=True);np.save(root/npy,array,allow_pickle=False)
            if suffix=='.png':visual=rel
            else:
                visual=Path('Visuals')/rel.parent/(rel.name+'.png')
                (root/visual).parent.mkdir(parents=True,exist_ok=True)
                try:im.save(root/visual)
                except (OSError,ValueError):im.convert('RGB').save(root/visual)
            images[str(rel)]={'source_sha256':digest(p),'npy':str(npy),'npy_sha256':digest(root/npy),'png':str(visual),'mode':im.mode,
                               'dtype':str(array.dtype),'shape':list(array.shape),'model_rgb8':im.mode=='RGB' and array.dtype==np.uint8 and array.ndim==3 and array.shape[-1]==3}
    result={'schema':1,'layout':'native image array, RGB=HWC','images':images,'unsupported_raw':unsupported}
    manifest.write_text(json.dumps(result,indent=2));return result

def record(root,path):
    root,path=Path(root).resolve(),Path(path).resolve()
    manifest=root/MANIFEST
    if not manifest.is_file():raise ValueError('Prepare Developer dataset NPY arrays first.')
    r=json.loads(manifest.read_text())['images'][str(path.relative_to(root))]
    if digest(path)!=r['source_sha256'] or digest(root/r['npy'])!=r['npy_sha256']:raise ValueError('Dataset tensor fingerprint mismatch.')
    return r

def read(root,path,device='cpu'):
    root=Path(root);r=record(root,path)
    if not r['model_rgb8']:raise ValueError('Model expects explicit 8-bit RGB. Native original/NPY preserved; convert separately.')
    a=np.load(root/r['npy'],allow_pickle=False)
    if a.dtype!=np.uint8 or list(a.shape)!=r['shape']:raise ValueError('Invalid dataset shape/type.')
    x=a.astype(np.float32)/255.
    return as_tensor(x.transpose(2,0,1)[None].copy(),device)
