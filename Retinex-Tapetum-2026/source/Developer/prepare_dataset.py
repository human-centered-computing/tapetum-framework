"""Developer Dataset Manager: exact original copy or reference channel diagnostic."""
import argparse,json,shutil
import numpy as np
from PIL import Image
from pathlib import Path
from developer import ROOT,safe_name
from tensor_io import pair_samples,digest
from prepare_channel_dataset import generate as channel_generate

def prepare_dataset(source,out,mode='original',channels='B',splits=('Train','Test')):
    source,out=Path(source).resolve(),Path(out).resolve()
    if out.exists() or out==source or source in out.parents or out in source.parents:
        raise ValueError('Choose new independent Developer dataset directory.')
    if (source/'intervention-manifest.json').exists():raise ValueError('Start from an original dataset, not another intervention.')
    if not splits or len(set(splits))!=len(splits) or any(s not in ('Train','Test') for s in splits):raise ValueError('Invalid split selection.')
    if mode=='normal-channels':
        # Only actual 8-bit RGB pairs; never silently reduce native precision.
        for split in splits:
            for _,low,normal in pair_samples(source/split/'Low',source/split/'Normal'):
                for path in (low,normal):
                    with Image.open(path) as im:
                        if im.mode!='RGB':raise ValueError('Custom channels require 8-bit RGB sources: '+str(path))
        manifest=channel_generate(source,out,channels,tuple(splits),start=True)
        from dataset_arrays import export
        arrays=export(out)
        manifest['dataset_tensor_format']='uint8 HWC RGB, lossless decoded pixels; network stage tensors use Float32 NCHW.'
        manifest['dataset_array_manifest']='developer-array-manifest.json'
        (out/'intervention-manifest.json').write_text(json.dumps(manifest,indent=2))
        return manifest
    if mode!='original':raise ValueError(mode)
    pairs={s:pair_samples(source/s/'Low',source/s/'Normal') for s in splits}
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for split,items in pairs.items():
        for role in ('Low','Normal'):(out/split/role).mkdir(parents=True)
        for k,l,n in items:
            row={'split':split,'sample':k}
            for role,src in (('Low',l),('Normal',n)):
                dst=out/split/role/src.name
                shutil.copy2(src,dst)
                sha=digest(src)
                if digest(dst)!=sha:raise ValueError('Copy verification failed.')
                row[role]={'name':src.name,'sha256':sha}
            rows.append(row)
    manifest={'protocol':'ORIGINAL_BYTE_COPY','pairs':rows}
    (out/'developer-dataset.json').write_text(json.dumps(manifest,indent=2))
    from dataset_arrays import export
    export(out)
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',required=True);p.add_argument('--name',required=True)
    p.add_argument('--output-root',type=Path,default=ROOT/'datasets')
    p.add_argument('--mode',choices=['original','normal-channels'],default='original');p.add_argument('--channels',default='B')
    p.add_argument('--splits',nargs='+',choices=['Train','Test'],default=['Train','Test'])
    p.add_argument('--start',action='store_true');a=p.parse_args()
    if not a.start:raise ValueError('Explicit --start required.')
    path=a.output_root/safe_name(a.name)
    r=prepare_dataset(a.source_root,path,a.mode,a.channels,tuple(a.splits))
    print('Developer dataset:',path,'pairs:',len(r['pairs']),'protocol:',r['protocol'])
if __name__=='__main__':main()
