"""Independent Developer Dataset Manager: named normal/RGB variants, verified replacement."""
import argparse,os,tempfile,shutil,json
from pathlib import Path
from developer import ROOT,safe_name
from prepare_dataset import prepare_dataset
from tensor_io import digest
from dataset_arrays import export

def variant_name(relative,channels=''):
    relative=Path(relative)
    chars=channels.upper()
    if chars and (any(c not in 'RGB' for c in chars) or len(set(chars))!=len(chars)):raise ValueError('Choose distinct R, G, B channels.')
    chars=''.join(c for c in 'RGB' if c in chars)
    return relative.with_name(relative.name+('-'+chars if chars else ''))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'datasets');p.add_argument('--catalog',action='store_true')
    p.add_argument('--dataset');p.add_argument('--mode',choices=['normal','custom'],default='normal')
    p.add_argument('--source-type',choices=['existing','registered','local'],default='existing');p.add_argument('--source',default='')
    p.add_argument('--channels',default='B');p.add_argument('--name',default='');p.add_argument('--start',action='store_true')
    a=p.parse_args(argv)
    root=a.root.resolve();work=root.parent/'_manager'
    if not a.catalog and not a.start:raise ValueError('Explicit start required for creation/replacement.')
    if a.catalog:
        os.environ['HCC_DEVELOPER_MANAGER_WORK_ROOT']=str(work)
        os.environ['HCC_DEVELOPER_MANAGER_DATASETS_ROOT']=str(root)
        import dataset_manager_core as manager
        print(json.dumps({k:{'mode':v['mode'],'url':v.get('direct_download_url',''),'relative':str(Path(v['local_folder']).relative_to(root)),
                            'manual':v.get('requires_manual_download',False),'official':v.get('official_page','')} for k,v in manager.DATASETS.items()},ensure_ascii=False));return
    root.mkdir(parents=True,exist_ok=True);work.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='developer-',dir=work) as td:
        temp=Path(td)
        os.environ['HCC_DEVELOPER_MANAGER_WORK_ROOT']=str(temp/'work')
        os.environ['HCC_DEVELOPER_MANAGER_DATASETS_ROOT']=str(temp/'catalog')
        import dataset_manager_core as manager
        if a.dataset not in manager.DATASETS:raise ValueError('Unknown dataset.')
        config=manager.DATASETS[a.dataset];rel=Path(config['local_folder']).relative_to(temp/'catalog')
        if a.mode=='custom' and config['mode']!='paired':raise ValueError('Custom RGB requires paired RGB dataset.')
        channels=a.channels.upper() if a.mode=='custom' else ''
        if a.mode=='custom' and not channels:raise ValueError('Select at least one reference channel.')
        relative=variant_name(rel,channels)
        target=root/safe_name(a.name) if a.name else root/relative
        if target==root or root not in target.resolve().parents:raise ValueError('Target must be within Developer datasets.')
        stage=temp/'original'
        config['local_folder']=stage
        if a.source_type=='existing':
            src=Path(a.source) if a.source else Path('/content/Retinex-Tapetum-2026/datasets')/rel
            src=src.resolve()
            if not src.is_dir():raise FileNotFoundError('Original source missing: '+str(src))
            if src==root or root in src.parents:raise ValueError('Use the original upper Dataset Manager source, not a generated Developer variant.')
            if not manager.validate_dataset(a.dataset,root_override=src,verbose=False)['valid']:raise ValueError('Source failed catalog validation.')
            shutil.copytree(src,stage)
            if any(digest(f)!=digest(stage/f.relative_to(src)) for f in src.rglob('*') if f.is_file()):raise ValueError('Copy verification failed.')
        elif a.source_type=='local':
            src=Path(a.source).resolve()
            if src==root or root in src.parents:raise ValueError('Use a source outside Developer generated datasets.')
            manager.install_from_local(a.dataset,a.source,force=False)
        else:
            if config.get('requires_manual_download'):raise ValueError('Access must be obtained from official source; use local.')
            url=a.source or config.get('direct_download_url','')
            if not url.startswith('https://'):raise ValueError('HTTPS source required.')
            manager.install_from_url(a.dataset,url,force=False)
        if not manager.validate_dataset(a.dataset,root_override=stage,verbose=False)['valid']:raise ValueError('Source validation failed.')
        if a.mode=='custom':
            result=temp/'custom'
            prepare_dataset(stage,result,'normal-channels',''.join(c for c in 'RGB' if c in channels),('Train','Test'))
        else:result=stage
        arrays=export(result)
        if not manager.validate_dataset(a.dataset,root_override=result,verbose=False)['valid']:raise ValueError('Generated dataset failed catalog validation.')
        # All original files and NPY arrays verified before touching named target.
        export(result)
        target.parent.mkdir(parents=True,exist_ok=True)
        old=temp/'previous-developer-dataset'
        if target.exists():
            if not target.is_dir() or target.is_symlink():raise ValueError('Refusing to replace non-dataset path.')
            target.rename(old)
        try:result.rename(target)
        except BaseException:
            if old.exists() and not target.exists():old.rename(target)
            raise
        # TemporaryDirectory cleans only the replaced Developer variant and work files.
        print('DEVELOPER DATASET ID:',str(target.relative_to(root)),'PATH:',target,'NPY images:',len(arrays['images']),'RAW preserved:',len(arrays['unsupported_raw']),flush=True)
        return target
if __name__=='__main__':main()
