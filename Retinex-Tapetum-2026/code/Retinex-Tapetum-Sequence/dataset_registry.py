"""Discover only available datasets and refresh open notebook panels centrally."""
from pathlib import Path
import builtins

_EXT={'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}
def _ignored(p):
    return p.name.startswith('.') or '.partial' in p.name or '__invalid_' in p.name or '-backup-' in p.name.lower()
def _images(p):
    return p.is_dir() and any(f.is_file() and f.suffix.lower() in _EXT for f in p.iterdir())

def discover(root):
    root=Path(root);out={}
    if not root.is_dir():return out
    def check(p):
        train=_images(p/'Train'/'Low') and _images(p/'Train'/'Normal')
        test=_images(p/'Test'/'Low')
        if not train and not test:return False
        out[' / '.join(p.relative_to(root).parts)]={'local_folder':p,'train':train,'test':test,'paired_test':test and _images(p/'Test'/'Normal')}
        return True
    for p in sorted(root.iterdir()):
        if not p.is_dir() or _ignored(p):continue
        if not check(p):
            for q in sorted(p.iterdir()):
                if q.is_dir() and not _ignored(q):check(q)
    return out

def options(root):
    d=discover(root)
    return [k for k,v in d.items() if v['train']], [k for k,v in d.items() if v['test']], {k:v['paired_test'] for k,v in d.items() if v['test']}

def _set(widget, choices):
    previous=widget.value
    widget.options=choices or [('Veri seti yok','')]
    widget.value=previous if previous in choices else choices[0] if choices else ''

def register(key,root,train,test,modes,after=lambda:None,busy=lambda:False):
    if not hasattr(builtins,'_retinex_dataset_refresh_callbacks'):
        builtins._retinex_dataset_refresh_callbacks={}
    def refresh(_=None):
        if busy():return False
        trains,tests,paired=options(root)
        modes.clear();modes.update(paired);modes['']=False
        if train is not None:_set(train,trains)
        if test is not None:_set(test,tests)
        after()
        return True
    builtins._retinex_dataset_refresh_callbacks[key]=refresh
    refresh()
    return refresh

def refresh_all():
    return {key:fn() for key,fn in list(getattr(builtins,'_retinex_dataset_refresh_callbacks',{}).items())}
