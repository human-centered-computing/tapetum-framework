"""Train 3C decomposition independently using existing controlled DecomNet search."""
import argparse,sys
from pathlib import Path
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from developer import safe_name
sys.path.insert(0,str(ROOT.parent/'Search'/'1-DecomNet'))
import search_decomnet as research
from search_decomnet import DecomSearchConfig,fit,profile_config
from dataset_arrays import read as read_dataset_image,record as dataset_record
from tensor_io import digest
from dataset import RetinexDataset

class TensorDataset(RetinexDataset):
    def __getitem__(self,index):
        name=self.names[index]
        low=read_dataset_image(self.root,self.low[name])[0]
        normal=read_dataset_image(self.root,self.normal[name])[0]
        if low.shape!=normal.shape:raise ValueError('Unaligned pair: '+name)
        return {'name':name,'low':low,'normal':normal}

base_manifest=research.train_manifest
def array_manifest(dataset,train_indices,val_indices):
    m=base_manifest(dataset,train_indices,val_indices)
    for row in m['pairs']:
        key=row['name']
        row['low_npy_sha256']=dataset_record(dataset.root,dataset.low[key])['npy_sha256']
        row['normal_npy_sha256']=dataset_record(dataset.root,dataset.normal[key])['npy_sha256']
    m['developer_loader_sha256']=digest(__file__)
    m['dataset_array_code_sha256']=digest(ROOT/'dataset_arrays.py')
    return m
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True);p.add_argument('--dataset-root',required=True)
    p.add_argument('--experiment',required=True);p.add_argument('--models-root',type=Path,default=ROOT);p.add_argument('--epochs',type=int,default=120)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--crop-size',type=int,default=48)
    p.add_argument('--learning-rate',type=float,default=.001);p.add_argument('--min-lr',type=float,default=.0001)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--split-seed',type=int,default=42);p.add_argument('--val-ratio',type=float,default=.10)
    for k,v in [('w-recon-low',1.),('w-recon-high',1.),('w-reflect',.01),('w-smooth-low',.1),('w-smooth-high',.1),('w-cross-low',.001),('w-cross-high',.001)]:p.add_argument('--'+k,type=float,default=v)
    p.add_argument('--allow-reference-assisted-training',action='store_true');p.add_argument('--device',default='cpu');p.add_argument('--start',action='store_true')
    a=p.parse_args()
    diagnostic=(Path(a.dataset_root)/'intervention-manifest.json').exists()
    if diagnostic:print('REFERENCE-ASSISTED DIAGNOSTIC TRAINING — not an original benchmark.',flush=True)
    path=a.models_root/'1-DecomNet'/'models'/safe_name(a.dataset)/safe_name(a.experiment)
    cfg=DecomSearchConfig(a.dataset_root,str(path),epochs=a.epochs,batch_size=a.batch_size,crop_size=a.crop_size,device=a.device,learning_rate=a.learning_rate,min_lr=a.min_lr,seed=a.seed,split_seed=a.split_seed,val_ratio=a.val_ratio)
    cfg=replace(profile_config(cfg,'retinexnet-code'),**{k:getattr(a,k) for k in ('w_recon_low','w_recon_high','w_reflect','w_smooth_low','w_smooth_high','w_cross_low','w_cross_high')})
    research.RetinexDataset=TensorDataset
    research.train_manifest=array_manifest
    if diagnostic:
        import decomnet_training_core as diagnostic_core
        diagnostic_core.RetinexDataset=TensorDataset
        diagnostic_core.train_manifest=array_manifest
        h=diagnostic_core.fit(cfg,start=a.start,allow_reference_assisted=True)
    else:h=fit(cfg,start=a.start)
    import shutil
    best=min(h,key=lambda row:row['val']['retinexnet_reference_score'])['epoch']
    shutil.copy2(path/f'epoch-{best:06d}.pt',path/'best.pt')
    shutil.copy2(path/f'epoch-{h[-1]["epoch"]:06d}.pt',path/'last.pt')
    return h
if __name__=='__main__':main()
