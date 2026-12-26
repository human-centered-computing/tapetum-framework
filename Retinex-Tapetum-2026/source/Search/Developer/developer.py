"""Independent runnable Developer stages. No training at import or default."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parents[1]
for p in (SOURCE,ROOT,*(ROOT/x for x in ('1-DecomNet','2-Auxiliary-Signals','3-Tapetum-Module','4-Reconstruction-and-Refinement'))):
    sys.path.insert(0,str(p))
import torch
import decomnet, auxiliary_signals, tapetum_module, reconstruction
from tensor_io import pair_samples,read_image,digest,read_manifest
from dataset_arrays import read as read_dataset_image,record as dataset_record

def safe_name(s):
    p=Path(s)
    if p.is_absolute() or any(x in ('..','.') for x in p.parts) or not p.parts:raise ValueError('Unsafe name.')
    return p

def load_decom(path,backend,device):
    if backend=='tf3c':return decomnet.tf3c_checkpoint(path,device),decomnet.tf_checkpoint_id(path)
    from model_decomnet_rgb import RetinexNetRGBDecom
    state=torch.load(path,map_location='cpu',weights_only=True)
    net=RetinexNetRGBDecom(3)
    net.load_state_dict(state.get('model',state),strict=True)
    return net.eval().to(device),digest(path)

def load_component(path,variant,base,max_gain,component,device):
    from model_signed import create_model
    net=create_model(variant,base,max_gain)
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state.get('component')==component:
        if state['config']!={'variant':variant,'base':base,'lambda_max':max_gain}:raise ValueError('Component architecture config mismatch')
        for name,weights in state['modules'].items():getattr(net,name).load_state_dict(weights,strict=True)
        expected=({'tapetum_net','lambda_map_net'} if hasattr(net,'tapetum_net') else {'lambda_map_net'}) if component=='tapetum' else {'refine_net'}
        if set(state['modules'])!=expected:raise ValueError('Missing/unexpected component weights.')
        net.developer_training_ablation=state.get('training_ablation')
    else:net.load_state_dict(state.get('model',state),strict=True)
    return net.eval().to(device)

def folders(run,tag,sample):
    return (run/'1-DecomNet'/sample,run/'2-Auxiliary-Signals'/sample,
            run/'3-Tapetum-Module'/tag/sample,run/'4-Reconstruction-and-Refinement'/tag/sample)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['decomnet','signals','tapetum','reconstruction','compare'])
    p.add_argument('--dataset',required=True);p.add_argument('--dataset-root',type=Path,required=True)
    p.add_argument('--split',choices=['Train','Validation','Test'],default='Test')
    p.add_argument('--output',type=Path,default=ROOT/'outputs');p.add_argument('--run',required=True)
    p.add_argument('--candidate',default='baseline');p.add_argument('--tapetum-candidate')
    p.add_argument('--checkpoint',type=Path);p.add_argument('--backend',choices=['tf3c','torch3c'],default='tf3c')
    p.add_argument('--variant',default='baseline');p.add_argument('--base',type=int,default=128);p.add_argument('--lambda-max',type=float,default=1.35)
    p.add_argument('--hf-pool-size',type=int,default=15);p.add_argument('--device',default='cpu');p.add_argument('--limit',type=int);p.add_argument('--unpaired',action='store_true')
    p.add_argument('--no-rgb',action='store_true');p.add_argument('--no-dark',action='store_true');p.add_argument('--allow-counterfactual',action='store_true');p.add_argument('--no-spatial',action='store_true');p.add_argument('--no-d-signal',action='store_true');p.add_argument('--no-hf-signal',action='store_true');p.add_argument('--fixed-spatial-gain',type=float,default=1.);p.add_argument('--detail-source',choices=['HF','L_HF'],default='HF')
    p.add_argument('--baseline',default='baseline');p.add_argument('--iqa',nargs='*',default=[]);p.add_argument('--metrics',nargs='*',default=None);p.add_argument('--comparison-label',default='')
    a=p.parse_args()
    run=a.output/safe_name(a.dataset)/safe_name(a.split)/safe_name(a.run)
    tag=str(safe_name(a.candidate))
    low=a.dataset_root/a.split/'Low';normal=None if a.unpaired else a.dataset_root/a.split/'Normal'
    items=pair_samples(low,normal)
    if a.limit is not None:
        if a.limit<=0:raise ValueError('Positive limit required.')
        items=items[:a.limit]
    spec={'dataset':a.dataset,'split':a.split,'diagnostic_reference_assisted':(a.dataset_root/'intervention-manifest.json').exists(),'samples':{k:{'low_sha256':digest(l),'normal_sha256':digest(n) if n else None,'low_npy_sha256':dataset_record(a.dataset_root,l)['npy_sha256'],'normal_npy_sha256':dataset_record(a.dataset_root,n)['npy_sha256'] if n else None} for k,l,n in items}}
    manifest=run/'dataset.json'
    if a.stage=='decomnet':
        if not a.checkpoint:raise ValueError('Explicit DecomNet checkpoint required.')
        run.mkdir(parents=True,exist_ok=False);manifest.write_text(json.dumps(spec,indent=2,sort_keys=True))
        model,weight_id=load_decom(a.checkpoint,a.backend,a.device)
    else:
        if json.loads(manifest.read_text())!=spec:raise ValueError('Dataset/split/sample manifest mismatch.')
        if a.stage in ('tapetum','reconstruction') and a.checkpoint:
            model=load_component(a.checkpoint,a.variant,a.base,a.lambda_max,a.stage,a.device);weight_id=digest(a.checkpoint)
        else:model=None;weight_id=None
    if a.stage=='compare':
        from comparison import compare
        compare(run,items,a.baseline,tag,a.device,a.iqa,dataset_root=a.dataset_root,selected=a.metrics,label=a.comparison_label);return
    for sample,lowpath,_ in items:
        d,s,t,r=folders(run,tag,sample)
        if a.stage=='decomnet':
            decomnet.run(read_dataset_image(a.dataset_root,lowpath,a.device),model,d,sample=sample,weight_id=weight_id,backend=a.backend,source_id=digest(lowpath))
        elif a.stage=='signals': auxiliary_signals.run(d,s,a.device,a.hf_pool_size)
        elif a.stage=='tapetum':
            if model is None:raise ValueError('Explicit trained Tapetum checkpoint required.')
            tapetum_module.run(d,s,t,model,weight_id=weight_id,variant=a.variant,device=a.device,rgb=not a.no_rgb,dark=not a.no_dark,spatial=not a.no_spatial,d_signal=not a.no_d_signal,fixed_gain=a.fixed_spatial_gain,allow_counterfactual=a.allow_counterfactual)
        elif a.stage=='reconstruction':
            if a.tapetum_candidate:t=folders(run,str(safe_name(a.tapetum_candidate)),sample)[2]
            reconstruction.run(d,s,t,r,model,weight_id=weight_id,variant=a.variant if model is not None else 'base',device=a.device,hf_signal=not a.no_hf_signal,detail_source=a.detail_source,allow_counterfactual=a.allow_counterfactual)
        print(a.stage,sample,flush=True)
if __name__=='__main__':main()
