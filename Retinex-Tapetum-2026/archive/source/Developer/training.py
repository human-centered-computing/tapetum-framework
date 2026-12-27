"""Train exactly one learnable component on immutable cached Train tensors."""
import argparse,json,random,sys,os
from pathlib import Path
from developer import ROOT,safe_name,load_component,folders
from tensor_io import read_stage,read_image,upstream,digest,pair_samples
from dataset_arrays import read as read_dataset_image,record as dataset_record
import torch
import torch.nn.functional as F
from model_signed import create_model,SignedRetinexTapetum,signed_illumination
from tapetum_module import tapetum_forward

def _patch(maps,crop,rng):
    h,w=next(iter(maps.values())).shape[-2:]
    if min(h,w)<crop:raise ValueError('Training crop exceeds image.')
    a,b=rng.randrange(h-crop+1),rng.randrange(w-crop+1)
    return {k:v[...,a:a+crop,b:b+crop] for k,v in maps.items()}

def train(component,argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',required=True);p.add_argument('--dataset-root',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'outputs');p.add_argument('--input-run',required=True);p.add_argument('--experiment',required=True)
    p.add_argument('--models-root',type=Path,default=ROOT);p.add_argument('--allow-reference-assisted-training',action='store_true');p.add_argument('--no-spatial',action='store_true');p.add_argument('--no-d-signal',action='store_true');p.add_argument('--fixed-spatial-gain',type=float,default=1.);p.add_argument('--no-hf-signal',action='store_true');p.add_argument('--detail-source',choices=['HF','L_HF'],default='HF');p.add_argument('--no-rgb',action='store_true');p.add_argument('--no-dark',action='store_true');p.add_argument('--tapetum-candidate',default='baseline');p.add_argument('--init-checkpoint',type=Path)
    p.add_argument('--variant',default='baseline');p.add_argument('--base',type=int,default=128);p.add_argument('--lambda-max',type=float,default=1.35)
    p.add_argument('--epochs',type=int,default=120);p.add_argument('--batch-size',type=int,default=1);p.add_argument('--crop',type=int,default=256);p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--val-ratio',type=float,default=.1);p.add_argument('--device',default='cpu')
    a=p.parse_args(argv)
    if a.epochs<1 or a.batch_size<1 or a.crop<2 or not 0<a.val_ratio<1 or a.lr<=0:raise ValueError('Invalid training settings.')
    dataset=safe_name(a.dataset);run=a.output/dataset/'Train'/safe_name(a.input_run)
    spec=json.loads((run/'dataset.json').read_text())
    diagnostic=(a.dataset_root/'intervention-manifest.json').exists() or spec.get('diagnostic_reference_assisted',False)
    if diagnostic:print('REFERENCE-ASSISTED DIAGNOSTIC TRAINING — not an original low-light benchmark.',flush=True)
    if spec['split']!='Train' or spec['dataset']!=a.dataset:raise ValueError('Training uses only the Train split.')
    items=pair_samples(a.dataset_root/'Train'/'Low',a.dataset_root/'Train'/'Normal')
    item_map={k:(l,n) for k,l,n in items}
    ids=sorted(spec['samples'])
    if len(ids)<2:raise ValueError('At least two training samples required for held-out validation.')
    for k in ids:
        low,normal=item_map[k]; entry=spec['samples'][k]
        if digest(low)!=entry['low_sha256'] or digest(normal)!=entry['normal_sha256'] or dataset_record(a.dataset_root,low)['npy_sha256']!=entry['low_npy_sha256'] or dataset_record(a.dataset_root,normal)['npy_sha256']!=entry['normal_npy_sha256']:raise ValueError('Dataset content changed.')
    rng=random.Random(a.seed);rng.shuffle(ids);nval=max(1,min(len(ids)-1,round(len(ids)*a.val_ratio)))
    val_ids=ids[:nval];train_ids=ids[nval:];torch.manual_seed(a.seed)
    net=load_component(a.init_checkpoint,a.variant,a.base,a.lambda_max,component,a.device) if a.init_checkpoint else create_model(a.variant,a.base,a.lambda_max).to(a.device)
    names=(['tapetum_net','lambda_map_net'] if hasattr(net,'tapetum_net') else ['lambda_map_net']) if component=='tapetum' else ['refine_net']
    if component!='tapetum' and (a.no_rgb or a.no_dark or a.no_spatial or a.no_d_signal):raise ValueError('RGB/dark switches belong to Tapetum training.')
    rgb_enabled=hasattr(net,'tapetum_net') and not a.no_rgb
    dark_enabled=getattr(net,'darkness_gate',True) and not a.no_dark
    if component=='reconstruction' and a.detail_source=='L_HF' and a.variant.startswith('refine-sis'):raise ValueError('SIS requires HF source.')
    ablation={'rgb':rgb_enabled,'dark':dark_enabled,'spatial':not a.no_spatial,'d_signal':not a.no_d_signal,'fixed_gain':a.fixed_spatial_gain} if component=='tapetum' else {'hf':not a.no_hf_signal,'detail_source':a.detail_source}
    active_names=[n for n in names if (n!='tapetum_net' or rgb_enabled) and (n!='lambda_map_net' or not a.no_spatial)]
    if not active_names:raise ValueError('Both trainable Tapetum branches disabled; use identity inference without training.')
    for param in net.parameters():param.requires_grad_(False)
    params=[]
    for name in active_names:
        for param in getattr(net,name).parameters():param.requires_grad_(True);params.append(param)
    optimizer=torch.optim.Adam(params,lr=a.lr)
    folder=a.models_root/('3-Tapetum-Module' if component=='tapetum' else '4-Reconstruction-and-Refinement')/'models'/dataset/safe_name(a.experiment)
    folder.mkdir(parents=True,exist_ok=False)
    dependency={}
    for k in ids:
        d,s,t,_=folders(run,a.tapetum_candidate,k)
        dependency[k]={'decomnet':upstream(d),'signals':upstream(s)}
        if component=='reconstruction':dependency[k]['tapetum']=upstream(t)
    config={'variant':a.variant,'base':a.base,'lambda_max':a.lambda_max}
    protocol={'component':component,'dataset':a.dataset,'config':config,'train_ids':train_ids,'validation_ids':val_ids,
              'seed':a.seed,'epochs':a.epochs,'batch_size':a.batch_size,'crop':a.crop,'learning_rate':a.lr,'objective':'L1 RGB, clamped inference output measured separately',
              'diagnostic_reference_assisted':diagnostic,'training_ablation':ablation,'active_trainable_modules':active_names,'upstream':dependency,'dataset_manifest_sha256':digest(run/'dataset.json'),'init_checkpoint_sha256':digest(a.init_checkpoint) if a.init_checkpoint else None}
    (folder/'training.json').write_text(json.dumps(protocol,indent=2))
    def loss_for(k,rng):
        d,s,t,_=folders(run,a.tapetum_candidate,k)
        x,dm=read_stage(d,['low','R','L'],a.device,expected_stage='decomnet')
        y,sm=read_stage(s,['HF','D','L_HF'],a.device,expected_stage='auxiliary')
        if sm['provenance']['decomnet']!=upstream(d):raise ValueError('Stale fixed signals.')
        maps={**x,**y,'target':read_dataset_image(a.dataset_root,item_map[k][1],a.device)}
        if any(v.shape[-2:]!=maps['low'].shape[-2:] for v in maps.values()):raise ValueError('Aligned targets required.')
        if component=='reconstruction':
            z,tm=read_stage(t,['T','Lambda','I_base'],a.device,expected_stage='tapetum')
            if tm['provenance']['decomnet']!=upstream(d) or tm['provenance']['signals']!=upstream(s):raise ValueError('Stale Tapetum output.')
            maps.update(z)
        v=_patch(maps,a.crop,rng)
        if component=='tapetum':
            pred=tapetum_forward(net,v['low'],v['R'],v['L'],v['D'],**ablation)['I_base']
        else:
            base=v['I_base']
            detail=v[a.detail_source] if not a.no_hf_signal else torch.zeros_like(v[a.detail_source])
            if a.variant.startswith('refine-'):
                hf=detail
                if not a.no_hf_signal and a.variant.startswith('refine-sis'):
                    from model_refinement import structural_information_signal
                    hf,_=structural_information_signal(v['low'],hf)
                res=net.refine_net(torch.cat([base,hf,v['T']],1))
            else:res=net.refine_net(torch.cat([v['low'],base,v['T'],v['Lambda'],detail],1))
            pred=base+res
        return F.l1_loss(pred,v['target'])
    best=float('inf')
    for epoch in range(1,a.epochs+1):
        net.train(); losses=[];order=train_ids.copy(); random.Random(a.seed+epoch).shuffle(order)
        for start in range(0,len(order),a.batch_size):
            batch=order[start:start+a.batch_size];optimizer.zero_grad()
            for i,k in enumerate(batch,start):
                loss=loss_for(k,random.Random(a.seed+epoch*100000+i))
                if not torch.isfinite(loss):raise ValueError('Non-finite training loss.')
                (loss/len(batch)).backward();losses.append(float(loss.detach()))
            optimizer.step()
        net.eval()
        with torch.no_grad(): validation=sum(float(loss_for(k,random.Random(a.seed+i))) for i,k in enumerate(val_ids))/len(val_ids)
        if not __import__('math').isfinite(validation):raise ValueError('Non-finite validation loss.')
        state={'component':component,'config':config,'training_ablation':ablation,'diagnostic_reference_assisted':diagnostic,'epoch':epoch,'validation_l1':validation,
               'modules':{name:getattr(net,name).state_dict() for name in names}}
        def save(path):
            tmp=path.with_suffix('.partial');torch.save(state,tmp);os.replace(tmp,path)
        save(folder/'last.pt')
        if validation<best:best=validation;save(folder/'best.pt')
        row={'epoch':epoch,'train_l1':sum(losses)/len(losses),'validation_l1':validation}
        with (folder/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(row,flush=True)
    return folder
