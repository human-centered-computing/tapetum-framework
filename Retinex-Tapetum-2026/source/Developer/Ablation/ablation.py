"""Controlled multi-switch Developer ablation from immutable stage-1/2 tensors."""
import argparse,itertools,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from developer import safe_name
from tensor_io import digest,read_manifest,pair_samples
from dataset_arrays import record as dataset_record

def tag(prefix,rgb,spatial,signals,refine):
    disabled=[name for active,name in ((rgb,'RGB-Tapetum'),(spatial,'Darkness-Gated-Spatial-Amplification'),(signals,'Signal'),(refine,'Reconstructor')) if not active]
    return prefix+(''.join('-without-'+name for name in disabled) if disabled else '-full')

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--action',choices=['test','matrix','train-tapetum','train-reconstruction'],default='test')
    p.add_argument('--home',type=Path,required=True);p.add_argument('--dataset',required=True);p.add_argument('--dataset-root',type=Path,required=True)
    p.add_argument('--split',choices=['Train','Test'],default='Test');p.add_argument('--run',required=True);p.add_argument('--prefix',default='Retinex-Tapetum')
    p.add_argument('--decom-weights');p.add_argument('--decom-backend',choices=['tf3c','torch3c'],default='tf3c')
    p.add_argument('--tapetum-weights');p.add_argument('--refiner-weights');p.add_argument('--variant',default='baseline');p.add_argument('--refiner-variant',default='baseline')
    p.add_argument('--base',type=int,default=128);p.add_argument('--lambda-max',type=float,default=1.35)
    p.add_argument('--no-rgb',action='store_true');p.add_argument('--no-spatial',action='store_true');p.add_argument('--no-signals',action='store_true');p.add_argument('--no-refine',action='store_true')
    p.add_argument('--fixed-spatial-gain',type=float,default=1.);p.add_argument('--hf-pool-size',type=int,default=15)
    p.add_argument('--device',default='cuda');p.add_argument('--unpaired',action='store_true');p.add_argument('--limit',type=int,default=0)
    p.add_argument('--epochs',type=int,default=120);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--crop',type=int,default=48);p.add_argument('--lr',type=float,default=.001);p.add_argument('--seed',type=int,default=42);p.add_argument('--val-ratio',type=float,default=.1)
    p.add_argument('--allow-reference-assisted-training',action='store_true');p.add_argument('--iqa',nargs='*',default=[]);p.add_argument('--metrics',nargs='*',default=None);p.add_argument('--comparison-label',default='');p.add_argument('--allow-counterfactual',action='store_true')
    a=p.parse_args(argv)
    for n in (a.dataset,a.run,a.prefix):safe_name(n)
    if '/' in a.prefix or '/' in a.run:raise ValueError('Use single experiment/run names.')
    split='Train' if a.action.startswith('train-') else a.split
    if a.action.startswith('train-') and a.unpaired:raise ValueError('Paired Train data required.')
    run=a.home/'outputs'/a.dataset/split/a.run
    items=pair_samples(a.dataset_root/split/'Low',None if a.unpaired else a.dataset_root/split/'Normal')
    if a.limit:items=items[:a.limit]
    ids={k for k,_,_ in items}
    common=['--dataset',a.dataset,'--dataset-root',str(a.dataset_root),'--split',split,'--output',str(a.home/'outputs'),'--run',a.run,'--device',a.device,'--base',str(a.base),'--lambda-max',str(a.lambda_max)]
    if a.limit:common+=['--limit',str(a.limit)]
    if a.unpaired:common+=['--unpaired']
    def call(stage,args=()):subprocess.run([sys.executable,str(ROOT/'developer.py'),stage,*common,*args],check=True)
    def done(folder):
        if not folder.exists():return False
        entries={q.name for q in folder.iterdir() if q.is_dir() and (q/'manifest.json').exists()}
        if entries!=ids:raise ValueError('Partial or different sample cache: '+str(folder))
        return True
    if not (run/'dataset.json').exists():
        if not a.decom_weights:raise ValueError('Provide fixed DecomNet checkpoint for initial cache.')
        call('decomnet',['--checkpoint',a.decom_weights,'--backend',a.decom_backend])
    if not done(run/'1-DecomNet'):raise ValueError('Missing complete decomposition cache.')
    desired={'dataset':a.dataset,'split':split,'diagnostic_reference_assisted':(a.dataset_root/'intervention-manifest.json').exists(),
             'samples':{k:{'low_sha256':digest(l),'normal_sha256':digest(n) if n else None,
                           'low_npy_sha256':dataset_record(a.dataset_root,l)['npy_sha256'],
                           'normal_npy_sha256':dataset_record(a.dataset_root,n)['npy_sha256'] if n else None} for k,l,n in items}}
    if json.loads((run/'dataset.json').read_text())!=desired:raise ValueError('Developer dataset was replaced or differs from frozen cache; choose new run ID.')
    if not done(run/'2-Auxiliary-Signals'):call('signals',['--hf-pool-size',str(a.hf_pool_size)])
    for k in ids:
        if read_manifest(run/'2-Auxiliary-Signals'/k)['provenance'].get('pool_size')!=a.hf_pool_size:raise ValueError('HF configuration mismatch; choose new frozen run.')
    def switches(rgb,spatial,signals):
        opts=['--fixed-spatial-gain',str(a.fixed_spatial_gain)]
        if not rgb:opts+=['--no-rgb']
        if not spatial:opts+=['--no-spatial']
        if not signals:opts+=['--no-d-signal']
        return opts
    def t_case(case,rgb,spatial,signals):
        if not a.tapetum_weights:raise ValueError('Explicit Tapetum checkpoint required.')
        folder=run/'3-Tapetum-Module'/case
        if done(folder):
            for k in ids:
                q=read_manifest(folder/k)['provenance']
                wanted={'checkpoint':digest(a.tapetum_weights),'variant':a.variant,'rgb':rgb,'spatial':spatial,'d_signal':signals,'fixed_gain':a.fixed_spatial_gain}
                if any(q.get(x)!=v for x,v in wanted.items()):raise ValueError('Existing ablation is a different experiment; change prefix.')
            return
        args=['--candidate',case,'--checkpoint',a.tapetum_weights,'--variant',a.variant,*switches(rgb,spatial,signals)]
        if a.allow_counterfactual:args+=['--allow-counterfactual']
        call('tapetum',args)
    def infer(rgb,spatial,signals,refine):
        case=tag(a.prefix,rgb,spatial,signals,refine)
        if refine and not a.refiner_weights:raise ValueError('Refiner enabled but checkpoint missing.')
        t_case(case,rgb,spatial,signals)
        folder=run/'4-Reconstruction-and-Refinement'/case
        if not done(folder):
            args=['--candidate',case,'--tapetum-candidate',case,'--variant',a.refiner_variant]
            if refine:args+=['--checkpoint',a.refiner_weights]
            if not signals:args+=['--no-hf-signal']
            if a.allow_counterfactual:args+=['--allow-counterfactual']
            call('reconstruction',args)
        return case
    current=(not a.no_rgb,not a.no_spatial,not a.no_signals,not a.no_refine)
    if a.action.startswith('train-'):
        rgb,spatial,signals,refine=current
        case=tag(a.prefix,*current)
        common_train=['--dataset',a.dataset,'--dataset-root',str(a.dataset_root),'--models-root',str(a.home),'--output',str(a.home/'outputs'),'--input-run',a.run,'--experiment',case,'--base',str(a.base),'--lambda-max',str(a.lambda_max),'--epochs',str(a.epochs),'--batch-size',str(a.batch_size),'--crop',str(a.crop),'--lr',str(a.lr),'--seed',str(a.seed),'--val-ratio',str(a.val_ratio),'--device',a.device]
        if a.allow_reference_assisted_training:common_train+=['--allow-reference-assisted-training']
        if a.action=='train-tapetum':
            if not rgb and not spatial:raise ValueError('No learnable Tapetum branch active; use identity inference.')
            args=['--variant',a.variant,*switches(rgb,spatial,signals)]
            if a.tapetum_weights:args+=['--init-checkpoint',a.tapetum_weights]
            script=ROOT/'3-Tapetum-Module/train_tapetum.py'
        else:
            if not refine:raise ValueError('Reconstructor disabled: no refinement training required.')
            t_case(case,rgb,spatial,signals)
            args=['--variant',a.refiner_variant,'--tapetum-candidate',case]
            if not signals:args+=['--no-hf-signal']
            if a.refiner_weights:args+=['--init-checkpoint',a.refiner_weights]
            script=ROOT/'4-Reconstruction-and-Refinement/train_reconstruction.py'
        subprocess.run([sys.executable,str(script),*common_train,*args],check=True);return
    baseline=infer(True,True,True,bool(a.refiner_weights))
    choices=list(itertools.product((True,False),repeat=4)) if a.action=='matrix' else [current]
    results=[]
    for switches_tuple in choices:
        if switches_tuple[-1] and not a.refiner_weights:
            if a.action=='matrix':continue
            raise ValueError('Refinement enabled; provide checkpoint.')
        case=infer(*switches_tuple)
        if case!=baseline:
            target=run/'Comparison'/(baseline+'__vs__'+case+('--'+a.comparison_label if a.comparison_label else ''))
            if not target.exists():
                opts=['--baseline',baseline,'--candidate',case,'--iqa',*a.iqa,'--comparison-label',a.comparison_label]
                if a.metrics is not None:opts+=['--metrics',*a.metrics]
                call('compare',opts)
            results.append(str(target))
    report={'dataset':a.dataset,'split':split,'baseline':baseline,'comparisons':results,'mode':'fixed-weight inference ablation (not separately retrained)'}
    print(json.dumps(report,indent=2));(run/(a.prefix+'-ablation-report.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
