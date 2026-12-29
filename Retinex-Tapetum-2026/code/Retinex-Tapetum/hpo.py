"""Optuna structural -> perceptual -> PSNR search; Train-only split.
No run on import; use --start. A dataset config is exported only on explicit publish.
"""
import argparse,copy,hashlib,json,math,random,statistics,pprint
from pathlib import Path
import numpy as np
import torch
from config import load_profile,HPO_DEFAULTS,dataset_key,dataset_label,CONFIG_DIR
from model import RetinexTapetum,CNN64Refinement
from joint_losses import joint_objective,WEIGHTS
from losses import charbonnier_loss,ssim_loss
from shared_refinement import SharedRefinement, features as shared_features, objective as shared_objective
from workflow import pairs,fingerprint,batch,load,tensor,array,sources,atomic_json,atomic_pt
from evaluate_metrics import MetricEngine

STAGES=('structure','perceptual','psnr')
def split_train(dataset,seed):
    data=pairs(dataset,'Train');random.Random(42).shuffle(data)
    n=max(1,round(len(data)*.1))
    if n>=len(data):raise ValueError('Need at least two train pairs')
    return data[n:],data[:n]

def get_value(profile,key):
    if '.' not in key:return profile['defaults'][key]
    g,k=key.split('.',1);return profile['weights'][g][k]

def set_value(profile,key,value):
    if '.' not in key:profile['defaults'][key]=value
    else:
        g,k=key.split('.',1);profile['weights'][g][k]=value

def score(metrics,stage,guards):
    if 'ssim' in guards and metrics['ssim']<guards['ssim']:return -1e6
    if 'lpips' in guards and metrics['lpips']>guards['lpips']:return -1e6
    return {'structure':lambda:metrics['ssim'],'perceptual':lambda:-metrics['lpips'],'psnr':lambda:metrics['psnr']}[stage]()

def trial_train(profile,phase,stage,train,val,epochs,device,engine,trial,guards,eval_every,checkpoint=None,export_checkpoint=None,checkpoint_protocol=None):
    defaults=profile['defaults'];torch.manual_seed(defaults['seed'])
    model=RetinexTapetum(base=defaults['base']).to(device)
    model.refine_net.alpha=defaults['refinement_alpha']
    if phase=='refinement':
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        if state.get('phase')!='base':raise ValueError('Refinement search requires the completed Base best checkpoint.')
        base_state={k:v for k,v in state['model'].items() if not k.startswith('refine_net.')}
        missing,unexpected=model.load_state_dict(base_state,strict=False)
        if unexpected or any(not k.startswith('refine_net.') for k in missing):raise ValueError('Frozen Base architecture differs')
        torch.manual_seed(defaults['seed']);model.refine_net=SharedRefinement().to(device)
        model.refine_net.residual_mode='linear'
        for module in (model.decom_net,model.tapetum_net,model.lambda_map_net):module.requires_grad_(False);module.eval()
    else:model.refine_net.requires_grad_(False)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.Adam(params,lr=defaults['refinement_lr'] if phase=='refinement' else defaults['lr']);saved=copy.deepcopy(WEIGHTS)
    WEIGHTS.clear();WEIGHTS.update(copy.deepcopy(profile['weights']))
    best_value=-math.inf;best_metrics=None;best_epoch=None
    try:
        for epoch in range(epochs):
            phase_lr=(defaults['refinement_lr'] if phase=='refinement' else defaults['lr'])*(1. if epoch<20 else .1)
            for group in opt.param_groups:group['lr']=phase_lr
            model.train()
            if phase=='refinement':
                for module in (model.decom_net,model.tapetum_net,model.lambda_map_net):module.eval()
            for x,y,c in batch(train,defaults['batch_size'],defaults['crop'],defaults['seed'],epoch,device):
                opt.zero_grad(set_to_none=True)
                if phase=='base':
                    out=model(x,y,attention_context=c,refinement_enabled=False)
                    loss,_=joint_objective(out,x,y,model.tapetum_net,model.lambda_map_net,c,include_refinement=False)
                else:
                    with torch.no_grad():
                        out=model(x,attention_context=c,refinement_enabled=False)
                        feats=shared_features(x,out['base_enhanced'],out['reflectance_low'],out['illumination_low'],out['frequency_high'])
                    final=out['base_enhanced']+model.refine_net(feats)
                    loss=shared_objective(final,y,x,WEIGHTS['Refinement']['charbonnier'],WEIGHTS['Refinement']['ssim'],WEIGHTS['Refinement']['edge_aware_noise'])
                loss.backward();torch.nn.utils.clip_grad_norm_(params,defaults['refinement_grad_clip'] if phase=='refinement' else defaults['grad_clip'],error_if_nonfinite=True);opt.step()
            if (epoch+1)%eval_every!=0 and epoch+1!=epochs:continue
            model.eval();rows=[]
            with torch.no_grad():
                for _,low,target in val:
                    x,y=load(low),load(target)
                    out=model(tensor(x[None],device),refinement_enabled=phase=='refinement')
                    pred=np.clip(array(out['enhanced'])[0],0,1)
                    # Same 8-bit metric convention as canonical test.
                    pred=(pred*255).astype(np.uint8).astype(np.float32)/255
                    rows.append(engine.score(pred,x,y))
            metrics={k:statistics.mean(row[k] for row in rows) for k in rows[0]}
            value=score(metrics,stage,guards)
            if value>best_value:
                best_value,best_metrics,best_epoch=value,metrics,epoch+1
                if export_checkpoint is not None:
                    atomic_pt(Path(export_checkpoint),dict(phase=phase,model=model.state_dict(),protocol=checkpoint_protocol,epoch=epoch+1,validation=metrics))
            trial.report(value,epoch+1)
            trial.set_user_attr('validation',best_metrics);trial.set_user_attr('best_epoch',best_epoch)
            print(f'{phase}/{stage} trial {trial.number} epoch {epoch+1}/{epochs}: {metrics}',flush=True)
            # Baseline should always finish. Guard-infeasible candidate can recover.
            if trial.number>0 and value>-1e6 and trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
        return best_value
    finally:
        WEIGHTS.clear();WEIGHTS.update(saved)

def publish_selected(dataset,selected,profile_dir=None):
    target=Path(profile_dir or CONFIG_DIR)/('config-'+dataset_key(dataset_label(dataset))+'.py')
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        import time
        backup=target.with_suffix('.py.backup-'+str(time.time_ns()));backup.write_bytes(target.read_bytes())
    tmp=target.with_suffix('.partial')
    tmp.write_text('PROFILE = '+pprint.pformat(dict(status='optuna-validation-selected',defaults=selected['defaults'],weights=selected['weights'],search=selected['domains']),sort_dicts=True)+'\n')
    tmp.replace(target);print('Profile saved:',target,flush=True)
    return target

def fit_search_base(dataset,out,profile,epochs,eval_every,device):
    # Only the inner Train split fits this artifact. The validation holdout never
    # enters gradient updates; the official Test folder is not accessed at all.
    train,val=split_train(dataset,42)
    protocol=dict(train=fingerprint(train),validation=fingerprint(val),profile=profile,
                  epochs=epochs,eval_every=eval_every,selection='train_only_hpo_base',sources=sources(),
                  hpo_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    token=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:12]
    root=Path(out)/('search-base-'+token);root.mkdir(parents=True,exist_ok=True)
    checkpoint=root/'search-base-best.pt';receipt=root/'complete.json'
    if receipt.is_file() and checkpoint.is_file():
        record=json.loads(receipt.read_text())
        if record==dict(protocol=protocol,sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()):return checkpoint
        raise ValueError('Search Base receipt differs')
    class FixedTrial:
        number=0
        def report(self,*a):pass
        def set_user_attr(self,*a):pass
        def should_prune(self):return False
    print(f'HPO-only Base: {len(train)} fit / {len(val)} inner validation; official Test untouched',flush=True)
    trial_train(profile,'base','psnr',train,val,epochs,device,MetricEngine(['ssim','psnr','lpips'],device),FixedTrial(),{},eval_every,
                export_checkpoint=checkpoint,checkpoint_protocol=protocol)
    if not checkpoint.is_file():raise RuntimeError('Search-only Base checkpoint not saved')
    atomic_json(receipt,dict(protocol=protocol,sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
    return checkpoint

def optimize(dataset,out,*,phase='all',stage='all',profile='default',trials=12,epochs=100,eval_every=5,device='cuda',checkpoint=None,start=False,publish_profile=False,profile_dir=None,initial_override=None):
    if not start:raise ValueError('Explicit --start required; no search started.')
    import optuna
    if min(trials,epochs,eval_every)<1:raise ValueError('Positive search settings required')
    dataset=Path(dataset);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    initial=copy.deepcopy(initial_override) if initial_override is not None else load_profile(profile,dataset_label(dataset),profile_dir)
    if phase=='all':
        if stage!='all':raise ValueError('Combined search runs all objective stages.')
        base_profile=optimize(dataset,out,phase='base',stage='all',trials=trials,epochs=epochs,eval_every=eval_every,device=device,start=True,initial_override=initial)
        search_base=fit_search_base(dataset,out,base_profile,epochs,eval_every,device)
        selected=optimize(dataset,out,phase='refinement',stage='all',trials=trials,epochs=epochs,eval_every=eval_every,device=device,checkpoint=search_base,start=True,initial_override=base_profile)
        if publish_profile:publish_selected(dataset,selected,profile_dir)
        return selected
    if phase=='refinement' and checkpoint is None:
        # A full-Train benchmark Base cannot be used for HPO validation.
        checkpoint=fit_search_base(dataset,out,initial,epochs,eval_every,device)
    train,val=split_train(dataset,initial['defaults']['seed'])
    split=dict(train=fingerprint(train),validation=fingerprint(val))
    if set(split['train']) & set(split['validation']):raise ValueError('Inner split overlap')
    print(f'Optuna {phase}: {len(train)} Train fit + {len(val)} Train validation; official Test excluded',flush=True)
    if phase=='refinement':
        frozen=torch.load(checkpoint,map_location='cpu',weights_only=True)['protocol']
        if frozen.get('train')!=split['train'] or frozen.get('validation')!=split['validation']:raise ValueError('Frozen Base Train/validation split differs')
    receipt=dict(dataset=dataset_label(dataset),phase=phase,profile=initial,split=split,epochs=epochs,eval_every=eval_every,sources=sources(),hpo_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 base_checkpoint_sha=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint else None)
    token=hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest()[:12]
    root=out/(phase+'-'+token);root.mkdir(exist_ok=True);atomic_json(root/'protocol.json',receipt)
    selected=copy.deepcopy(initial);guards={}
    for name in STAGES:
        selected_file=root/(name+'-best.json')
        if stage not in ('all',name):
            if STAGES.index(name)<STAGES.index(stage):
                if not selected_file.exists():raise ValueError(f'Complete {name} first, with identical settings.')
                prior=json.loads(selected_file.read_text());selected=prior['profile'];guards=prior['guards']
            continue
        space=selected['domains'][phase][name]
        # LPIPS is only loaded for perceptual/PSNR; no Test files involved.
        metric_names=['ssim','psnr']+(['lpips'] if name!='structure' else [])
        engine=MetricEngine(metric_names,device)
        trial_base=copy.deepcopy(selected)
        study=optuna.create_study(study_name=f'{phase}-{name}-{token}',storage='sqlite:///'+str((root/'study.db').resolve()),
            direction='maximize',sampler=optuna.samplers.TPESampler(seed=initial['defaults']['seed'],n_startup_trials=min(5,trials)),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5,n_warmup_steps=eval_every),load_if_exists=True)
        baseline={k:get_value(trial_base,k) for k in space}
        study.enqueue_trial(baseline,skip_if_exists=True)
        def objective(trial):
            candidate=copy.deepcopy(trial_base)
            for k,(lo,hi,log) in space.items():
                # A prior selected baseline always remains eligible.
                v=get_value(trial_base,k);lo=min(lo,v);hi=max(hi,v)
                set_value(candidate,k,trial.suggest_float(k,lo,hi,log=log))
            trial.set_user_attr('profile',candidate)
            return trial_train(candidate,phase,name,train,val,epochs,device,engine,trial,guards,eval_every,checkpoint)
        count=sum(t.state.is_finished() for t in study.trials)
        if count<trials:study.optimize(objective,n_trials=trials-count,n_jobs=1)
        feasible=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE and t.value is not None and t.value>-1e6]
        if not feasible:raise RuntimeError(f'No feasible {name} candidate; prior profile preserved.')
        winner=max(feasible,key=lambda t:(t.value,-t.number))
        selected=winner.user_attrs['profile'];metrics=winner.user_attrs['validation']
        if name=='structure':guards['ssim']=metrics['ssim']-HPO_DEFAULTS['ssim_tolerance']
        elif name=='perceptual':guards['lpips']=metrics['lpips']+HPO_DEFAULTS['lpips_tolerance']
        record=dict(stage=name,trial=winner.number,profile=selected,validation=metrics,guards=guards,best_epoch=winner.user_attrs['best_epoch'])
        atomic_json(selected_file,record)
        import csv
        with (root/(name+'-trials.csv')).open('w',newline='') as file:
            writer=csv.writer(file);writer.writerow(['trial','state','objective','params','validation','best_epoch'])
            for t in study.trials:writer.writerow([t.number,t.state.name,t.value,json.dumps(t.params),json.dumps(t.user_attrs.get('validation')),t.user_attrs.get('best_epoch')])
        print('Selected',name,metrics,'guards',guards,flush=True)
        if stage==name:break
    atomic_json(root/'selected.json',dict(profile=selected,guards=guards,stage=stage))
    if publish_profile:
        if stage not in ('all','psnr'):raise ValueError('Publication only after all three search stages.')
        publish_selected(dataset,selected,profile_dir)
    return selected

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--phase',choices=('all','base','refinement'),default='all');p.add_argument('--stage',choices=('all',*STAGES),default='all')
    p.add_argument('--profile',default='default');p.add_argument('--trials',type=int,default=HPO_DEFAULTS['trials']);p.add_argument('--epochs',type=int,default=HPO_DEFAULTS['epochs']);p.add_argument('--eval-every',type=int,default=HPO_DEFAULTS['eval_every'])
    p.add_argument('--device',default='cuda');p.add_argument('--checkpoint',type=Path);p.add_argument('--start',action='store_true');p.add_argument('--publish-profile',action='store_true');p.add_argument('--profile-dir',type=Path)
    optimize(**vars(p.parse_args()))
if __name__=='__main__':main()
