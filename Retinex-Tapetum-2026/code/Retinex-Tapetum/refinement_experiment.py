"""Frozen Base; compare one residual intervention at a time without using Test."""
import argparse,copy,statistics,random,math
from pathlib import Path
import torch
import workflow as w
from joint_losses import WEIGHTS,multiscale_signed_gradient_loss,lab_chroma_loss,color_residual_loss,edge_aware_noise_loss
from losses import charbonnier_loss,ssim_loss
from config import JOINT_DEFAULTS,load_profile,dataset_label
from legacy_refinement import CNN64Refinement
from shared_refinement import SharedRefinement, CONTRACT, features as shared_features, objective as shared_objective

def objective(final,normal,low,gradient=0.,color=0.,ssim_weight=.35,edge_noise_weight=0.):
    # Scaling alpha is the only change when optional weight switches are zero.
    loss=WEIGHTS['Refinement']['charbonnier']*charbonnier_loss(final,normal)+ssim_weight*ssim_loss(final,normal)
    if edge_noise_weight:loss+=edge_noise_weight*edge_aware_noise_loss(final,low,normal)
    if gradient:loss+=gradient*multiscale_signed_gradient_loss(final,normal)
    if color:loss+=color*(lab_chroma_loss(final,normal)+color_residual_loss(final,normal))
    return loss

def run(dataset,checkpoint,out,epochs=100,alpha=1.,gradient=0.,color=0.,mode='linear',head='cnn64',ssim_weight=.35,edge_noise_weight=0.,device='cuda',resume=False,overwrite=False,backup=True,png=False,visual_root=None,profile_name="auto"):
    if head not in ('cnn64','original','shared64'):raise ValueError('Invalid refinement head')
    if mode not in ('linear','tanh'):raise ValueError('Invalid residual mode')
    if not(0<alpha<=1 and epochs>=1 and min(gradient,color,ssim_weight,edge_noise_weight)>=0 and all(math.isfinite(x) for x in [alpha,gradient,color,ssim_weight,edge_noise_weight])):raise ValueError('Invalid experiment parameters')
    if out.exists() and not overwrite:raise FileExistsError('Prior model preserved; use a new experiment output')
    b=torch.load(checkpoint,map_location=device,weights_only=True);p=b['protocol']
    if b.get('phase')!='base':raise ValueError('Input must be a Base-stage best checkpoint')
    if w.checkpoint_attention_hf(p):raise ValueError('Current T22 architecture required')
    tr=w.pairs(dataset,'Train');va=[]
    print(f'Official split: {len(tr)} Train pairs; 0 held out for validation',flush=True)
    if w.fingerprint(tr)!=p['train'] or w.fingerprint(va)!=p['validation']:raise ValueError('Train/validation differs from frozen Base')
    m=w.RetinexTapetum(base=p['base'],attention_high_frequency=False).to(device)
    base_state={k:v for k,v in b['model'].items() if not k.startswith('refine_net.')}
    missing,unexpected=m.load_state_dict(base_state,strict=False)
    if unexpected or any(not k.startswith('refine_net.') for k in missing):raise ValueError('Frozen Base architecture differs')
    torch.manual_seed(p['seed'])
    if head=='cnn64':m.refine_net=CNN64Refinement().to(device)
    if head=='shared64':m.refine_net=SharedRefinement().to(device)
    for mod in (m.decom_net,m.tapetum_net,m.lambda_map_net):mod.requires_grad_(False);mod.eval()
    m.refine_net.alpha=alpha;m.refine_net.residual_mode=mode
    torch.manual_seed(p['seed'])
    refine_profile=load_profile(profile_name,dataset_label(dataset))
    opt=torch.optim.Adam(m.refine_net.parameters(),lr=refine_profile['defaults']['refinement_lr'])
    profile=copy.deepcopy(p.get('profile',{'defaults':copy.deepcopy(JOINT_DEFAULTS)}))
    profile['defaults']['refinement_alpha']=alpha
    proto=copy.deepcopy(p);proto.update(loss_protocol=w.REFINEMENT_EXPERIMENT_PROTOCOL,
        training_mode='refinement-only',learning_rate_schedule='phase-local epochs 1-20 initial lr; epoch 21+ initial lr * 0.1',checkpoint_selection='terminal_epoch',data_split='official_train_test',base_only=False,refinement_epochs=epochs,profile=profile,sources=w.sources(),
        base_checkpoint_sha=w.sha(checkpoint),refinement_profile={k:v for k,v in refine_profile.items() if k!='domains'},refinement_objective=dict(alpha=alpha,mode=mode,head=head,multiscale_gradient=gradient,color=color,ssim_weight=ssim_weight,edge_noise_weight=edge_noise_weight))
    if head=='shared64':proto['shared_refinement']=CONTRACT
    proto['weights']['Refinement']=copy.deepcopy(refine_profile['weights']['Refinement'])
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=out.parent/('.pending-refinement-'+w.stamp());first=0;history=[];best=float('inf')
    if resume:
        import json
        for candidate in sorted(out.parent.glob('.pending-refinement-*'),reverse=True):
            if (candidate/'protocol.json').is_file() and (candidate/'last.pt').is_file() and json.loads((candidate/'protocol.json').read_text())==proto:
                stage=candidate;state=torch.load(stage/'last.pt',map_location=device,weights_only=True);m.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);first=state['epoch'];history=state['history'];best=state['best'];break
    stage.mkdir(exist_ok=True);w.atomic_json(stage/'protocol.json',proto)
    original=copy.deepcopy(WEIGHTS);WEIGHTS.clear();WEIGHTS.update(copy.deepcopy(p['weights']));WEIGHTS['Refinement']=copy.deepcopy(refine_profile['weights']['Refinement'])
    def forward(x,y,ctx):
        with torch.no_grad():
            v=m(x,attention_context=ctx,refinement_enabled=False)
            feats=shared_features(x,v['base_enhanced'],v['reflectance_low'],v['illumination_low'],v['frequency_high']) if head=='shared64' else torch.cat([x,v['base_enhanced'],v['tapetum_attention'],v['lambda_map'].expand_as(v['tapetum_attention']),v['frequency_high']],1)
        final=v['base_enhanced']+m.refine_net(feats)
        return shared_objective(final,y,x,WEIGHTS['Refinement']['charbonnier'],ssim_weight,edge_noise_weight) if head=='shared64' else objective(final,y,x,gradient,color,ssim_weight,edge_noise_weight)
    try:
        for ep in range(first,epochs):
            phase_lr=refine_profile["defaults"]["refinement_lr"]*(1. if ep<20 else .1)
            for group in opt.param_groups:group["lr"]=phase_lr
            m.refine_net.train();scores=[]
            for x,y,ctx in w.batch(tr,p['batch'],p['crop'],p['seed'],ep if head=='shared64' else p['epochs']+ep,device):
                opt.zero_grad(set_to_none=True);loss=forward(x,y,ctx);loss.backward()
                torch.nn.utils.clip_grad_norm_(m.refine_net.parameters(),refine_profile['defaults']['refinement_grad_clip'],error_if_nonfinite=True);opt.step();scores.append(float(loss.detach()))
            m.eval()
            val=statistics.mean(scores)
            history.append(dict(epoch=ep+1,phase='refinement',phase_epoch=ep+1,train=val,lr=phase_lr))
            improved=True;best=val
            state=dict(model=m.state_dict(),optimizer=opt.state_dict(),protocol=proto,phase='refinement',epoch=ep+1,history=history,best=best)
            if improved:w.atomic_pt(stage/'best.pt',state)
            w.atomic_pt(stage/'last.pt',state)
            print(f'Refinement | Epoch {ep+1}/{epochs} | loss {history[-1]["train"]:.6f} | terminal checkpoint',flush=True)
            if png:
                try:
                    with torch.no_grad():
                        k,a,z=tr[0];x,y,ctx=w.center(a,z,p['crop'],device);v=m(x,attention_context=ctx)
                        dest=(Path(visual_root) if visual_root else stage/'TrainingVisuals')/'refinement'/f'epoch-{ep+1:04d}'/k
                        names=w.export_pngs(dest,v,x,y,True,raw_intermediates=True,residual_scale=alpha)
                        import numpy as np
                        np.save(dest/'EnhancedRaw.npy',w.array(v['raw_enhanced'])[0])
                        w.ev.montage(dest/'Preview.png',[(n,dest/(n+'.png')) for n in names])
                        print('PNG_PREVIEW:'+str(dest/'Preview.png'),flush=True)
                except Exception as exc:print('Preview skipped; checkpoint preserved:',exc,flush=True)
        for k,v in b['model'].items():
            if not k.startswith('refine_net.') and not torch.equal(v.to(device),m.state_dict()[k]):raise AssertionError('Frozen Base changed: '+k)
        w.atomic_json(stage/'history.json',history);w.atomic_json(stage/'Hyperparameters.json',proto)
        w.atomic_json(stage/'complete.json',dict(protocol=proto,best_sha=w.sha(stage/'best.pt'),base_best_sha=w.sha(checkpoint),history=history))
        w.promote(stage,out,backup)
    finally:WEIGHTS.clear();WEIGHTS.update(original)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('dataset','checkpoint','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--alpha',type=float,default=1.)
    p.add_argument('--mode',choices=('linear','tanh'),default='linear');p.add_argument('--head',choices=('cnn64','original','shared64'),default='cnn64');p.add_argument('--ssim-weight',type=float,default=1.);p.add_argument('--edge-noise-weight',type=float,default=1.);p.add_argument('--gradient',type=float,default=0.);p.add_argument('--color',type=float,default=0.)
    p.add_argument('--visual-root',type=Path);p.add_argument('--profile-name',default='auto');p.add_argument('--device',default='cuda');p.add_argument('--resume',action='store_true');p.add_argument('--overwrite',action='store_true');p.add_argument('--png',action='store_true')
    run(**vars(p.parse_args()))
if __name__=='__main__':main()
