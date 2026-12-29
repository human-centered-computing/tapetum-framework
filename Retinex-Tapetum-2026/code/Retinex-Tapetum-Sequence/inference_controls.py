"""Inference-only ablations; never changes model parameters or training forward."""
from pathlib import Path

def switches(rgb_attention=True,spatial_amplification=True,refinement=True,wiener_high_frequency=True):
    return dict(rgb_attention=bool(rgb_attention),spatial_amplification=bool(spatial_amplification),refinement=bool(refinement),wiener_high_frequency=bool(wiener_high_frequency))

def subset_name(selected):
    return 'T{}-H{}-R{}-W{}'.format(*(int(selected[k]) for k in ('rgb_attention','spatial_amplification','refinement','wiener_high_frequency')))

def ablation_result_path(out,selected):
    """Independent sibling for each subset. Canonical all-on destination unchanged."""
    out=Path(out)
    return out if all(selected.values()) else out.with_name(out.name+'-Ablation-'+subset_name(selected))

def infer(model,low,selected):
    """Same learned forward when all on; otherwise physically explicit bypasses."""
    if all(selected.values()):return model(low)
    import torch
    from model import rgb_to_luminance,wiener_guide,spatial_budgets
    R,L=model.decom_net(low)
    D=(1-rgb_to_luminance(L)).clamp(0,1)
    lower,upper=spatial_budgets(L)
    if selected['refinement'] or selected['wiener_high_frequency']:
        from shared_refinement import wiener_guide as shared_guide
        clean_R,clean_L,hf=(shared_guide if getattr(model.refine_net,'shared_contract',None) else wiener_guide)(low,R,L)
    else:
        clean_R,clean_L,hf=R,L,torch.zeros_like(D)
    if not selected['wiener_high_frequency']:hf=torch.zeros_like(hf)
    if selected['rgb_attention']:
        T=model.tapetum_net(low,L,R,D,frequency_high=hf)
    else:
        T=torch.ones_like(L)
    if selected['spatial_amplification']:
        lam,H,_=model.lambda_map_net(L,D,low,return_maps=True)
    else:
        # RGB-only branch has a full positive headroom budget; both off means no increment.
        H=torch.ones_like(upper) if selected['rgb_attention'] else torch.zeros_like(upper)
        lam=H*upper
    G=torch.where(H<0,lower,upper)
    inc=lam*T;Lt=L+inc;base=R*Lt
    if selected['refinement']:
        from shared_refinement import features
        residual=model.refine_net(features(low,base,R,L,hf) if getattr(model.refine_net,'shared_contract',None) else torch.cat([low,base,T,lam.expand_as(T),hf],1))
    else:
        residual=torch.zeros_like(base)
    return dict(enhanced=(base+residual).clamp(0,1),raw_enhanced=base+residual,
                clean_reflectance=clean_R,clean_illumination=clean_L,base_enhanced=base,residual=residual,
                reflectance_low=R,illumination_low=L,tapetum_attention=T,frequency_high=hf,
                dark_prior=D,illumination_t=Lt,lambda_map=lam,spatial_strength=H,headroom=upper,
                selected_gate=G,tapetum_increment=inc,**{'lambda':lam.mean()})

def bypass_notes(selected,attention_high_frequency=True):
    notes={}
    if not selected['rgb_attention']:notes['RGBAttentionMap']='OFF: T = 1 (neutral)'
    if not selected['spatial_amplification']:
        notes['SpatialStrength']='OFF: H = 1 (RGB-only)' if selected['rgb_attention'] else 'OFF: H = 0 (no increment)'
        notes['DarknessGatedSpatialAmplificationMap']='Bypass: Lambda = headroom' if selected['rgb_attention'] else 'Bypass: Lambda = 0'
    if not selected['refinement']:notes['Residual']='OFF: residual = 0'
    if not selected['wiener_high_frequency']:notes['WienerHighFrequency']='OFF: zero HF input to T and Ref' if attention_high_frequency else 'OFF: zero Ref input (legacy T)'
    elif not selected['refinement'] and not (selected['rgb_attention'] and attention_high_frequency):notes['WienerHighFrequency']='ON: exported; no active consumer'
    elif not selected['refinement']:notes['WienerHighFrequency']='ON: RGB Attention only'
    if not selected['refinement'] and not selected['wiener_high_frequency']:
        notes.update(CleanReflectance='OFF: R pass-through',CleanIllumination='OFF: L pass-through')
    return notes

# Explicit intermediate map selection; Input, Normal and Enhanced are always saved.
MAP_NAMES=('Reflectance','Illumination','RelitIllumination','Base','RGBAttentionMap',
    'DarknessGatedSpatialAmplificationMap','DarknessPrior','SpatialStrength','IlluminationHeadroom',
    'SelectedGate','TapetumIncrement','CleanReflectance','CleanIllumination','WienerHighFrequency','Residual')

def archived_checkpoint_names(canonical):
    """List only completed sibling archives; never alter any checkpoint."""
    canonical=Path(canonical)
    return tuple(p.name for p in sorted(canonical.parent.glob(canonical.name+'-backup-*'),reverse=True)
                 if p.is_dir() and not p.is_symlink() and (p/'complete.json').is_file() and (p/'best.pt').is_file())

def archived_checkpoint(canonical,name):
    if name not in archived_checkpoint_names(canonical):raise ValueError('Selected completed backup checkpoint not found')
    return Path(canonical).with_name(name)

def archive_result_path(out,name):
    out=Path(out)
    if not name:return out
    if Path(name).name!=name or not name.startswith('checkpoints-backup-'):raise ValueError('Invalid checkpoint archive')
    return out.with_name(out.name+'-Checkpoint-'+name.removeprefix('checkpoints-backup-'))
