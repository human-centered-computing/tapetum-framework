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
    expected=switches(True,False,False,False)
    if selected!=expected:raise ValueError("Independent model has exactly one enhancement network")
    return model(low)

def bypass_notes(selected,attention_high_frequency=False):
    return {}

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
