"""Explicit provisional training defaults copied from the original paired profiles.

No environment lookups, directories, downloads, or training at import time.
The six old paired profiles were identical; these are reference values, not
new optimized hyperparameters. Review before running research experiments.
"""
from dataclasses import dataclass, asdict

# Original objective constants.
W_CHAR, W_SSIM, W_COLOR, W_CHROMA = 1.0, 0.35, 0.06, 0.12
W_ATTN, W_EDGE, W_DARK_NOISE, W_LPIPS = 0.012, 0.04, 0.01, 0.08
LPIPS_LOSS_RESIZE = 256
W_RECON_LOW, W_RECON_HIGH, W_REFLECT = 1.0, 0.85, 0.06
W_SMOOTH_LOW, W_SMOOTH_HIGH, W_SMOOTH_ENH = 0.08, 0.08, 0.06

VARIANTS = ("baseline", "full", "no-rgb", "no-dark", "neither", "refine-hf", "refine-sis", "refine-hf-lite", "refine-sis-lite")
TRAINED_ABLATION = ("full", "no-rgb", "no-dark", "neither")

@dataclass(frozen=True)
class TrainConfig:
    dataset_root: str
    run_dir: str
    variant: str = "full"
    epochs: int = 120
    batch_size: int = 2
    crop_size: int = 256
    base: int = 64
    learning_rate: float = 0.00046948014087030786
    min_lr: float = 2.12826357198832e-05
    grad_clip: float = 3.0
    val_ratio: float = 0.10
    seed: int = 42
    split_seed: int = 42
    lpips_weight: float = W_LPIPS
    patience: int = 45
    objective: str = "full"
    device: str = "auto"
    allow_lpips_download: bool = False

    def validate(self):
        if self.objective not in ("full","simple") or (self.objective=="simple" and self.lpips_weight!=0):
            raise ValueError("Simple objective requires zero LPIPS training weight.")
        if self.variant not in VARIANTS:
            raise ValueError("Unknown model variant.")
        if min(self.epochs,self.batch_size,self.crop_size,self.base,self.patience) < 1 or self.crop_size < 2:
            raise ValueError("Invalid training dimensions.")
        if not 0 < self.val_ratio < 1 or not 0 < self.min_lr <= self.learning_rate or self.lpips_weight < 0:
            raise ValueError("Invalid optimization settings.")
        return self

    def experiment_settings(self):
        """All scientific and schedule settings used to reject incompatible resume."""
        settings = asdict(self)
        for key in ("dataset_root", "run_dir", "device", "allow_lpips_download"):
            settings.pop(key)
        return settings


# Current T25 V7 / staged RetinexTapetum: actual defaults (legacy values above
# are kept solely for compatibility with historical scripts).
JOINT_DEFAULTS=dict(epochs=100,refinement_epochs=100,batch_size=16,crop=96,
                    seed=42,base=64,lr=.0001,grad_clip=1.,refinement_alpha=1.,refinement_lr=.0001,refinement_grad_clip=1.)
JOINT_WEIGHTS={
 'Decomposition':{'recon_low':1.,'recon_high':1.,'cross_low':.001,'cross_high':.001,'smooth_low':.1,'smooth_high':.1,'reflectance':.01},
 'RGB':{'charbonnier':1.,'ssim':.35,'chroma':1.},
 'RGBTapetum':{'ssim':.65,'attention_target':1.,'lab_chroma':1.,'color_residual':.1,'multiscale_gradient':.2},
 'Spatial':{'luminance_charbonnier':1.,'luminance_ssim':.35,'illumination_smoothness':.06,'spatial_target':.5},
 'Tapetum':{'edge_aware_noise':.05},
 'Refinement':{'charbonnier':1.,'ssim':1.,'edge_aware_noise':1.}
}
# Search domains: (low, high, log_scale). All ranges include the baseline.
# Structure -> perceptual -> PSNR; fixed prior metrics become guard rails.
HPO_SPACES={
 'base':{
  'structure':{
   'RGB.ssim':(.2,.8,False),'RGBTapetum.ssim':(.3,1.2,False),
   'Spatial.luminance_ssim':(.2,.8,False),'RGBTapetum.multiscale_gradient':(.1,.6,False),
   'Tapetum.edge_aware_noise':(.01,.2,True),'Spatial.illumination_smoothness':(.02,.15,True),
   'Decomposition.smooth_low':(.03,.25,True),'Decomposition.smooth_high':(.03,.25,True)},
  'perceptual':{
   'RGB.chroma':(.5,2.,True),'RGBTapetum.lab_chroma':(.5,2.,True),
   'RGBTapetum.color_residual':(.05,.3,True),'RGBTapetum.attention_target':(.5,2.,True),
   'Spatial.spatial_target':(.2,1.,True),'Decomposition.reflectance':(.003,.05,True)},
  'psnr':{
   'lr':(.00003,.0005,True),'grad_clip':(.5,3.,True),'RGB.charbonnier':(.5,2.,True),
   'Spatial.luminance_charbonnier':(.5,2.,True),'Decomposition.recon_low':(.5,2.,True),
   'Decomposition.recon_high':(.5,2.,True),'Decomposition.cross_low':(.0003,.003,True),
   'Decomposition.cross_high':(.0003,.003,True)}},
 'refinement':{
  'structure':{'Refinement.ssim':(.2,2.,True)},
  'perceptual':{'Refinement.edge_aware_noise':(.1,2.,True)},
  'psnr':{'Refinement.charbonnier':(.5,2.,True),'refinement_lr':(.00003,.001,True),'refinement_grad_clip':(.5,3.,True)}}}
HPO_DEFAULTS=dict(trials=12,epochs=100,eval_every=5,ssim_tolerance=.005,lpips_tolerance=.005)

# Dataset profiles are data-only files; no arbitrary Python is executed.
from pathlib import Path
from copy import deepcopy
import ast,hashlib,math,re,os
CONFIG_DIR=Path(__file__).resolve().parent
DRIVE_CONFIG_DIR=Path(os.environ.get('RETINEX_DRIVE_BASE','/content/drive/MyDrive/Retinex-Tapetum-2026'))/'config'/CONFIG_DIR.parent.name
LOCAL_CONFIG_DIR=Path('/content/Retinex-Tapetum-2026/config')/CONFIG_DIR.parent.name
CODE_CONFIG_DIR=Path('/content/Retinex-Tapetum-2026/code')/CONFIG_DIR.parent.name/'config'
DRIVE_CODE_CONFIG_DIR=Path(os.environ.get('RETINEX_DRIVE_BASE','/content/drive/MyDrive/Retinex-Tapetum-2026'))/'code'/CONFIG_DIR.parent.name/'config'
def dataset_label(path):
    path=Path(path)
    return path.parent.name+' / '+path.name if path.parent.name in ('LOL-v2','LSRW') else path.name
def dataset_key(name):
    return '-'.join(re.sub(r'[^a-z0-9]','',part.casefold()) for part in re.split(r'\s*/\s*',name))
def profile_files(extra=None):
    roots=[CONFIG_DIR]
    if LOCAL_CONFIG_DIR.is_dir():roots.append(LOCAL_CONFIG_DIR)
    if DRIVE_CONFIG_DIR.is_dir():roots.append(DRIVE_CONFIG_DIR)
    if CODE_CONFIG_DIR.is_dir():roots.append(CODE_CONFIG_DIR)
    if DRIVE_CODE_CONFIG_DIR.is_dir():roots.append(DRIVE_CODE_CONFIG_DIR)
    if extra is not None:roots.append(Path(extra))
    files={}
    for root in roots:
        for f in sorted(root.glob('config-*.py')):
            if not f.is_symlink() and re.fullmatch(r'config-[a-z0-9-]+\.py',f.name):files[f.stem]=f
    return files

def load_profile(name='auto',dataset=None,extra=None):
    files=profile_files(extra)
    if name=='auto':name='config-'+dataset_key(dataset or '')
    if name not in files:
        if name not in ('default','config-'+dataset_key(dataset or '')):raise ValueError('Unknown config profile: '+name)
        name='default'
    defaults=deepcopy(JOINT_DEFAULTS);weights=deepcopy(JOINT_WEIGHTS)
    domains=deepcopy(HPO_SPACES);status='default'
    path=CONFIG_DIR/'config.py'
    if name!='default':
        path=files[name]
        tree=ast.parse(path.read_text())
        if len(tree.body)!=1 or not isinstance(tree.body[0],ast.Assign) or len(tree.body[0].targets)!=1 or not isinstance(tree.body[0].targets[0],ast.Name) or tree.body[0].targets[0].id!='PROFILE':
            raise ValueError('Profile must contain a single literal PROFILE assignment')
        data=ast.literal_eval(tree.body[0].value)
        if not isinstance(data,dict) or set(data)-{'defaults','weights','status','search'}:raise ValueError('Invalid profile')
        for k,v in data.get('defaults',{}).items():
            if k not in defaults or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0:raise ValueError('Invalid default: '+k)
            if type(defaults[k]) is int and type(v) is not int:raise ValueError('Integer needed: '+k)
            defaults[k]=v
        for group,items in data.get('weights',{}).items():
            if group not in weights:raise ValueError('Unknown loss group')
            for k,v in items.items():
                if k not in weights[group] or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0:raise ValueError('Invalid loss weight')
                weights[group][k]=v
        for phase,stages in data.get('search',{}).items():
            for stage,params in stages.items():
                for k,v in params.items():
                    if k not in domains[phase][stage] or len(v)!=3 or not 0<=v[0]<v[1] or (v[2] and v[0]<=0):raise ValueError('Invalid search domain')
                    domains[phase][stage][k]=tuple(v)
        status=data.get('status','dataset-config')
    return dict(name=name,status=status,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),defaults=defaults,weights=weights,domains=domains)
