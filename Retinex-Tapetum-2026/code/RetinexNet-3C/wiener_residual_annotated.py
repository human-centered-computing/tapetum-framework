# START — Changed by Murat Delen
# Title: Add Wiener-guided RGB residual refinement
# Description: The original RetinexNet ends at the reflectance–illumination product and has no residual branch. The added branch uses optional per-channel Wiener guides and a bounded residual to refine the fixed 3C enhancement. No replacement of the original DecomNet or RelightNet occurs.
"""6.2: fixed RetinexNet-3C, per-channel Wiener structural guide, residual only."""
import numpy as np
from scipy.ndimage import uniform_filter
import torch
from torch import nn

MODES=('no-hf','raw-hf','wiener-hf')
INPUT_OPTIONS=('low','reflectance','illumination','relit','clean-reflectance','clean-illumination','structure')
RGB_WEIGHTS=np.array([.299,.587,.114],dtype=np.float64)

def _rgb(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=3 or x.shape[-1]!=3 or min(x.shape[:2])<3 or not np.isfinite(x).all():
        raise ValueError('Expected finite HWC RGB with dimensions >= 3')
    return x

def flat_mask(low):
    y=_rgb(low)@RGB_WEIGHTS
    gy,gx=np.gradient(uniform_filter(y,3,mode='nearest'))
    edge=uniform_filter(np.hypot(gx,gy),7,mode='nearest')
    return edge<=np.quantile(edge,.2)

def wiener_rgb(x,mask,window=3,strength=1.):
    x=_rgb(x)
    if mask.shape!=x.shape[:2] or not mask.any() or window<3 or window%2!=1 or not np.isfinite(strength) or strength<0:
        raise ValueError('Invalid Wiener settings or flat mask')
    if strength==0:return x.copy()
    out=[]
    for c in range(3):
        u=x[...,c]
        m=uniform_filter(u,window,mode='nearest')
        v=np.maximum(uniform_filter(u*u,window,mode='nearest')-m*m,0)
        variance=v[mask].mean()
        gain=np.maximum(1-strength*variance/(v+1e-12),0)
        out.append(m+gain*(u-m))
    return np.stack(out,-1)

def hf(x,pool=15):
    if pool<3 or pool%2!=1:raise ValueError('Odd HF pool >=3 required')
    y=_rgb(x)@RGB_WEIGHTS
    return (y-uniform_filter(y,pool,mode='nearest'))[...,None]

def guide(low,r,l,mode='wiener-hf',pool=15,window=3,strength=1.):
    low,r,l=map(_rgb,(low,r,l))
    if not low.shape==r.shape==l.shape or mode not in MODES:raise ValueError('Shape or mode mismatch')
    mask=flat_mask(low)
    rc=wiener_rgb(r,mask,window,strength);lc=wiener_rgb(l,mask,window,strength)
    raw=hf(r*l,pool);filtered=hf(rc*lc,pool)
    selected={'no-hf':np.zeros_like(raw),'raw-hf':raw,'wiener-hf':filtered}[mode]
    return {k:v.astype(np.float32) for k,v in dict(clean_reflectance=rc,clean_illumination=lc,
        raw_hf=raw,wiener_hf=filtered,selected_hf=selected,clean_reconstruction=rc*lc).items()}

class ResidualRefiner(nn.Module):
    """Same seven-channel input & parameter budget for every ablation."""
    def __init__(self,width=32,aux_channels=3):
        super().__init__()
        self.aux_channels=aux_channels
        self.layers=nn.Sequential(nn.Conv2d(aux_channels+4,width,3,padding=1),nn.ReLU(),
            nn.Conv2d(width,width,3,padding=1),nn.ReLU(),nn.Conv2d(width,3,3,padding=1))
        nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)
    def forward(self,low,base,signal):
        if base.ndim!=4 or base.shape[1]!=3 or low.shape!=(base.shape[0],self.aux_channels,*base.shape[-2:]) or signal.shape!=(base.shape[0],1,*base.shape[-2:]):
            raise ValueError('Expected RGB base and one-channel HF')
        residual=.08*torch.tanh(self.layers(torch.cat((low,base,signal),dim=1)))
        return (base+residual).clamp(0,1),residual
# END — Changed by Murat Delen
