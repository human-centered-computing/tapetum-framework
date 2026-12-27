"""6.2: independently trained noise-aware single-channel information paths, frozen 3C, no Tapetum."""
import torch
from torch import nn
import torch.nn.functional as F

MODES=('input-only','illumination-only','input-and-illumination')

def luminance(x):
    if x.ndim!=4 or x.shape[1]!=3:raise ValueError('Expected RGB NCHW tensor.')
    return .299*x[:,0:1]+.587*x[:,1:2]+.114*x[:,2:3]

def high_frequency(x,pool=15):
    if x.ndim!=4 or x.shape[1]!=1:raise ValueError('Expected single-channel NCHW tensor.')
    if pool<3 or pool%2!=1:raise ValueError('Odd pool >=3 required.')
    # Replicate excludes artificial zero-padding borders on flat images.
    r=pool//2
    return x-F.avg_pool2d(F.pad(x,(r,r,r,r),mode='replicate'),pool,stride=1)

def input_detail(x,pool=15,shrink=1.0):
    """Signed HF, single-channel structural information candidate, suppressed residual (not measured true noise).

    Local high-frequency energy and a robust fine-scale MAD proxy determine a
    soft shrinkage threshold. A coherent edge may still be suppressed, which is
    why this is an experiment rather than a true noise decomposition.
    """
    if not 0<=shrink<=10:raise ValueError('Invalid shrink strength')
    y=luminance(x)
    h=high_frequency(y,pool)
    fine=high_frequency(y,3)
    mad=fine.abs().flatten(2).median(dim=2).values[:,:,None,None]/0.67448975
    # Local absolute fine residual, bounded by a robust image-wide MAD
    # to avoid treating strong coherent edges as arbitrarily high noise.
    local=F.avg_pool2d(F.pad(fine.abs(),(3,3,3,3),mode='replicate'),7,stride=1)/0.79788456
    noise_proxy=torch.minimum(local,3*mad)
    energy=F.avg_pool2d(F.pad(h.square(),(1,1,1,1),mode='replicate'),3,stride=1)
    gate=(1-(shrink*noise_proxy).square()/(energy+1e-12)).clamp(0,1)
    detail=h*gate
    return h,detail,h-detail,gate

class DetailRefinement(nn.Module):
    def __init__(self,mode='input-and-illumination',hidden=64,pool=15,shrink=1.0):
        super().__init__()
        if mode not in MODES or hidden<4 or pool<3 or pool%2!=1 or not 0<=shrink<=10:raise ValueError('Invalid detail configuration')
        self.mode,self.hidden,self.pool,self.shrink=mode,hidden,pool,shrink
        # Same channels and parameters in all modes. Disabled branches are zero.
        self.net=nn.Sequential(nn.Conv2d(5,hidden,3,padding=1),nn.ReLU(),
            nn.Conv2d(hidden,hidden,3,padding=1),nn.ReLU(),nn.Conv2d(hidden,3,3,padding=1))
    def forward(self,low,R,L):
        if low.shape!=R.shape or low.shape!=L.shape or low.ndim!=4 or low.shape[1]!=3:raise ValueError('Frozen 3C tensors must match NCHW RGB.')
        base=R*L
        raw,det,suppressed,gate=input_detail(low,self.pool,self.shrink)
        lh=high_frequency(luminance(L),self.pool)
        use_i=self.mode in ('input-only','input-and-illumination')
        use_l=self.mode in ('illumination-only','input-and-illumination')
        i=det if use_i else torch.zeros_like(det)
        light=lh if use_l else torch.zeros_like(lh)
        residual=.08*torch.tanh(self.net(torch.cat([base,i,light],1)))
        return {'base':base,'input_hf':raw,'structural_information':det,'input_suppressed':suppressed,
            'input_gate':gate,'illumination_hf':lh,'used_input':i,'used_illumination':light,
            'residual':residual,'refined':(base+residual).clamp(0,1)}
