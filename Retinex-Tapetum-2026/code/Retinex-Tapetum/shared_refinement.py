"""Identical trainable Refinement for every comparative refined model.
13 channels: low RGB, reconstructed Base RGB, reflectance RGB, illumination RGB
(single-channel illumination repeated only for this input), signed Wiener HF.
Independent weights per run, not shared learned weights. Train-only target.
"""
import torch
from torch import nn
import torch.nn.functional as F
CONTRACT="shared-refinement-64-v1"
INPUT_ORDER=("low_rgb","base_rgb","reflectance_rgb","illumination_rgb","wiener_hf")
PARAMETERS=44675
WIDTH=64
LR=0.001
def lr_at(epoch):return LR if epoch<20 else LR*.1
GRAD_CLIP=1.0
LOSS_WEIGHTS={"charbonnier":1.0,"ssim":1.0,"edge_aware_noise":1.0}


def charbonnier_loss(pred, target, eps=1e-3):
    """Robust L1-like loss that is smoother around zero than standard L1."""
    return torch.mean(torch.sqrt((pred - target) ** 2 + eps ** 2))

def create_gaussian_window(window_size, channel, device):
    """Create a Gaussian kernel used for SSIM computation."""
    sigma = 1.5
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_1d = g.unsqueeze(1)
    window_2d = window_1d @ window_1d.t()
    window_2d = window_2d.unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channel, 1, window_size, window_size).contiguous()

def ssim_loss(pred, target, window_size=11):
    """Differentiable SSIM loss = 1 - SSIM."""
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    channel = pred.size(1)
    window = create_gaussian_window(window_size, channel, pred.device)

    mu1 = F.conv2d(pred, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(target, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=window_size // 2, groups=channel) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + 1e-8
    )
    return 1 - ssim_map.mean()

def rgb_to_luminance(x):
    if x.size(1) == 1:
        return x
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

def local_mean(x,window):
    pad=window//2
    return F.avg_pool2d(F.pad(x,(pad,pad,pad,pad),mode='replicate'),window,stride=1)

def wiener_guide(low,r,l,pool=15,window=3,strength=1.0):
    y=rgb_to_luminance(low)
    gy,gx=torch.gradient(local_mean(y,3),dim=(-2,-1))
    edge=local_mean(torch.sqrt(gy.square()+gx.square()),7)
    mask=edge<=torch.quantile(edge.flatten(1),.2,dim=1).view(-1,1,1,1)
    mask=mask.to(r.dtype)
    def clean(x):
        m=local_mean(x,window)
        variance=(local_mean(x.square(),window)-m.square()).clamp_min(0)
        noise=(variance*mask).sum((-2,-1),keepdim=True)/mask.sum((-2,-1),keepdim=True).clamp_min(1)
        gain=(1-strength*noise/(variance+1e-12)).clamp_min(0)
        return m+gain*(x-m)
    rc,lc=clean(r),clean(l)
    y=rgb_to_luminance(rc*lc)
    return rc,lc,y-local_mean(y,pool)

def edge_aware_noise_loss(base,low,normal):
    """Train-only paired target: match luminance high-pass in flat regions,
    and signed luminance gradients around real scene edges. No test reference
    is needed at inference. Detached masks use both low and normal images so
    details invisible in dark input are not mislabeled as noise."""
    def blur(t,k=5):
        return F.avg_pool2d(F.pad(t,(k//2,)*4,mode='replicate'),k,stride=1)
    def strength(t):
        t=blur(t,3)
        dx=F.pad(torch.diff(t,dim=-1).abs(),(0,1,0,0),mode='replicate')
        dy=F.pad(torch.diff(t,dim=-2).abs(),(0,0,0,1),mode='replicate')
        return blur(dx+dy,3)
    def weighted(a,w):
        return (a*w).sum()/w.sum().clamp_min(1e-8)
    y=rgb_to_luminance(base)
    with torch.no_grad():
        ref=rgb_to_luminance(normal.detach())
        inp=rgb_to_luminance(low.detach())
        edge=torch.maximum(strength(ref),strength(inp))
        flat=torch.exp(-(edge/.03).square())
        detail=1-flat
    hp=weighted(((y-blur(y))-(ref-blur(ref))).abs(),flat)
    structure=.5*sum(weighted((torch.diff(y,dim=k)-torch.diff(ref,dim=k)).abs(),
                       detail[...,1:] if k==-1 else detail[...,1:,:]) for k in (-1,-2))
    return hp+structure
def features(low,base,r,l,hf):
    if l.shape[1]==1:l=l.expand_as(r)
    if any(v.shape!=low.shape for v in (base,r,l)) or low.shape[1]!=3 or hf.shape!=(low.shape[0],1,*low.shape[-2:]):
        raise ValueError("Shared refinement input contract differs")
    return torch.cat((low,base,r,l,hf),dim=1)

class SharedRefinement(nn.Module):
    shared_contract=CONTRACT
    def __init__(self):
        super().__init__()
        self.alpha=1.
        self.residual_mode="linear"
        self.net=nn.Sequential(nn.Conv2d(13,64,3,padding=1),nn.LeakyReLU(.1),
                               nn.Conv2d(64,64,3,padding=1),nn.LeakyReLU(.1),
                               nn.Conv2d(64,3,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        if x.ndim!=4 or x.shape[1]!=13:raise ValueError("Expected 13 shared inputs")
        return self.net(x)

def objective(raw,normal,low,charbonnier=1.,ssim=1.,edge_noise=1.):
    return charbonnier*charbonnier_loss(raw,normal)+ssim*ssim_loss(raw,normal)+edge_noise*edge_aware_noise_loss(raw,low,normal)

class LegacyAdapter(SharedRefinement):
    """Only adapter for frozen TensorFlow baseline. State keys identical."""
    def __init__(self,width=64,aux_channels=9):
        if width!=64 or aux_channels!=9:raise ValueError("Shared Refinement must be width64 / aux9")
        super().__init__()
    def forward(self,aux,base,hf):
        delta=super().forward(features(aux[:,:3],base,aux[:,3:6],aux[:,6:9],hf))
        return (base+delta).clamp(0,1),delta
