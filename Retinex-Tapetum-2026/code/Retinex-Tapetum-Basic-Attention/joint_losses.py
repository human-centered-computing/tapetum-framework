"""Independent Base loss: common objectives; only active branch receives direct target."""
import torch
import torch.nn.functional as F
from losses import charbonnier_loss,ssim_loss,chroma_consistency_loss,illumination_smoothness_loss,rgb_to_luminance
from copy import deepcopy
from config import JOINT_WEIGHTS
WEIGHTS=deepcopy(JOINT_WEIGHTS)
LOSS_PROTOCOL="independent-decom-attention-loss-v2"
def gradient(x,direction):
    k=x.new_tensor([[0.,0.],[-1.,1.]])
    if direction=='y':k=k.T
    k=k.reshape(1,1,2,2).repeat(x.shape[1],1,1,1)
    return F.conv2d(F.pad(x,(0,1,0,1)),k,groups=x.shape[1]).abs()

def retinex_smooth(i,r):
    gray=rgb_to_luminance(r)
    return sum((gradient(i,d)*torch.exp(-10*F.avg_pool2d(gradient(gray,d),3,stride=1,padding=1,count_include_pad=False))).mean()
               for d in ('x','y'))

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

def decomposition_terms(r,l,rh,lh,low,normal):
    return {'recon_low':(r*l-low).abs().mean(),'recon_high':(rh*lh-normal).abs().mean(),
            'cross_low':(rh*l-low).abs().mean(),'cross_high':(r*lh-normal).abs().mean(),
            'smooth_low':retinex_smooth(l,r),'smooth_high':retinex_smooth(lh,rh),'reflectance':(r-rh).abs().mean()}

def decomposition_objective(model,low,normal):
    r,l=model.decom_net(low);rh,lh=model.decom_net(normal)
    terms=decomposition_terms(r,l,rh,lh,low,normal)
    loss=sum(WEIGHTS['Decomposition'][k]*v for k,v in terms.items())
    return loss,{'Decomposition':float(loss.detach())}

def srgb_to_lab(x):
    """Differentiable D65 CIE L*a*b*, scaled by 100 as in the structure pilot."""
    lin = torch.where(x>.04045, ((x+.055)/1.055).clamp_min(1e-8).pow(2.4), x/12.92)
    matrix=x.new_tensor([[.4124564,.3575761,.1804375],
                         [.2126729,.7151522,.0721750],
                         [.0193339,.1191920,.9503041]])
    xyz=torch.einsum('ij,bjhw->bihw',matrix,lin)/x.new_tensor([.95047,1.,1.08883]).view(1,3,1,1)
    t=xyz.clamp_min(1e-9)
    f=torch.where(t>(6/29)**3,t.pow(1/3),t/(3*(6/29)**2)+4/29)
    return torch.cat([(116*f[:,1:2]-16)/100,
                      5*(f[:,0:1]-f[:,1:2]),
                      2*(f[:,1:2]-f[:,2:3])],1)

def lab_chroma_loss(pred,normal):
    return (srgb_to_lab(pred)[:,1:]-srgb_to_lab(normal)[:,1:]).abs().mean()

def color_residual_loss(pred,normal):
    """Match reference chromatic differences and global RGB means."""
    chroma=lambda x:x-rgb_to_luminance(x)
    return (chroma(pred)-chroma(normal)).abs().mean()+.5*(pred.mean((-2,-1))-normal.mean((-2,-1))).abs().mean()

def signed_gradient_loss(pred,normal):
    return .5*sum((torch.diff(pred,dim=d)-torch.diff(normal,dim=d)).abs().mean() for d in (-2,-1))

def multiscale_signed_gradient_loss(pred,normal):
    """Reference-aligned signed RGB differences at 1, 2, and 4 pixel scales."""
    return sum(signed_gradient_loss(F.avg_pool2d(pred,k),F.avg_pool2d(normal,k))/3 for k in (1,2,4)
               if min(pred.shape[-2:])>=2*k)


def active_auxiliary(out,low,normal,net,context):
    r,l,d=(out[k].detach() for k in ('reflectance_low','illumination_low','dark_prior'))
    x=low.detach();y=normal.detach()
    context=context.detach() if context is not None else None
    t=net(x,l,r,d,context)
    base=r*(l+t).clamp(0,1)
    with torch.no_grad():
        valid_slope=r.abs()>1e-6
        raw=(y-r*l)/torch.where(valid_slope,r,torch.ones_like(r))
        valid=valid_slope & (raw>=0) & (raw<=1-l)
        confidence=torch.where(valid,r.square()/(r.square()+.001),torch.zeros_like(r))
    target=((t-raw.clamp(0,1)).square()*confidence).sum()/confidence.sum().clamp_min(1e-8)
    terms=dict(ssim=ssim_loss(base,y),attention_target=target,lab_chroma=lab_chroma_loss(base,y),
               color_residual=color_residual_loss(base,y),multiscale_gradient=multiscale_signed_gradient_loss(base,y))
    return terms,edge_aware_noise_loss(base,x,y)

def joint_objective(out,low,normal,net,attention_context=None):
    r,l,rh,lh=(out[k] for k in ('reflectance_low','illumination_low','reflectance_high','illumination_high'))
    base=out['base_enhanced'];y,yn=rgb_to_luminance(base),rgb_to_luminance(normal)
    auxiliary,noise=active_auxiliary(out,low,normal,net,attention_context)
    terms={'Decomposition':decomposition_terms(r,l,rh,lh,low,normal),
           'RGB':{'charbonnier':charbonnier_loss(base,normal),'ssim':ssim_loss(base,normal),'chroma':chroma_consistency_loss(base,normal)},
           'Spatial':{'luminance_charbonnier':charbonnier_loss(y,yn),'luminance_ssim':ssim_loss(y,yn),'illumination_smoothness':illumination_smoothness_loss(out['illumination_t'],low)},
           'Tapetum':{'edge_aware_noise':noise}}
    terms['RGBTapetum']=auxiliary

    losses={name:sum(WEIGHTS[name][k]*v for k,v in group.items()) for name,group in terms.items()}
    total=sum(losses.values())
    if not torch.isfinite(total):raise ValueError("Nonfinite objective")
    return total,{name:float(v.detach()) for name,v in losses.items()}
