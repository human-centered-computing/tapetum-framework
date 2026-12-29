"""Independent Base loss: common objectives; only active branch receives direct target."""
import torch
import torch.nn.functional as F
from losses import charbonnier_loss,ssim_loss,chroma_consistency_loss,illumination_smoothness_loss,rgb_to_luminance
from copy import deepcopy
from config import JOINT_WEIGHTS
WEIGHTS=deepcopy(JOINT_WEIGHTS)
LOSS_PROTOCOL="independent-decom-amplification-loss-v2"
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


def active_auxiliary(out,low,normal,net,context):
    r,l,d=(out[k].detach() for k in ('reflectance_low','illumination_low','dark_prior'))
    x=low.detach();y=normal.detach()
    lam=net(l,d,x)
    base=r*(l+lam).clamp(0,1)
    with torch.no_grad():
        r0,l0=out['reflectance_low'],out['illumination_low']
        diff=normal-r0*l0
        lower=l0.amin(dim=1,keepdim=True);upper=1-l0.amax(dim=1,keepdim=True)
        a,b=r0*upper,r0*lower
        ap,bp=a.square().sum(1,keepdim=True),b.square().sum(1,keepdim=True)
        hp=((a*diff).sum(1,keepdim=True)/(ap+1e-8)).clamp(0,1)
        hn=((b*diff).sum(1,keepdim=True)/(bp+1e-8)).clamp(-1,0)
        pos=(a*hp-diff).square().sum(1,keepdim=True)<=(b*hn-diff).square().sum(1,keepdim=True)
        target=torch.where(pos,hp,hn);energy=torch.where(pos,ap,bp);confidence=energy/(energy+.001)
    spatial=((out['spatial_strength']-target).square()*confidence).mean()
    return spatial,edge_aware_noise_loss(base,x,y)

def joint_objective(out,low,normal,net,attention_context=None):
    r,l,rh,lh=(out[k] for k in ('reflectance_low','illumination_low','reflectance_high','illumination_high'))
    base=out['base_enhanced'];y,yn=rgb_to_luminance(base),rgb_to_luminance(normal)
    auxiliary,noise=active_auxiliary(out,low,normal,net,attention_context)
    terms={'Decomposition':decomposition_terms(r,l,rh,lh,low,normal),
           'RGB':{'charbonnier':charbonnier_loss(base,normal),'ssim':ssim_loss(base,normal),'chroma':chroma_consistency_loss(base,normal)},
           'Spatial':{'luminance_charbonnier':charbonnier_loss(y,yn),'luminance_ssim':ssim_loss(y,yn),'illumination_smoothness':illumination_smoothness_loss(out['illumination_t'],low)},
           'Tapetum':{'edge_aware_noise':noise}}
    terms['Spatial']['spatial_target']=auxiliary

    losses={name:sum(WEIGHTS[name][k]*v for k,v in group.items()) for name,group in terms.items()}
    total=sum(losses.values())
    if not torch.isfinite(total):raise ValueError("Nonfinite objective")
    return total,{name:float(v.detach()) for name,v in losses.items()}
