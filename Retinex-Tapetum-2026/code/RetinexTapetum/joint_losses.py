"""Joint objective with a detached RGB-Tapetum structure/texture auxiliary branch."""
import torch
import torch.nn.functional as F
from losses import charbonnier_loss,ssim_loss,chroma_consistency_loss,illumination_smoothness_loss,rgb_to_luminance

LOSS_PROTOCOL="joint-rgb-tapetum-structure-chroma1-edge-noise-v3"

WEIGHTS={
 'Decomposition':{'recon_low':1.,'recon_high':1.,'cross_low':.001,'cross_high':.001,'smooth_low':.1,'smooth_high':.1,'reflectance':.01},
 'RGB':{'charbonnier':1.,'ssim':.35,'chroma':1.},
 'RGBTapetum':{'ssim':.65,'attention_target':1.,'lab_chroma':1.,'color_residual':.1,'multiscale_gradient':.2},
 'Spatial':{'luminance_charbonnier':1.,'luminance_ssim':.35,'illumination_smoothness':.06,'spatial_target':.5},
 'Tapetum':{'edge_aware_noise':.05},
 'Refinement':{'charbonnier':1.,'ssim':.35}
}
def gradient(x,direction):
    k=x.new_tensor([[0.,0.],[-1.,1.]])
    if direction=='y':k=k.T
    k=k.reshape(1,1,2,2).repeat(x.shape[1],1,1,1)
    return F.conv2d(F.pad(x,(0,1,0,1)),k,groups=x.shape[1]).abs()

def retinex_smooth(i,r):
    gray=rgb_to_luminance(r)
    return sum((gradient(i,d)*torch.exp(-10*F.avg_pool2d(gradient(gray,d),3,stride=1,padding=1,count_include_pad=False))).mean()
               for d in ('x','y'))

def attention_target_loss(out, normal, eps=.001):
    """Confidence-weighted feasible oracle for T, with target and weights detached.

    A near-zero channel response slope or an unattainable reference (raw
    target outside [0,1]) contributes no oracle MSE; reconstruction losses
    still supervise such pixels.
    """
    with torch.no_grad():
        r, l, lam = (out[k] for k in ('reflectance_low','illumination_low','lambda_map'))
        slope = r * lam
        valid_slope = slope.abs() > 1e-6
        raw = (normal - r * l) / torch.where(valid_slope, slope, torch.ones_like(slope))
        valid = valid_slope & (raw >= 0) & (raw <= 1)
        target = raw.clamp(0,1)
        confidence = torch.where(valid, slope.square()/(slope.square()+eps), torch.zeros_like(slope))
    return ((out['tapetum_attention']-target).square()*confidence).sum()/confidence.sum().clamp_min(1e-8)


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


def rgb_tapetum_auxiliary(out,low,normal,tapetum_net,attention_context=None):
    """Isolate the new RGB supervision gradient to T's CNN.

    Recompute the same attention with detached R/L/D/input/context/Wiener detail; the
    auxiliary reconstruction also uses detached Lambda. No gradients reach
    DecomNet, LambdaMap or Refinement from these terms. Inference is unchanged.
    Original shared RGB reconstruction terms remain in joint_objective.
    """
    r,l,d,lam=(out[k].detach() for k in ('reflectance_low','illumination_low','dark_prior','lambda_map'))
    context=attention_context.detach() if attention_context is not None else None
    t=tapetum_net(low.detach(),l,r,d,context,frequency_high=out['frequency_high'].detach())
    base=r*(l+lam*t)
    y=normal.detach()
    oracle=dict(reflectance_low=r,illumination_low=l,lambda_map=lam,tapetum_attention=t)
    return dict(ssim=ssim_loss(base,y),attention_target=attention_target_loss(oracle,y),
                lab_chroma=lab_chroma_loss(base,y),color_residual=color_residual_loss(base,y),
                multiscale_gradient=multiscale_signed_gradient_loss(base,y))


def spatial_target_loss(out, normal):
    """Detached optimal shared signed H for fixed R, L and T (T=1 in H ablation).
    Compare the physically feasible positive and negative least-squares branches.
    Only the H prediction receives gradients from this direct target.
    """
    with torch.no_grad():
        r,l,t=(out[k] for k in ('reflectance_low','illumination_low','tapetum_attention'))
        diff=normal-r*l
        lower=l.amin(dim=1,keepdim=True)
        upper=1-l.amax(dim=1,keepdim=True)
        a,b=r*upper*t,r*lower*t
        ap,bp=a.square().sum(1,keepdim=True),b.square().sum(1,keepdim=True)
        hp=((a*diff).sum(1,keepdim=True)/(ap+1e-8)).clamp(0,1)
        hn=((b*diff).sum(1,keepdim=True)/(bp+1e-8)).clamp(-1,0)
        pos=(a*hp-diff).square().sum(1,keepdim=True)<=(b*hn-diff).square().sum(1,keepdim=True)
        target=torch.where(pos,hp,hn)
        energy=torch.where(pos,ap,bp)
        confidence=energy/(energy+.001)
    return ((out['spatial_strength']-target).square()*confidence).mean()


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

def tapetum_noise_auxiliary(out,low,normal,tapetum_net,lambda_net,attention_context=None):
    """Only T and H receive this new loss; decomposition and refiner are unchanged."""
    r,l,d=(out[key].detach() for key in ('reflectance_low','illumination_low','dark_prior'))
    x=low.detach()
    ctx=attention_context.detach() if attention_context is not None else None
    t=tapetum_net(x,l,r,d,ctx,frequency_high=out['frequency_high'].detach())
    lam=lambda_net(l,d,x)
    return edge_aware_noise_loss(r*(l+lam*t),x,normal.detach())

def joint_objective(out,low,normal,tapetum_net,lambda_net,attention_context=None,include_refinement=True):
    r,l,rh,lh=(out[k] for k in ('reflectance_low','illumination_low','reflectance_high','illumination_high'))
    base=out['base_enhanced'];final=out['raw_enhanced']
    y,yn=rgb_to_luminance(base),rgb_to_luminance(normal)
    terms={
       'Decomposition':{'recon_low':(r*l-low).abs().mean(),'recon_high':(rh*lh-normal).abs().mean(),
          'cross_low':(rh*l-low).abs().mean(),'cross_high':(r*lh-normal).abs().mean(),
          'smooth_low':retinex_smooth(l,r),'smooth_high':retinex_smooth(lh,rh),'reflectance':(r-rh).abs().mean()},
       'RGB':{'charbonnier':charbonnier_loss(base,normal),'ssim':ssim_loss(base,normal),'chroma':chroma_consistency_loss(base,normal)},
       'RGBTapetum':rgb_tapetum_auxiliary(out,low,normal,tapetum_net,attention_context),
       'Spatial':{'luminance_charbonnier':charbonnier_loss(y,yn),'luminance_ssim':ssim_loss(y,yn),'illumination_smoothness':illumination_smoothness_loss(out['illumination_t'],low),'spatial_target':spatial_target_loss(out,normal)},
       'Tapetum':{'edge_aware_noise':tapetum_noise_auxiliary(out,low,normal,tapetum_net,lambda_net,attention_context)},
       'Refinement':{'charbonnier':charbonnier_loss(final,normal),'ssim':ssim_loss(final,normal)}
    }
    if not include_refinement:terms.pop('Refinement')
    losses={name:sum(WEIGHTS[name][k]*v for k,v in group.items()) for name,group in terms.items()}
    total=sum(losses.values())
    if not torch.isfinite(total):raise ValueError("Nonfinite joint loss")
    return total,{name:float(v.detach()) for name,v in losses.items()}
