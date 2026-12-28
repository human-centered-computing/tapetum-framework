"""Single joint objective. The component labels identify purposes, not isolated optimizers."""
# START — Changed by Murat Delen
import torch
import torch.nn.functional as F
from losses import charbonnier_loss,ssim_loss,chroma_consistency_loss,illumination_smoothness_loss,rgb_to_luminance

WEIGHTS={
 'Decomposition':{'recon_low':1.,'recon_high':1.,'cross_low':.001,'cross_high':.001,'smooth_low':.1,'smooth_high':.1,'reflectance':.01},
 'RGB':{'charbonnier':1.,'ssim':.35,'chroma':.12,'attention_target':.10},
 'Spatial':{'luminance_charbonnier':1.,'luminance_ssim':.35,'illumination_smoothness':.06,'spatial_target':.5},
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

def attention_target_loss(out, normal):
    # Fixed physical target for T only: no target gradient flows into R/L/H.
    with torch.no_grad():
        r, l = (out[k] for k in ('reflectance_low','illumination_low'))
        slope = r * (1-l)
        valid = slope.abs() > 1e-6
        target = torch.where(valid, ((normal-r*l)/torch.where(valid,slope,torch.ones_like(slope))).clamp(0,1),
                             torch.ones_like(slope))
    return (out['tapetum_attention']-target).square().mean()

def spatial_target_loss(out, normal):
    """Detached optimal shared signed H for fixed R and RGB-stage illumination L_rgb.
    Compare the physically feasible positive and negative least-squares branches.
    Only the H prediction receives gradients from this direct target.
    """
    with torch.no_grad():
        r,l=(out[k] for k in ('reflectance_low','rgb_illumination'))
        diff=normal-r*l
        lower=l.amin(dim=1,keepdim=True)
        upper=1-l.amax(dim=1,keepdim=True)
        a,b=r*upper,r*lower
        ap,bp=a.square().sum(1,keepdim=True),b.square().sum(1,keepdim=True)
        hp=((a*diff).sum(1,keepdim=True)/(ap+1e-8)).clamp(0,1)
        hn=((b*diff).sum(1,keepdim=True)/(bp+1e-8)).clamp(-1,0)
        pos=(a*hp-diff).square().sum(1,keepdim=True)<=(b*hn-diff).square().sum(1,keepdim=True)
        target=torch.where(pos,hp,hn)
        energy=torch.where(pos,ap,bp)
        confidence=energy/(energy+.001)
    return ((out['spatial_strength']-target).square()*confidence).mean()


def joint_objective(out,low,normal):
    r,l,rh,lh=(out[k] for k in ('reflectance_low','illumination_low','reflectance_high','illumination_high'))
    base=out['base_enhanced'];rgb_base=out['rgb_base'];final=out['raw_enhanced']
    y,yn=rgb_to_luminance(base),rgb_to_luminance(normal)
    terms={
       'Decomposition':{'recon_low':(r*l-low).abs().mean(),'recon_high':(rh*lh-normal).abs().mean(),
          'cross_low':(rh*l-low).abs().mean(),'cross_high':(r*lh-normal).abs().mean(),
          'smooth_low':retinex_smooth(l,r),'smooth_high':retinex_smooth(lh,rh),'reflectance':(r-rh).abs().mean()},
       'RGB':{'charbonnier':charbonnier_loss(rgb_base,normal),'ssim':ssim_loss(rgb_base,normal),'chroma':chroma_consistency_loss(rgb_base,normal),'attention_target':attention_target_loss(out,normal)},
       'Spatial':{'luminance_charbonnier':charbonnier_loss(y,yn),'luminance_ssim':ssim_loss(y,yn),'illumination_smoothness':illumination_smoothness_loss(out['illumination_t'],low),'spatial_target':spatial_target_loss(out,normal)},
       'Refinement':{'charbonnier':charbonnier_loss(final,normal),'ssim':ssim_loss(final,normal)}
    }
    enabled=out.get('modules_enabled',{'rgb_attention':True,'spatial':True,'refinement':True})
    active={'Decomposition':True,'RGB':enabled['rgb_attention'],'Spatial':enabled['spatial'],'Refinement':enabled['refinement']}
    losses={name:sum(WEIGHTS[name][k]*v for k,v in group.items()) if active[name] else low.new_zeros(()) for name,group in terms.items()}
    total=sum(losses.values())
    if not torch.isfinite(total):raise ValueError("Nonfinite joint loss")
    return total,{name:float(v.detach()) for name,v in losses.items()}
# END — Changed by Murat Delen
