"""Only active loss groups are included; all active networks are optimized together."""
import torch
from joint_losses import WEIGHTS, retinex_smooth, joint_objective
from model import SWITCHES
from losses import charbonnier_loss,ssim_loss,chroma_consistency_loss,illumination_smoothness_loss,rgb_to_luminance

def variant_weights(variant):
    rgb,spatial,refinement,relight=SWITCHES[variant]
    groups=['Decomposition']
    for active,name in ((rgb,'RGB'),(spatial,'Spatial'),(relight,'Relight'),(refinement,'Refinement')):
        if active:groups.append(name)
    all_weights={**WEIGHTS,'Relight':{'l1':1.,'smooth':3.}}
    return {k:all_weights[k] for k in groups}

def objective(out,low,normal,variant):
    if variant=='rgb-spatial-refinement':return joint_objective(out,low,normal)
    r,l,rh,lh=(out[k] for k in ('reflectance_low','illumination_low','reflectance_high','illumination_high'))
    base,final,lt=out['base_enhanced'],out['raw_enhanced'],out['illumination_t']
    terms={'Decomposition':{'recon_low':(r*l-low).abs().mean(),'recon_high':(rh*lh-normal).abs().mean(),
             'cross_low':(rh*l-low).abs().mean(),'cross_high':(r*lh-normal).abs().mean(),
             'smooth_low':retinex_smooth(l,r),'smooth_high':retinex_smooth(lh,rh),'reflectance':(r-rh).abs().mean()}}
    weights=variant_weights(variant)
    if 'RGB' in weights:
        terms['RGB']={'charbonnier':charbonnier_loss(base,normal),'ssim':ssim_loss(base,normal),'chroma':chroma_consistency_loss(base,normal)}
    if 'Spatial' in weights:
        y,yn=rgb_to_luminance(base),rgb_to_luminance(normal)
        terms['Spatial']={'luminance_charbonnier':charbonnier_loss(y,yn),'luminance_ssim':ssim_loss(y,yn),'illumination_smoothness':illumination_smoothness_loss(lt,low)}
    if 'Relight' in weights:
        terms['Relight']={'l1':(base-normal).abs().mean(),'smooth':retinex_smooth(lt,r)}
    if 'Refinement' in weights:
        terms['Refinement']={'charbonnier':charbonnier_loss(final,normal),'ssim':ssim_loss(final,normal)}
    losses={name:sum(weights[name][k]*v for k,v in group.items()) for name,group in terms.items()}
    total=sum(losses.values())
    if not torch.isfinite(total):raise ValueError('Nonfinite joint loss')
    return total,{name:float(v.detach()) for name,v in losses.items()}
