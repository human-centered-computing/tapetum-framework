"""Controlled 2026 reconstruction experiments; original Retinex pipeline unchanged."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import (RetinexTapetum, ColorRefinement, DepthwiseSeparableConv,
                   high_frequency_luminance, rgb_to_luminance)

REFINE_VARIANTS = ("refine-hf", "refine-sis", "refine-hf-lite", "refine-sis-lite")

def _blur(x,k):
    p=k//2
    return F.avg_pool2d(F.pad(x,(p,p,p,p), mode="replicate"),k,stride=1)

def _gradient(x):
    xp=F.pad(x,(1,1,1,1),mode="replicate")
    return (xp[:,:,1:-1,2:]-xp[:,:,1:-1,:-2])/2, (xp[:,:,2:,1:-1]-xp[:,:,:-2,1:-1])/2

def structural_information_signal(low, hf=None, *, eps=1e-6):
    """Candidate single-channel signed HF gated by multi-scale gradient agreement.

    This is a provisional deterministic structural prior, not a validated
    noise estimator, segmentation or guarantee of texture preservation.
    No target/normal image or trainable parameters.
    """
    y=rgb_to_luminance(low)
    hf=high_frequency_luminance(low) if hf is None else hf
    # Correct the raw reference's zero-padding boundary response for SIS.
    # Same interior high-pass, replicate padding at image boundary.
    hf=hf + F.avg_pool2d(y,15,stride=1,padding=7) - _blur(y,15)
    fine=_blur(y,3); coarse=_blur(y,7)
    gx,gy=_gradient(fine); hx,hy=_gradient(coarse)
    a,b,c=_blur(gx*gx,5),_blur(gy*gy,5),_blur(gx*gy,5)
    coherence=(torch.sqrt((a-b)**2+4*c*c+eps*eps)-eps)/(a+b+eps)
    fine_mag=torch.sqrt(gx*gx+gy*gy+eps*eps)
    coarse_mag=torch.sqrt(hx*hx+hy*hy+eps*eps)
    agreement=((gx*hx+gy*hy)/(fine_mag*coarse_mag+eps)).clamp(0,1)
    noise=_blur((y-fine).abs(),5)
    strength=coarse_mag/(coarse_mag+noise+eps)
    confidence=(coherence*agreement*strength).clamp(0,1)
    return hf*confidence,confidence

class LiteColorRefinement(nn.Module):
    """Two efficient spatial blocks + RGB projection. Same residual bound."""
    def __init__(self,base):
        super().__init__()
        self.net=nn.Sequential(DepthwiseSeparableConv(7,base),
                               DepthwiseSeparableConv(base,base),
                               nn.Conv2d(base,3,3,1,1))
    def forward(self,x):
        return .08*torch.tanh(self.net(x))

class RefinementRetinexTapetum(RetinexTapetum):
    def __init__(self, variant, base=32, lambda_max=1.35):
        if variant not in REFINE_VARIANTS:raise ValueError("Unknown refinement variant")
        super().__init__(base=base,lambda_max=lambda_max)
        self.variant=variant
        self.use_sis=variant.startswith("refine-sis")
        self.refine_net=LiteColorRefinement(max(base//2,16)) if variant.endswith("-lite") else ColorRefinement(7,max(base//2,16))

    def forward(self,low,high=None):
        R,L=self.decom_net(low)
        hf=high_frequency_luminance(low)
        D=(1-rgb_to_luminance(L)).clamp(0,1)
        T=self.tapetum_net(torch.cat([low,L,D],1))
        gain=self.lambda_map_net(L,D)
        Lt=L*(1+gain*T)
        base=R*Lt
        if self.use_sis:
            detail,confidence=structural_information_signal(low,hf)
        else:
            detail,confidence=hf,torch.ones_like(hf)
        residual=self.refine_net(torch.cat([base,detail,T],1))
        out=dict(enhanced=(base+residual).clamp(0,1),base_enhanced=base,residual=residual,
                 reflectance_low=R,illumination_low=L,tapetum_attention=T,frequency_high=hf,
                 structural_information=detail,structure_confidence=confidence,dark_prior=D,
                 illumination_t=Lt,lambda_map=gain,decomp_include_enhanced=False)
        out["lambda"]=gain.mean()
        if high is not None:
            Rh,Lh=self.decom_net(high)
            out.update(reflectance_high=Rh,illumination_high=Lh,recon_low=(R*L).clamp(0,1),recon_high=(Rh*Lh).clamp(0,1))
        return out
