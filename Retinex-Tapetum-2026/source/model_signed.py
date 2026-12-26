"""Separate signed RGB attention experimental variant; model.py stays unchanged."""
import torch
import torch.nn.functional as F
from model import RetinexTapetum, TapetumAttention, rgb_to_luminance, high_frequency_luminance

class SignedAttention(TapetumAttention):
    """Same feature extractor, signed activation only."""
    def forward(self, x):
        e = self.enc(x)
        c = self.context(self.down(e))
        c = self.up(F.interpolate(c, size=e.shape[-2:], mode="bilinear", align_corners=False))
        return torch.tanh(self.fuse(torch.cat([e,c], dim=1)))

def signed_illumination(L, T, strength, darkness, use_darkness=True, lambda_max=1.35):
    """Positive gain is dark-gated; negative attenuation is independent.

    Zero attention is neutral; attenuation cannot exceed 100% and the
    illumination is bounded in [0, 1+lambda_max] (same physical scale as
    baseline amplification, not an additional image clipping operation).
    """
    positive = strength * T.clamp(min=0)
    if use_darkness:
        positive = positive * darkness
    negative = strength.clamp(max=1) * T.clamp(max=0)
    return (L * (1 + positive + negative)).clamp(0, 1 + lambda_max)

class SignedRetinexTapetum(RetinexTapetum):
    def __init__(self, base=32, lambda_max=1.35, rgb_attention=True, darkness_gate=True):
        super().__init__(base=base,lambda_max=lambda_max)
        self.rgb_attention = rgb_attention
        self.darkness_gate = darkness_gate
        self.lambda_max = lambda_max
        if rgb_attention:
            self.tapetum_net = SignedAttention(in_ch=7,base=base)
        else:
            # Constant positive attention replaces the learned RGB branch;
            # amplification remains possible, but no signed color selection.
            del self.tapetum_net

    def forward(self, low, high=None):
        R,L = self.decom_net(low)
        detail = high_frequency_luminance(low)
        darkness = (1-rgb_to_luminance(L)).clamp(0,1)
        T = self.tapetum_net(torch.cat([low,L,darkness],1)) if self.rgb_attention else torch.ones_like(L)
        # Reuse the original strength network without its final darkness product.
        strength = self.lambda_max * self.lambda_map_net.net(torch.cat([L,darkness],1))
        gated = strength * darkness if self.darkness_gate else strength
        Lt = signed_illumination(L,T,strength,darkness,self.darkness_gate,self.lambda_max)
        base = R*Lt
        residual = self.refine_net(torch.cat([low,base,T,gated,detail],1))
        out = dict(enhanced=(base+residual).clamp(0,1),base_enhanced=base,residual=residual,
                   reflectance_low=R,illumination_low=L,tapetum_attention=T,frequency_high=detail,
                   dark_prior=darkness,illumination_t=Lt,lambda_map=gated,attention_learned=self.rgb_attention)
        out["lambda"] = gated.mean()
        if high is not None:
            Rh,Lh = self.decom_net(high)
            out.update(reflectance_high=Rh,illumination_high=Lh,recon_low=(R*L).clamp(0,1),recon_high=(Rh*Lh).clamp(0,1))
        return out

def create_model(variant, base, lambda_max):
    from model_refinement import REFINE_VARIANTS, RefinementRetinexTapetum
    if variant in REFINE_VARIANTS:
        return RefinementRetinexTapetum(variant,base,lambda_max)
    if variant=="baseline":
        return RetinexTapetum(base=base,lambda_max=lambda_max)
    if variant not in ("full","no-rgb","no-dark","neither"):
        raise ValueError("Unknown variant.")
    return SignedRetinexTapetum(base,lambda_max,variant not in ("no-rgb","neither"),variant not in ("no-dark","neither"))
