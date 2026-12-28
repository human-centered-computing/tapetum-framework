"""Controlled section-6 joint ablations using the pinned full-model components."""
import torch
from torch import nn
from torch.nn import functional as F
from joint_reference import (RetinexTapetum, DecomNet, TapetumAttention, LambdaMap, ColorRefinement,
                             rgb_to_luminance, wiener_guide)

SWITCHES={
    'decom':(False,False,False,False),
    'rgb':(True,False,False,False),
    'spatial':(False,True,False,False),
    'rgb-spatial':(True,True,False,False),
    'refinement':(False,False,True,False),
    'rgb-refinement':(True,False,True,False),
    'spatial-refinement':(False,True,True,False),
    'rgb-spatial-refinement':(True,True,True,False),
    'relight-refinement':(False,False,True,True),
}
VARIANTS=tuple(SWITCHES)

def variant_from_switches(rgb,spatial,refinement,relight=False):
    """Relight is an explicit fourth switch, permitted only with Refinement alone."""
    flags=(rgb,spatial,refinement,relight)
    if not all(type(x) is bool for x in flags):raise ValueError('Switches must be boolean')
    for name,value in SWITCHES.items():
        if value==flags:return name
    raise ValueError('RelightNet control requires Refinement ON, RGB and Spatial OFF')


class SameConv(nn.Conv2d):
    """TensorFlow SAME padding including asymmetric padding on even stride-2 input."""
    def forward(self,x):
        h,w=x.shape[-2:]
        kh,kw=self.kernel_size; sh,sw=self.stride
        ph=max(0,((h+sh-1)//sh-1)*sh+kh-h)
        pw=max(0,((w+sw-1)//sw-1)*sw+kw-w)
        return super().forward(F.pad(x,(pw//2,pw-pw//2,ph//2,ph-ph//2)))


class RelightNet(nn.Module):
    """Port of the project's normal RetinexNet-3C RelightNet topology."""
    def __init__(self,base=64):
        super().__init__()
        self.head=SameConv(6,base,3)
        self.down=nn.ModuleList([SameConv(base,base,3,stride=2) for _ in range(3)])
        self.up=nn.ModuleList([SameConv(base,base,3) for _ in range(3)])
        self.fusion=nn.Conv2d(base*3,base,1)
        self.out=SameConv(base,3,3)
    def forward(self,l,r):
        feats=[self.head(torch.cat((r,l),1))]
        for layer in self.down:
            feats.append(F.relu(layer(feats[-1])))
        def resize(x,ref):
            return F.interpolate(x,size=ref.shape[-2:],mode='nearest')
        x=feats[-1]; ups=[]
        for layer,skip in zip(self.up,reversed(feats[:-1])):
            x=F.relu(layer(resize(x,skip)))+skip
            ups.append(x)
        return self.out(self.fusion(torch.cat([resize(z,x) for z in ups],1)))


class JointAblation(nn.Module):
    ARCHITECTURE='joint-3c-controlled-additive-ablation'
    def __init__(self,variant,base=64,high_frequency=True,darkness_gate=True):
        super().__init__()
        if variant not in VARIANTS or base!=64:
            raise ValueError('Select a valid variant and width 64')
        if type(high_frequency) is not bool or type(darkness_gate) is not bool:raise ValueError("High frequency and darkness gate switches must be boolean")
        self.variant=variant;self.high_frequency=high_frequency;self.darkness_gate=darkness_gate
        self.rgb,self.spatial,self.refinement,self.relight=SWITCHES[variant]
        self.decom_net=DecomNet()
        if self.rgb:self.tapetum_net=TapetumAttention(7,base)
        if self.spatial:self.lambda_map_net=LambdaMap(4,base//2)
        if self.relight:self.relight_net=RelightNet(base)
        if self.refinement:self.refine_net=ColorRefinement(13,base//2)

    def forward(self,low,high=None):
        if self.variant=='rgb-spatial-refinement' and self.high_frequency and self.darkness_gate:
            return RetinexTapetum.forward(self,low,high)
        r,l=self.decom_net(low)
        dark=(1-rgb_to_luminance(l)).clamp(0,1)
        out={'reflectance_low':r,'illumination_low':l,'dark_prior':dark}
        if self.refinement:
            rc,lc,hf=wiener_guide(low,r,l)
            if not self.high_frequency:hf=torch.zeros_like(hf)
            out.update(clean_reflectance=rc,clean_illumination=lc,frequency_high=hf)
        zeros=torch.zeros_like(l)
        t_slot=lm_slot=zeros
        if self.relight:
            lt=self.relight_net(l,r)
        elif self.rgb or self.spatial:
            t=self.tapetum_net(torch.cat((low,l,dark),1)) if self.rgb else torch.ones_like(l)
            if self.spatial:
                budget=(1-l).clamp(0,1)
                h=self.lambda_map_net.net(torch.cat((l,dark),1))
                lm=h*budget if self.darkness_gate else h.expand_as(l)
                inc=lm*t
                out.update(spatial_strength=h,headroom=budget,tapetum_increment=inc)
            else:
                inc=t
                out['tapetum_increment']=inc
            lt=l+inc
            if not self.spatial or not self.darkness_gate:
                lt=lt.clamp(0,1)
            out.update(dark_prior=dark)
            if self.rgb:out['tapetum_attention']=t;t_slot=t
            if self.spatial:out['lambda_map']=lm;lm_slot=lm
        else:
            # Neither learned Tapetum branch selected: no relighting.
            lt=l
        base=r*lt
        raw=base
        if self.refinement:
            # Absent learned map slots are zero, preserving the exact full
            # architecture without introducing an implicit mechanism.
            residual=self.refine_net(torch.cat((low,base,t_slot,lm_slot,hf),1))
            raw=base+residual
            out['residual']=residual
        out.update(illumination_t=lt,base_enhanced=base,raw_enhanced=raw,enhanced=raw.clamp(0,1))
        if self.rgb and self.spatial:out['lambda']=out['lambda_map'].mean()
        if high is not None:
            rh,lh=self.decom_net(high)
            out.update(reflectance_high=rh,illumination_high=lh,
                recon_low=(r*l).clamp(0,1),recon_high=(rh*lh).clamp(0,1))
        return out
