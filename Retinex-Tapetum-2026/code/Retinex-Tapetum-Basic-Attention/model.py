"""Independent DecomNet + Attention model, no other learned enhancement network."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
def rgb_to_luminance(x):
    """Convert RGB tensors to luminance while leaving single-channel maps unchanged."""
    if x.size(1) == 1:
        return x
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

class DecomNet(nn.Module):
    def __init__(self, in_ch=3, base=64):
        super().__init__()
        if in_ch!=3 or base!=64:raise ValueError("RetinexNet-3C topology requires RGB and 64 features")
        self.head=nn.Conv2d(3,64,9,padding=4)
        self.body=nn.Sequential(*[nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.ReLU()) for _ in range(5)])
        self.out=nn.Conv2d(64,6,3,padding=1)
    def forward(self,x):
        return torch.sigmoid(self.out(self.body(self.head(x)))).split(3,dim=1)

class TapetumAttention(nn.Module):
    """RGB attention from low RGB, illumination, darkness and 15 RGB features; no reflectance input."""
    def __init__(self, high_frequency=False):
        super().__init__()
        self.high_frequency = high_frequency
        self.net = nn.Sequential(
            nn.Conv2d(23 if high_frequency else 22, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 3, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, math.log(4.0))

    @staticmethod
    def global_features(x):
        flat = x.flatten(2)
        mean = flat.mean(dim=-1)
        std = flat.std(dim=-1, unbiased=False)
        intensity = flat.mean(dim=1)
        quantiles = torch.quantile(intensity, x.new_tensor([0.1, 0.5, 0.9]), dim=1).T
        return torch.cat([mean, std, quantiles], dim=1).view(x.shape[0], 9, 1, 1)

    def forward(self, x, L, D, context=None, *, frequency_high=None):
        if context is None:
            context = self.global_features(x)
        chroma = x / (x.mean(dim=1, keepdim=True) + 0.025)
        local = F.avg_pool2d(x, 7, stride=1, padding=3, count_include_pad=False)
        context = context.expand(-1, -1, x.shape[-2], x.shape[-1])
        features = [x, L, D, chroma, local, context]
        if self.high_frequency:
            if frequency_high is None or frequency_high.shape != D.shape:
                raise ValueError("RGB Tapetum requires one aligned signed Wiener high-frequency channel")
            features.append(frequency_high)
        return torch.sigmoid(self.net(torch.cat(features, dim=1)))

class RetinexTapetum(nn.Module):
    ARCHITECTURE="independent-decom-attention-width64-v2-t22-no-r"
    def __init__(self,base=64,attention_high_frequency=False):
        super().__init__()
        if base!=64 or attention_high_frequency:raise ValueError("Independent Basic model uses fixed 64-channel architecture")
        self.decom_net=DecomNet(in_ch=3,base=64)
        self.tapetum_net=TapetumAttention(high_frequency=False)
    def forward(self,low,high=None,attention_context=None,refinement_enabled=False):
        if refinement_enabled:raise ValueError("This independent Basic has no Refinement")
        R,L=self.decom_net(low)
        D=(1-rgb_to_luminance(L)).clamp(0,1)
        T=self.tapetum_net(low,L,D,attention_context)
        Lt=(L+T).clamp(0,1)
        active_maps={"tapetum_attention":T}
        base=R*Lt
        out=dict(enhanced=base.clamp(0,1),raw_enhanced=base,base_enhanced=base,
                 reflectance_low=R,illumination_low=L,illumination_t=Lt,dark_prior=D,
                 tapetum_increment=Lt-L,**active_maps)
        if high is not None:
            Rh,Lh=self.decom_net(high)
            out.update(reflectance_high=Rh,illumination_high=Lh,recon_low=R*L,recon_high=Rh*Lh)
        return out
