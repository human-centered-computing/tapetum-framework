"""Independent DecomNet + Amplification model, no other learned enhancement network."""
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

def spatial_budgets(L):
    """Shared signed RGB-safe budgets: every channel must remain in [0,1]."""
    return L.amin(dim=1, keepdim=True), 1.0 - L.amax(dim=1, keepdim=True)

class LambdaMap(nn.Module):
    """One signed spatial coefficient per pixel; contrast-rich 12→64→64→64→64→1 CNN."""
    def __init__(self, in_ch=12, base=64):
        super().__init__()
        if in_ch != 12 or base != 64:
            raise ValueError("LambdaMap requires twelve input and 64 feature channels")
        self.net = nn.Sequential(
            nn.Conv2d(12, 64, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 64, 3, padding=2, dilation=2),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 64, 3, padding=4, dilation=4),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 1, 1),
            nn.Tanh(),
        )
        nn.init.zeros_(self.net[-2].weight)
        nn.init.constant_(self.net[-2].bias, 1.0)

    @staticmethod
    def features(L, dark_prior, low):
        """Twelve low-input-only cues; contrast expansion leaves the physical L unchanged."""
        def avg(x, k):
            return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)
        def contrast(x, k):
            mean = avg(x, k)
            return ((x - mean) / (mean + 0.025)).clamp(-1, 1)
        log_l = torch.log1p(31 * rgb_to_luminance(L)) / math.log(32)
        log_x = torch.log1p(31 * rgb_to_luminance(low)) / math.log(32)
        edge = (log_l - avg(log_l, 3)).abs().clamp(0, 1)
        norm = ((log_l - log_l.mean((-2, -1), keepdim=True)) /
                (log_l.std((-2, -1), keepdim=True, unbiased=False) + 0.025)).clamp(-3, 3) / 3
        return torch.cat([L, dark_prior, log_l, contrast(log_l, 7),
                          contrast(log_l, 15), edge, norm, log_x,
                          contrast(log_x, 7), contrast(log_x, 15)], dim=1)

    def forward(self, L, dark_prior, low, return_maps=False):
        H = self.net(self.features(L, dark_prior, low))
        lower, headroom = spatial_budgets(L)
        G = torch.where(H < 0, lower, headroom)
        spatial = H * G
        return (spatial, H, headroom) if return_maps else spatial

class RetinexTapetum(nn.Module):
    ARCHITECTURE="independent-decom-amplification-width64-v2"
    def __init__(self,base=64,attention_high_frequency=False):
        super().__init__()
        if base!=64 or attention_high_frequency:raise ValueError("Independent Basic model uses fixed 64-channel architecture")
        self.decom_net=DecomNet(in_ch=3,base=64)
        self.lambda_map_net=LambdaMap(in_ch=12,base=64)
    def forward(self,low,high=None,attention_context=None,refinement_enabled=False):
        if refinement_enabled:raise ValueError("This independent Basic has no Refinement")
        R,L=self.decom_net(low)
        D=(1-rgb_to_luminance(L)).clamp(0,1)
        Lambda,H,upper=self.lambda_map_net(L,D,low,return_maps=True)
        Lt=(L+Lambda).clamp(0,1)
        active_maps={"lambda_map":Lambda,"spatial_strength":H,"headroom":upper,"selected_gate":torch.where(H<0,L.amin(dim=1,keepdim=True),upper)}
        base=R*Lt
        out=dict(enhanced=base.clamp(0,1),raw_enhanced=base,base_enhanced=base,
                 reflectance_low=R,illumination_low=L,illumination_t=Lt,dark_prior=D,
                 tapetum_increment=Lt-L,**active_maps)
        if high is not None:
            Rh,Lh=self.decom_net(high)
            out.update(reflectance_high=Rh,illumination_high=Lh,recon_low=R*L,recon_high=Rh*Lh)
        return out
