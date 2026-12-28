"""
RetinexTapetum.

Joint RGB-decomposition, Tapetum amplification and Wiener-guided refinement.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def rgb_to_luminance(x):
    """Convert RGB tensors to luminance while leaving single-channel maps unchanged."""
    if x.size(1) == 1:
        return x
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


class DepthwiseSeparableConv(nn.Module):
    """
    Efficient convolution block.

    The depthwise convolution extracts spatial patterns per channel, then the
    1x1 pointwise convolution mixes channels. This keeps the model fast while
    preserving most of the representational power needed for enhancement.
    """

    def __init__(self, in_ch, out_ch, activation=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch),
            nn.Conv2d(in_ch, out_ch, 1),
        ]
        if activation:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    """Residual feature block used to refine features without losing input detail."""

    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            DepthwiseSeparableConv(channels, channels),
            DepthwiseSeparableConv(channels, channels, activation=False),
        )

    def forward(self, x):
        return F.relu(x + self.body(x), inplace=True)


class ChannelGate(nn.Module):
    """Channel attention block that learns which feature channels matter most."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)


# RetinexNet-3C topology, PyTorch port; maximum-RGB input channel omitted.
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
    """
    Predict where the tapetum amplification should be active.

    Input channels:
        low RGB + RGB L + dark prior = 7 channels.

    Output:
        3-channel attention map T in [0, 1]. Larger values mean the model wants
        more photon-reuse-inspired illumination amplification in that region.
    """

    def __init__(self, in_ch=7, base=32):
        super().__init__()
        self.enc = nn.Sequential(
            DepthwiseSeparableConv(in_ch, base),
            ResidualBlock(base),
            ChannelGate(base),
        )
        self.down = nn.Sequential(
            nn.AvgPool2d(2),
            DepthwiseSeparableConv(base, base * 2),
            ResidualBlock(base * 2),
        )
        self.context = nn.Sequential(
            nn.Conv2d(base * 2, base * 2, 3, 1, 2, dilation=2, groups=base * 2),
            nn.Conv2d(base * 2, base * 2, 1),
            nn.ReLU(inplace=True),
            ChannelGate(base * 2),
        )
        self.up = nn.Conv2d(base * 2, base, 1)
        self.fuse = nn.Sequential(
            DepthwiseSeparableConv(base * 2, base),
            nn.Conv2d(base, 3, 1),
        )

    def forward(self, x):
        e = self.enc(x)
        c = self.context(self.down(e))
        c = F.interpolate(c, size=e.shape[-2:], mode="bilinear", align_corners=False)
        c = self.up(c)
        raw = self.fuse(torch.cat([e, c], dim=1))
        return torch.sigmoid(raw)


class LambdaMap(nn.Module):
    """
    Predict one shared spatial amplification strength per pixel.
    Her piksel için tek ortak uzamsal güçlendirme katsayısı üretir.

    The signed spatial strength is gated by L for darkening and (1-L) for brightening.
    İşaretli uzamsal güçlendirme karartma için L, aydınlatma için (1-L) ile kapılanır.
    """

    def __init__(self, in_ch=4, base=16):
        super().__init__()
        self.net = nn.Sequential(
            DepthwiseSeparableConv(in_ch, base),
            ResidualBlock(base),
            nn.Conv2d(base, 1, 1),
            nn.Tanh(),
        )

    def forward(self, L, dark_prior, return_maps=False):
        x = torch.cat([L, dark_prior], dim=1)
        H = self.net(x)
        # H is B×1×height×width; L and D are RGB, so broadcasting preserves channels.
        # H tek kanallıdır; L ve D RGB olduğu için işlem üç kanala yayılır.
        D = 1.0 - L
        # Darken with available light; brighten with remaining headroom.
        # Mevcut ışıkla karart; kalan aydınlanma kapasitesiyle güçlendir.
        spatial = torch.where(H < 0, H * L, H * D)
        return (spatial, H, D) if return_maps else spatial


class ColorRefinement(nn.Module):
    """
    Residual head that repairs color and fine detail after Retinex reconstruction.

    The tanh output is scaled by 0.08 so this branch makes controlled corrections
    instead of overwriting the physically motivated R * L_t reconstruction.
    """

    def __init__(self, in_ch=13, base=24):
        super().__init__()
        self.net = nn.Sequential(
            DepthwiseSeparableConv(in_ch, base),
            ResidualBlock(base),
            ChannelGate(base),
            nn.Conv2d(base, 3, 3, 1, 1),
        )

    def forward(self, x):
        return 0.08 * torch.tanh(self.net(x))


def local_mean(x,window):
    pad=window//2
    return F.avg_pool2d(F.pad(x,(pad,pad,pad,pad),mode='replicate'),window,stride=1)

def wiener_guide(low,r,l,pool=15,window=3,strength=1.0):
    y=rgb_to_luminance(low)
    gy,gx=torch.gradient(local_mean(y,3),dim=(-2,-1))
    edge=local_mean(torch.sqrt(gy.square()+gx.square()),7)
    mask=edge<=torch.quantile(edge.flatten(1),.2,dim=1).view(-1,1,1,1)
    mask=mask.to(r.dtype)
    def clean(x):
        m=local_mean(x,window)
        variance=(local_mean(x.square(),window)-m.square()).clamp_min(0)
        noise=(variance*mask).sum((-2,-1),keepdim=True)/mask.sum((-2,-1),keepdim=True).clamp_min(1)
        gain=(1-strength*noise/(variance+1e-12)).clamp_min(0)
        return m+gain*(x-m)
    rc,lc=clean(r),clean(l)
    y=rgb_to_luminance(rc*lc)
    return rc,lc,y-local_mean(y,pool)


class RetinexTapetum(nn.Module):
    """
    End-to-end RetinexTapetum enhancement model.

    Pipeline:
        1. Decompose low-light input into reflectance R_low and illumination L_low.
        2. Estimate detail and darkness cues from the input/illumination.
        3. Predict RGB attention T and update L_rgb = clip(L_low + T, 0, 1).
        4. Predict one signed spatial correction from L_rgb and add it:
        L_t = L_rgb + lambda_map. Both branches train jointly.
        5. Reconstruct base image R_low * L_t and refine it with a small residual.
    """

    ARCHITECTURE = "joint-3c-rgb-wiener-sequential-direct-shared-h"

    def __init__(self, base=64):
        super().__init__()
        self.decom_net = DecomNet(in_ch=3, base=64)
        self.tapetum_net = TapetumAttention(in_ch=7, base=base)
        self.lambda_map_net = LambdaMap(
            in_ch=4,
            base=max(base // 2, 12),
        )
        self.refine_net = ColorRefinement(
            in_ch=13,
            base=max(base // 2, 16),
        )

    def forward(self, low, high=None):
        """Run enhancement; when high is provided, also return training-only terms."""
        # Retinex decomposition separates scene content from illumination.
        R_low, L_low = self.decom_net(low)

        # Detail and darkness cues guide where amplification should happen.
        clean_R, clean_L, y_high = wiener_guide(low, R_low, L_low)
        dark_prior = torch.clamp(1.0 - rgb_to_luminance(L_low), 0.0, 1.0)

        # Attention says where to amplify; lambda_map says how strongly.
        attention_input = torch.cat([low, L_low, dark_prior], dim=1)
        T = self.tapetum_net(attention_input)
        # Direct RGB addition; no darkness multiplier. Clip only the illumination range.
        # Doğrudan RGB toplama; karanlık çarpanı yok. Yalnız aydınlatma aralığı kırpılır.
        rgb_darkness = 1.0 - L_low  # Diagnostic map only / Yalnız tanı haritası
        L_rgb = (L_low + T).clamp(0.0, 1.0)
        spatial_dark_prior = (1.0 - rgb_to_luminance(L_rgb)).clamp(0.0, 1.0)
        lambda_map, H, D = self.lambda_map_net(L_rgb, spatial_dark_prior, return_maps=True)
        L_t = L_rgb + lambda_map
        tapetum = L_t - L_low
        rgb_base = R_low * L_rgb
        base_enh = R_low * L_t

        # Final residual correction restores small color/detail errors.
        refine_input = torch.cat([low, base_enh, T, lambda_map, y_high], dim=1)
        residual = self.refine_net(refine_input)
        enhanced = torch.clamp(base_enh + residual, 0.0, 1.0)

        # Keep intermediate maps for visualization, debugging, and losses.
        out = {
            "enhanced": enhanced,
            "raw_enhanced": base_enh + residual,
            "clean_reflectance": clean_R,
            "clean_illumination": clean_L,
            "base_enhanced": base_enh,
            "rgb_base": rgb_base,
            "rgb_illumination": L_rgb,
            "rgb_increment": L_rgb - L_low,
            "rgb_darkness": rgb_darkness,
            "spatial_dark_prior": spatial_dark_prior,
            "residual": residual,
            "reflectance_low": R_low,
            "illumination_low": L_low,
            "tapetum_attention": T,
            "frequency_high": y_high,
            "dark_prior": dark_prior,
            "illumination_t": L_t,
            "lambda_map": lambda_map,
            "spatial_strength": H,
            "headroom": D,
            "tapetum_increment": tapetum,
            "lambda": lambda_map.mean(),
        }

        if high is not None:
            # Training uses the normal-light pair to regularize decomposition.
            R_high, L_high = self.decom_net(high)
            out.update(
                {
                    "reflectance_high": R_high,
                    "illumination_high": L_high,
                    "recon_low": torch.clamp(R_low * L_low, 0.0, 1.0),
                    "recon_high": torch.clamp(R_high * L_high, 0.0, 1.0),
                }
            )

        return out
