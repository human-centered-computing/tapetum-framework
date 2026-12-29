"""
RetinexTapetum.

Joint RGB-decomposition, Tapetum amplification and Wiener-guided refinement.
"""

import math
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
    """Local RGB attention with full low-image context and signed Wiener detail."""
    def __init__(self, high_frequency=False):
        super().__init__()
        self.high_frequency = high_frequency
        self.net = nn.Sequential(
            nn.Conv2d(26 if high_frequency else 25, 64, kernel_size=3, padding=1),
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

    def forward(self, x, L, R, D, context=None, *, frequency_high=None):
        if context is None:
            context = self.global_features(x)
        chroma = x / (x.mean(dim=1, keepdim=True) + 0.025)
        local = F.avg_pool2d(x, 7, stride=1, padding=3, count_include_pad=False)
        context = context.expand(-1, -1, x.shape[-2], x.shape[-1])
        features = [x, L, R, D, chroma, local, context]
        if self.high_frequency:
            if frequency_high is None or frequency_high.shape != D.shape:
                raise ValueError("RGB Tapetum requires one aligned signed Wiener high-frequency channel")
            features.append(frequency_high)
        return torch.sigmoid(self.net(torch.cat(features, dim=1)))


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


class ColorRefinement(nn.Module):
    """
    Residual head that repairs color and fine detail after Retinex reconstruction.

    The tanh output is scaled by 0.08 so this branch makes controlled corrections
    instead of overwriting the physically motivated R * L_t reconstruction.
    """

    def __init__(self, in_ch=13, base=24, alpha=None):
        super().__init__()
        from config import JOINT_DEFAULTS
        self.alpha=JOINT_DEFAULTS["refinement_alpha"] if alpha is None else float(alpha)
        self.residual_mode="tanh"
        self.net = nn.Sequential(
            DepthwiseSeparableConv(in_ch, base),
            ResidualBlock(base),
            ChannelGate(base),
            nn.Conv2d(base, 3, 3, 1, 1),
        )

    def forward(self, x):
        raw=self.net(x)
        return raw if self.residual_mode=="linear" else self.alpha * torch.tanh(raw)


class CNN64Refinement(nn.Module):
    """RGB Tapetum-style 13 → 64 → 64 → 3 residual head."""
    def __init__(self):
        super().__init__()
        self.alpha=1.0
        self.residual_mode="linear"
        self.net=nn.Sequential(
            nn.Conv2d(13,64,3,padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(64,64,3,padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(64,3,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        raw=self.net(x)
        return raw if self.residual_mode=="linear" else self.alpha*torch.tanh(raw)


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


class FixedRGBUnity(nn.Module):
    """No learned RGB attention; identical multiplier for every RGB channel."""
    def forward(self,low,L,R,dark_prior,context=None,frequency_high=None):
        return torch.ones_like(L)

class FixedPositiveBudget(nn.Module):
    """No learned H: H=1; only analytic physical headroom remains."""
    def forward(self,L,dark_prior,low,return_maps=False):
        _,headroom=spatial_budgets(L)
        H=torch.ones_like(headroom)
        return (headroom,H,headroom) if return_maps else headroom

class RetinexTapetum(nn.Module):
    """
    End-to-end RetinexTapetum enhancement model.

    Pipeline:
        1. Decompose low-light input into reflectance R_low and illumination L_low.
        2. Estimate detail and darkness cues from the input/illumination.
        3. Predict tapetum attention T and spatial amplification lambda_map.
        4. Build enhanced illumination tapetum = lambda_map * T
        L_t = L_low + tapetum.
        5. Reconstruct base image R_low * L_t and refine it with a small residual.
    """

    LEGACY_ARCHITECTURE = "ablation-attention-only-fixed-positive-budget-width64-v1"
    HF26_ARCHITECTURE = "joint-3c-rgb-wiener-single-lambda-rich-h-global-attention-width64-hf26-v6"
    ARCHITECTURE = "ablation-attention-only-fixed-positive-budget-width64-v1"

    def __init__(self, base=64, attention_high_frequency=False):
        super().__init__()
        if attention_high_frequency:
            self.ARCHITECTURE = self.HF26_ARCHITECTURE
        self.decom_net = DecomNet(in_ch=3, base=64)
        self.tapetum_net = TapetumAttention(high_frequency=attention_high_frequency)
        self.lambda_map_net = LambdaMap(in_ch=12, base=64)
        self.lambda_map_net=FixedPositiveBudget()
        self.refine_net = ColorRefinement(
            in_ch=13,
            base=max(base // 2, 16),
        )

    def forward(self, low, high=None, attention_context=None, attention_mode="learned", refinement_enabled=False):
        """Run enhancement; when high is provided, also return training-only terms."""
        # Retinex decomposition separates scene content from illumination.
        R_low, L_low = self.decom_net(low)

        # Detail and darkness cues guide where amplification should happen.
        clean_R, clean_L, y_high = wiener_guide(low, R_low, L_low)
        dark_prior = torch.clamp(1.0 - rgb_to_luminance(L_low), 0.0, 1.0)

        # Attention says where to amplify; lambda_map says how strongly.
        T = self.tapetum_net(low, L_low, R_low, dark_prior, attention_context,
                             frequency_high=y_high)
        if attention_mode == "ones":
            T = torch.ones_like(T)
        elif attention_mode == "pixel_mean":
            T = T.mean(dim=1, keepdim=True).expand_as(T)
        elif attention_mode != "learned":
            raise ValueError("Unknown attention mode")
        lambda_map, H, D = self.lambda_map_net(L_low, dark_prior, low, return_maps=True)

        # Tapetum illumination update: active, spatially adaptive light reuse.
        tapetum = lambda_map * T
        L_t = L_low + tapetum
        base_enh = R_low * L_t

        # Final residual correction restores small color/detail errors.
        refine_input = torch.cat([low, base_enh, T, lambda_map.expand_as(T), y_high], dim=1)
        residual = torch.zeros_like(base_enh)
        enhanced = torch.clamp(base_enh + residual, 0.0, 1.0)

        # Keep intermediate maps for visualization, debugging, and losses.
        out = {
            "enhanced": enhanced,
            "raw_enhanced": base_enh + residual,
            "clean_reflectance": clean_R,
            "clean_illumination": clean_L,
            "base_enhanced": base_enh,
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
            "selected_gate": torch.where(H < 0, L_low.amin(dim=1, keepdim=True), D),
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
