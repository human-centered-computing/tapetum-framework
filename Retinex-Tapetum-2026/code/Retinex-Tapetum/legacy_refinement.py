"""Historical refinement implementations, not the standard 3.5 SharedRefinement.

TR: Bu sınıflar açıkça seçilen original/cnn64 yolları içindir. Güncel 3.5
karşılaştırma paneli shared_refinement.SharedRefinement kullanır. Eski ağırlık
anahtarlarının ve tarihsel deneylerin yapısı korunur; yeni ortak ağa karışmaz.
EN: These classes are for explicitly selected original/cnn64 paths. The current
3.5 comparison panel uses SharedRefinement. Historical parameter keys and
experimental paths are preserved; they are not used by the shared head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """
    EN: Efficient convolution block.
    TR: Kanal başına 3×3 ve kanalları birleştiren 1×1 evrişim.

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
    """EN: Residual feature block. TR: Eski başlıkta girdiyi koruyan artık blok."""

    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            DepthwiseSeparableConv(channels, channels),
            DepthwiseSeparableConv(channels, channels, activation=False),
        )

    def forward(self, x):
        return F.relu(x + self.body(x), inplace=True)


class ChannelGate(nn.Module):
    """EN: Learns channel weights. TR: Eski başlıkta özellik kanalı ağırlıklarını öğrenir."""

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


class ColorRefinement(nn.Module):
    """
    EN: Historical residual head for color and detail.
    TR: Eski renk ve ayrıntı düzeltme ağı; güncel ortak ağ değildir.

    Tanh mode uses configurable alpha; linear mode returns the raw residual.
    TR: Tanh modunda alpha ile ölçekler; doğrusal modda ham artığı döndürür.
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
    """EN: Alternative 13 → 64 → 64 → 3 head; TR: alternatif 13 girişli artık ağı."""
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


