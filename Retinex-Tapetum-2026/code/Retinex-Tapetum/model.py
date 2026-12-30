"""
RetinexTapetum.

EN: RGB Retinex decomposition, T22 RGB attention, signed spatial H and reconstruction.
TR: RGB Retinex ayrıştırması, T22 RGB dikkat, işaretli uzamsal H ve yeniden oluşturma.
The standard 3.5 panel selects the common SharedRefinement head; legacy heads
are isolated in legacy_refinement.py.
3.5 paneli ortak SharedRefinement ağını seçer; eski başlıklar ayrı dosyadadır.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# EN: RetinexNet-3C RGB-only PyTorch topology: 3→64→6, preserving height/width.
# TR: RetinexNet-3C RGB girişi: 3→64→6; en/boy değişmez, max-RGB girişi yok.
class DecomNet(nn.Module):
    """EN: Split RGB into RGB reflectance R and illumination L (sigmoid).
    TR: RGB görüntüyü üçer kanallı R ve L temsillerine ayırır (sigmoid).
    """
    def __init__(self, in_ch=3, base=64):
        super().__init__()
        if in_ch!=3 or base!=64:raise ValueError("RetinexNet-3C topology requires RGB and 64 features")
        self.head=nn.Conv2d(3,64,9,padding=4)
        self.body=nn.Sequential(*[nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.ReLU()) for _ in range(5)])
        self.out=nn.Conv2d(64,6,3,padding=1)
    def forward(self,x):
        return torch.sigmoid(self.out(self.body(self.head(x)))).split(3,dim=1)


class TapetumAttention(nn.Module):
    """EN: T22 = RGB input (3), L (3), D (1), chroma (3), local mean (3)
    and global context (9). No reflectance input; optional HF23 is experimental.
    TR: T22 = RGB (3), L (3), D (1), renk oranı (3), yerel ortalama (3),
    küresel bağlam (9). R girişi yok; isteğe bağlı HF23 deneysel.
    """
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
        """EN: Nine whole-image statistics before cropping: mean, std, quantiles.
        TR: Kesit almadan önce tam görüntüden 9 istatistik: ortalama, std, yüzdelik.
        """
        # EN: Flatten spatial dimensions only, retaining batch and RGB.
        # TR: Sadece uzamsal boyutları düzleştir; batch ve RGB kanallarını koru.
        flat = x.flatten(2)
        mean = flat.mean(dim=-1)
        std = flat.std(dim=-1, unbiased=False)
        # EN: Quantiles use the arithmetic RGB mean, not weighted luminance.
        # TR: Yüzdelikler ağırlıklı parlaklık değil aritmetik RGB ortalaması kullanır.
        intensity = flat.mean(dim=1)
        quantiles = torch.quantile(intensity, x.new_tensor([0.1, 0.5, 0.9]), dim=1).T
        return torch.cat([mean, std, quantiles], dim=1).view(x.shape[0], 9, 1, 1)

    def forward(self, x, L, D, context=None, *, frequency_high=None):
        if context is None:
            context = self.global_features(x)
        # EN: Per-pixel color ratios, stabilized in dark regions by 0.025.
        # TR: Piksel renk oranları; karanlık bölgelerde 0,025 ile dengelenir.
        chroma = x / (x.mean(dim=1, keepdim=True) + 0.025)
        # EN: 7×7 RGB neighborhood; preserve resolution, exclude padded values.
        # TR: 7×7 RGB komşuluk; çözünürlüğü koru, dolguyu ortalamaya katma.
        local = F.avg_pool2d(x, 7, stride=1, padding=3, count_include_pad=False)
        # EN: Broadcast nine global scalars to the crop; no new statistics.
        # TR: 9 genel istatistiği kesite yay; yeni istatistik hesaplama.
        context = context.expand(-1, -1, x.shape[-2], x.shape[-1])
        features = [x, L, D, chroma, local, context]
        if self.high_frequency:
            if frequency_high is None or frequency_high.shape != D.shape:
                raise ValueError("RGB Tapetum requires one aligned signed Wiener high-frequency channel")
            features.append(frequency_high)
        # EN: Concatenate along channels; CNN returns RGB attention T in [0,1].
        # TR: Kanal ekseninde birleştir; CNN [0,1] aralığında RGB T üretir.
        return torch.sigmoid(self.net(torch.cat(features, dim=1)))


def spatial_budgets(L):
    """EN: Shared signed RGB-safe budgets; TR: RGB sınırlarını koruyan ortak pay."""
    return L.amin(dim=1, keepdim=True), 1.0 - L.amax(dim=1, keepdim=True)


class LambdaMap(nn.Module):
    """EN: Twelve contrast-rich inputs; one signed H coefficient per pixel.
    TR: Kontrast içeren 12 giriş; her piksel için işaretli tek H katsayısı.
    """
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
        """EN: Twelve low-input-only cues; L itself remains unchanged.
        TR: Düşük ışık girdisinden 12 özellik; fiziksel L temsilini değiştirmez.
        """
        # EN/TR: Use the common luminance conversion / Ortak parlaklık dönüşümü.
        from shared_refinement import rgb_to_luminance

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
        # EN: H∈[-1,1]; choose the safe darkening/brightening budget G.
        # TR: H∈[-1,1]; karartma veya aydınlatma için güvenli G payını seç.
        H = self.net(self.features(L, dark_prior, low))
        lower, headroom = spatial_budgets(L)
        G = torch.where(H < 0, lower, headroom)
        spatial = H * G
        return (spatial, H, headroom) if return_maps else spatial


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

    LEGACY_ARCHITECTURE = "joint-3c-rgb-wiener-single-lambda-rich-h-global-attention-width64-v5"
    HF26_ARCHITECTURE = "joint-3c-rgb-wiener-single-lambda-rich-h-global-attention-width64-hf26-v6"
    ARCHITECTURE = "joint-3c-rgb-wiener-single-lambda-rich-h-global-attention-width64-v5-t22-no-r"

    def __init__(self, base=64, attention_high_frequency=False):
        super().__init__()
        if attention_high_frequency:
            self.ARCHITECTURE = self.ARCHITECTURE + "-experimental-hf23"
        self.decom_net = DecomNet(in_ch=3, base=64)
        self.tapetum_net = TapetumAttention(high_frequency=attention_high_frequency)
        self.lambda_map_net = LambdaMap(in_ch=12, base=64)
        # EN: Original head remains an explicit legacy CLI option; panel uses shared64.
        # TR: Original başlık eski CLI seçeneğidir; standart panel shared64 kullanır.
        from legacy_refinement import ColorRefinement
        self.refine_net = ColorRefinement(
            in_ch=13,
            base=max(base // 2, 16),
        )

    def forward(self, low, high=None, attention_context=None, attention_mode="learned", refinement_enabled=True):
        """Run enhancement; when high is provided, also return training-only terms."""
        # EN: Separate low-light input into task-oriented R/L representations.
        # TR: Düşük ışığı göreve özgü R/L temsillerine ayır.
        R_low, L_low = self.decom_net(low)

        # EN: Wiener detail and illumination-derived darkness; HF is not in T22.
        # TR: Wiener ayrıntı ve L'den karanlık; HF standart T22 girişinde yok.
        from shared_refinement import rgb_to_luminance, wiener_guide
        clean_R, clean_L, y_high = wiener_guide(low, R_low, L_low)
        dark_prior = torch.clamp(1.0 - rgb_to_luminance(L_low), 0.0, 1.0)

        # EN: T provides RGB weighting; Λ provides signed spatial magnitude.
        # TR: T RGB ağırlığı, Λ işaretli uzamsal değişim büyüklüğüdür.
        T = self.tapetum_net(low, L_low, dark_prior, attention_context,
                             frequency_high=y_high)
        if attention_mode == "ones":
            T = torch.ones_like(T)
        elif attention_mode == "pixel_mean":
            T = T.mean(dim=1, keepdim=True).expand_as(T)
        elif attention_mode != "learned":
            raise ValueError("Unknown attention mode")
        lambda_map, H, D = self.lambda_map_net(L_low, dark_prior, low, return_maps=True)

        # EN: L_t = L + Λ×T; I_base = R×L_t.
        # TR: Aydınlatma güncellemesi ve temel Retinex yeniden oluşturma.
        tapetum = lambda_map * T
        L_t = L_low + tapetum
        base_enh = R_low * L_t

        # EN: Standard shared head uses low/Base/R/L/HF (13 channels).
        # TR: Standart ortak ağ low/Base/R/L/HF (13 kanal) kullanır.
        # Explicit historical heads retain their own T/Λ input contract.
        from shared_refinement import features as shared_features
        refine_input = shared_features(low,base_enh,R_low,L_low,y_high) if getattr(self.refine_net,'shared_contract',None) else torch.cat([low, base_enh, T, lambda_map.expand_as(T), y_high], dim=1)
        residual = self.refine_net(refine_input) if refinement_enabled else torch.zeros_like(base_enh)
        enhanced = torch.clamp(base_enh + residual, 0.0, 1.0)

        # EN: Retain inspectable intermediate maps, not causal proof.
        # TR: Görselleştirme ve kayıp hesabına yönelik ara haritaları sakla.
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
            # EN: Paired normal input is training-only; inference is low-input-only.
            # TR: Normal eş yalnız eğitimde; çıkarım sadece düşük ışıkla yapılır.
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
