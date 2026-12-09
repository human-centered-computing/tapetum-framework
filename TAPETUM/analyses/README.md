# Retinex-Tapetum Analyses

Fixed-checkpoint diagnostic results on four paired low-light benchmarks. Each condition uses the same trained weights and test image pairs within a dataset; no model is retrained. Tables report image-wise mean PSNR, SSIM and full-resolution LPIPS. The arrow shows how the original illumination multiplier is changed. Bold and underlined values denote the best and second-best distinct displayed scores, respectively.

## LOL-v1 · 15 görüntü çifti

| Müdahale / yapılandırma | Aydınlatma çarpanı | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| Tam Retinex-Tapetum | 1 + Λ(x) ⊙ T(x) | **21.04** | **0.8316** | **0.1357** |
| Yalnızca Retinex tabanı | 1 + Λ(x) ⊙ T(x) → 1 | 10.13 | 0.4670 | 0.3085 |
| Artık iyileştirme yok | 1 + Λ(x) ⊙ T(x) | 19.53 | 0.8092 | 0.1438 |
| Tapetum güncellemesi yok | 1 + Λ(x) ⊙ T(x) → 1 | 12.37 | 0.6352 | 0.2702 |
| RGB dikkat modülasyonu (T(x)) yok; karanlık kapılı uzamsal yükseltme (Λ(x)) var | 1 + Λ(x) ⊙ T(x) → 1 + Λ(x) | **21.04** | **0.8316** | **0.1357** |
| RGB dikkat modülasyonu (T(x)) var; karanlık kapılı uzamsal yükseltme (Λ(x)) yok | 1 + Λ(x) ⊙ T(x) → 1 + T(x) | 19.37 | 0.8176 | 0.1547 |
| Yüksek frekans sinyali yok | 1 + Λ(x) ⊙ T(x) | **21.04** | **0.8316** | **0.1357** |
| Karanlık kapısı yok | 1 + Λ(x) ⊙ T(x) → 1 + Λₖ(x) ⊙ T(x) | <ins>20.26</ins> | <ins>0.8193</ins> | <ins>0.1431</ins> |

## LOL-v2 Real-Captured · 100 görüntü çifti

| Müdahale / yapılandırma | Aydınlatma çarpanı | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| Tam Retinex-Tapetum | 1 + Λ(x) ⊙ T(x) | 20.02 | 0.8405 | 0.1258 |
| Yalnızca Retinex tabanı | 1 + Λ(x) ⊙ T(x) → 1 | 12.85 | 0.5557 | 0.2392 |
| Artık iyileştirme yok | 1 + Λ(x) ⊙ T(x) | <ins>22.69</ins> | <ins>0.8544</ins> | <ins>0.1198</ins> |
| Tapetum güncellemesi yok | 1 + Λ(x) ⊙ T(x) → 1 | 16.35 | 0.7393 | 0.1906 |
| RGB dikkat modülasyonu (T(x)) yok; karanlık kapılı uzamsal yükseltme (Λ(x)) var | 1 + Λ(x) ⊙ T(x) → 1 + Λ(x) | 19.81 | 0.8381 | 0.1304 |
| RGB dikkat modülasyonu (T(x)) var; karanlık kapılı uzamsal yükseltme (Λ(x)) yok | 1 + Λ(x) ⊙ T(x) → 1 + T(x) | **24.40** | **0.8752** | **0.1088** |
| Yüksek frekans sinyali yok | 1 + Λ(x) ⊙ T(x) | 20.02 | 0.8405 | 0.1258 |
| Karanlık kapısı yok | 1 + Λ(x) ⊙ T(x) → 1 + Λₖ(x) ⊙ T(x) | 16.33 | 0.7964 | 0.1556 |

## LOL-v2 Synthetic · 100 görüntü çifti

| Müdahale / yapılandırma | Aydınlatma çarpanı | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| Tam Retinex-Tapetum | 1 + Λ(x) ⊙ T(x) | **25.05** | **0.9322** | **0.0577** |
| Yalnızca Retinex tabanı | 1 + Λ(x) ⊙ T(x) → 1 | 13.09 | 0.6403 | 0.1928 |
| Artık iyileştirme yok | 1 + Λ(x) ⊙ T(x) | <ins>21.31</ins> | 0.8911 | 0.0706 |
| Tapetum güncellemesi yok | 1 + Λ(x) ⊙ T(x) → 1 | 14.20 | 0.7308 | 0.1763 |
| RGB dikkat modülasyonu (T(x)) yok; karanlık kapılı uzamsal yükseltme (Λ(x)) var | 1 + Λ(x) ⊙ T(x) → 1 + Λ(x) | **25.05** | **0.9322** | **0.0577** |
| RGB dikkat modülasyonu (T(x)) var; karanlık kapılı uzamsal yükseltme (Λ(x)) yok | 1 + Λ(x) ⊙ T(x) → 1 + T(x) | <ins>21.31</ins> | 0.8944 | 0.1083 |
| Yüksek frekans sinyali yok | 1 + Λ(x) ⊙ T(x) | **25.05** | <ins>0.9321</ins> | <ins>0.0580</ins> |
| Karanlık kapısı yok | 1 + Λ(x) ⊙ T(x) → 1 + Λₖ(x) ⊙ T(x) | 19.36 | 0.8753 | 0.1256 |

## UHD-LL down4 · 150 görüntü çifti

| Müdahale / yapılandırma | Aydınlatma çarpanı | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| Tam Retinex-Tapetum | 1 + Λ(x) ⊙ T(x) | <ins>24.71</ins> | <ins>0.9115</ins> | <ins>0.0884</ins> |
| Yalnızca Retinex tabanı | 1 + Λ(x) ⊙ T(x) → 1 | 11.02 | 0.6152 | 0.2165 |
| Artık iyileştirme yok | 1 + Λ(x) ⊙ T(x) | 20.55 | 0.8545 | 0.1044 |
| Tapetum güncellemesi yok | 1 + Λ(x) ⊙ T(x) → 1 | 12.54 | 0.7550 | 0.1909 |
| RGB dikkat modülasyonu (T(x)) yok; karanlık kapılı uzamsal yükseltme (Λ(x)) var | 1 + Λ(x) ⊙ T(x) → 1 + Λ(x) | 23.58 | 0.9090 | 0.0924 |
| RGB dikkat modülasyonu (T(x)) var; karanlık kapılı uzamsal yükseltme (Λ(x)) yok | 1 + Λ(x) ⊙ T(x) → 1 + T(x) | 22.91 | 0.9040 | 0.0970 |
| Yüksek frekans sinyali yok | 1 + Λ(x) ⊙ T(x) | **24.77** | **0.9120** | **0.0883** |
| Karanlık kapısı yok | 1 + Λ(x) ⊙ T(x) → 1 + Λₖ(x) ⊙ T(x) | 20.11 | 0.8975 | 0.1111 |

## Deney notları / Protocol notes

- **RGB dikkat modülasyonu yok:** T(x) hem aydınlatma hesabında hem de son düzeltme ağının girdisinde 1’e sabitlenir.
- **Karanlık kapılı uzamsal yükseltme yok:** Λ(x) yalnızca aydınlatma hesabında 1’e sabitlenir. Son düzeltme ağı özgün Λ(x) haritasını almaya devam eder. Bu satır önceki Λ = 0 koşulunun yerine geçmiştir.
- **Karanlık kapısı yok:** Λₖ(x), son karanlık çarpımı kaldırılarak hesaplanır; karanlık önbilgisi güçlendirme ağının girdisinde kalır.
- **Yalnızca Retinex tabanı** ve **Tapetum güncellemesi yok** aynı aydınlatma çarpanını (1) kullanır. Son düzeltme yalnızca ikinci koşulda uygulanır.

Aydınlatma yolunda Λ = 1 kullanıldığında tam modele göre PSNR farkı LOL-v1’de −1.67 dB, LOL-v2 Real-Captured’da +4.38 dB, LOL-v2 Synthetic’te −3.75 dB ve UHD-LL down4’te −1.80 dB’dir. Son karanlık çarpımını kaldırmak dört kümenin tamamında PSNR ve SSIM’i düşürmüş, LPIPS’i artırmıştır. Sonuçlar, eğitilmiş modellerin bu çıkarım müdahalelerine verdiği tepkileri gösterir.

[Diagnostic evaluation code](../RetinexTapetum/RetinexTapetum_Ablation_Diagnostics_Dataset_Aware.py)
