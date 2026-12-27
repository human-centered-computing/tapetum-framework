# RetinexNet-Refinement

<!-- TRAINING-LOSS-STANDARD -->
## Eğitim kayıpları ve düzeltme

Taban DecomNet/RelightNet dondurulur; Adam (varsayılan LR 0.001) yalnız Wiener rehberli RGB artık ağını eğitir. Son görüntü = base + ±0.08 sınırındaki öğrenilen artık, [0,1] kırpılır. Wiener filtre eğitilebilir ağ veya kayıp değildir. GAN/discriminator yoktur.

| Kayıp / fonksiyon | Katsayı | Görev | Kaynak |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Piksel farkını dayanıklı L1 benzeri kayıpla azaltır. | [`losses.py`:29](../RetinexNet-3C-Refinement-Tapetum/Common/Reference/losses.py#L29) |
| ssim_loss | 0.35 | Yapısal benzerlik kaybı, 1 − SSIM. | [`losses.py`:46](../RetinexNet-3C-Refinement-Tapetum/Common/Reference/losses.py#L46) |

Kayıp birleşimi: [`wiener_workflow.py`:17](../RetinexNet-3C-Refinement/wiener_workflow.py#L17).
