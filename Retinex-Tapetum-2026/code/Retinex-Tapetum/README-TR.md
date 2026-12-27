# Retinex-Tapetum

Özgün araştırma modeli TAPETUM/RetinexTapetum klasöründen dosya içeriği değişmeden alındı. Yeni aşamalı Tapetum mekanizması ile karıştırılmaz. Ağırlıklar ayrı kalır; eğitim başlatılmadı.

<!-- TRAINING-LOSS-STANDARD -->
## Eğitim kayıpları ve optimizasyon

Özgün tez modeli: tüm model Adam ve CosineAnnealingLR ile eğitilir. Aşağıdaki katsayılar config.py veri seti profillerinden gelir. LPIPS bir algısal kayıptır, adversarial discriminator değildir. GAN yoktur.

| Kayıp / fonksiyon | Katsayı | Görev | Kaynak |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Piksel farkını dayanıklı L1 benzeri kayıpla azaltır. | [`losses.py`:29](losses.py#L29) |
| ssim_loss | 0.35 | Yapısal benzerlik kaybı, 1 − SSIM. | [`losses.py`:46](losses.py#L46) |
| color_consistency_loss | 0.06 | Ortalama RGB renklerini hedefe yaklaştırır. | [`losses.py`:70](losses.py#L70) |
| chroma_consistency_loss | 0.12 | Renk oranlarını korur. | [`losses.py`:83](losses.py#L83) |
| attention_regularization | 0.012 | Dikkat haritasının gereksiz büyümesini sınırlar. | [`losses.py`:97](losses.py#L97) |
| edge_detail_loss | 0.04 | Parlaklık kenarlarının ayrıntısını korur. | [`losses.py`:117](losses.py#L117) |
| dark_region_chroma_noise_loss | 0.01 | Karanlık bölgelerde renk gürültüsü farklarını azaltır. | [`losses.py`:126](losses.py#L126) |
| lpips_perceptual_loss | 0.08 | Algısal farkı ölçer; etkinse sabit ön-eğitimli ağ kullanılır. | [`losses.py`:147](losses.py#L147) |
| reconstruction low | 1.0 | Düşük ışık R×L yeniden oluşturma. | [`losses.py`:205](losses.py#L205) |
| reconstruction high | 0.85 | Normal ışık R×L yeniden oluşturma. | [`losses.py`:206](losses.py#L206) |
| reflectance consistency | 0.06 | Aynı sahnenin iki yansımasını eşitler. | [`losses.py`:207](losses.py#L207) |
| illumination smoothness low | 0.08 | Düşük aydınlatma düzgünlüğü. | [`losses.py`:208](losses.py#L208) |
| illumination smoothness high | 0.08 | Normal aydınlatma düzgünlüğü. | [`losses.py`:209](losses.py#L209) |
| illumination smoothness enhanced | 0.06 | Güncellenen aydınlatma düzgünlüğü. | [`losses.py`:210](losses.py#L210) |

Objective: [`losses.py`:234](losses.py#L234); optimizer: [`train.py`:536](train.py#L536); config: [`config.py`:314](config.py#L314).
