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

## Eski tez modeli: bağımsız eğitim ve değerlendirme

Bu klasör **özgün tarihsel tez modelidir**; yeni RetinexTapetum ortak
karşılaştırma modelinden ayrıdır. Klasörü tüm dosyalarıyla kopyalayın ve
kendi paketlerini kurun. Bağımsız çalıştırıcı, açık veri/çıktı yolları ve
cihaz seçimini mevcut özgün eğitim, model, kayıp ve profil koduna aktarır.
Projenin kardeş model dosyalarını kullanmaz.

```bash
python -m pip install -r requirements.txt
python standalone.py train --dataset /veri/dataset --output /yeni/checkpoints --profile LOL-v2 --variant Real_captured
python standalone.py test --dataset /veri/dataset --weights /yeni/checkpoints --output /yeni/results --paired --metrics psnr ssim loe performance visual --png
```

Eğitim için `Train/Low`, `Train/Normal` dizinlerinde birebir eşleşen
dosya adları (uzantıları dahil); eşlenik test için `Test/Low`, `Test/Normal`
dizinlerinde eşleşen dosya gövdeleri gerekir. Eşlenmemiş veri seti için
`--paired` kullanılmaz; düşük ışıklı görüntüler dizini (veya `Test/Low`,
`Low` içeren veri seti) gösterilir ve referanssız ölçütler seçilir.
Testte güvenilir, uyumlu `best.pth` dosyası veya onun dizini belirtilebilir.
Yeni çıktı yolu zorunludur; eski çıktıların üzerine yazılmaz. `--resume`
yalnız aynı bağımsız çalışma protokolü ve son checkpoint ile mümkündür.
`--device cpu` veya `--device cuda` seçilebilir; varsayılan otomatiktir.
Tarihsel profil ve kayıp katsayıları varsayılan olarak korunur.
`--epochs`, `--batch-size`, `--crop`, `--base`, `--seed` ve
`--workers` ile farklı deney seçilebilir. Özgün LPIPS eğitim kaybı,
standart AlexNet algısal ağ ağırlıklarını kendi paket önbelleğinde ister;
çalıştırıcı model kodu yüklemez. `--without-lpips` yalnız açıkça
seçilen hızlı kontrol/ablasyon içindir; **özgün tez amacı değildir.**
NIQE, BRISQUE ve PI için isteğe bağlı `requirements-metrics.txt` ve
paketlerin standart ağırlık önbellekleri gerekir. Bunlar ana model
ağırlıkları değil, kayıp/değerlendirme bağımlılıklarıdır.

### Kaynak kökeni

- Özgün model, eğitim, ayarlar, veri, kayıp, çıkarım ve tarihsel metrik
  dosyaları,
  [682aa97 TAPETUM/RetinexTapetum](https://github.com/human-centered-computing/tapetum-framework/tree/682aa97988998a94ab1fa223bd5b1cea2d076a34/TAPETUM/RetinexTapetum)
  revizyonundan birebir korunur. Profil varsayılanı base 128, batch 2,
  crop 256, 120 epoch, Adam + cosine zamanlayıcı ve özgün kayıp
  katsayılarıdır. Eski `test.py` ve `evaluate_metrics.py` tarihsel
  yol/protokollerini koruduğundan bağımsız kullanıcı `standalone.py`
  çalıştırmalıdır.
- `standalone.py`: açık veri/yol/cihaz seçimi, özgün model ve RGB PNG
  dışa aktarma davranışı, kaynak/checkpoint/veri SHA-256 kayıtları.
  Test ağırlığı `weights_only=True` ile yüklenir; özgün dosyalar
  değiştirilmemiştir.
- `standard_evaluate.py`, ortak
  [c7cdef4](https://github.com/human-centered-computing/tapetum-framework/blob/c7cdef4a1ab0e470a675980b31d868dcb7a24aa6/Retinex-Tapetum-2026/source/Model-Evaluation/evaluate.py)
  değerlendirme motorunun birebir kopyasıdır. SHA-256
  `9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023`.
  İsteğe bağlı göreceli parlaklık gürültüsü maskesi/ölçüsü,
  [5c4c86d ortak workflow](https://github.com/human-centered-computing/tapetum-framework/blob/5c4c86db5533889de90a601a2d6f08d605462b64/Retinex-Tapetum-2026/code/RetinexTapetum/workflow.py)
  kodundan alınmıştır. Standart 8-bit PNG metrikleri, özgün tez
  değerlendiricisinin float/padded SSIM protokolüyle birebir aynı değildir;
  sonuçlar karıştırılmamalıdır.

Bağımsız klasörde, depo kökündeki özgün AGPL-3.0 lisansı [LICENSE](LICENSE) dosyasında korunur. Paketleme farklı lisans getirmez.
