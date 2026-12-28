# Retinex-3C-Refinement-Tapetum-RGB-Spatial

Bağımsız çalıştırmak için tüm model ailesi klasörünü alın; [Türkçe bağımsız çalıştırma ve kaynak açıklaması](../README-TR.md). Bu dosyadaki deney tanımı ve önceki kaynak kayıtları korunmuştur.

Referans: [Retinex-3C-Refinement](../../RetinexNet-3C-Refinement/README-TR.md). Özgün [RetinexNet kaynak commit'i](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py); [5.2 kaynak commit'i](https://github.com/human-centered-computing/tapetum-framework/tree/046ef6b1d94f39b7ea3537f1614b78d5afb9d3d8/Retinex-Tapetum-2026/source/Tests/5-RetinexNet-3C-Detail).

- Eski akış: DecomNet → RelightNet → RGB birleştirme → Wiener artık iyileştirme.
- Yeni akış: sabit 3C DecomNet → İmzalı RGB dikkat ve karanlık kapılı uzamsal güçlendirme birlikte sıfırdan eğitilir. → RGB birleştirme → sabit Wiener artık iyileştirme.
- `workflow.py` yalnız `both` koşulunu çalıştırır; başka Tapetum koşusunu gerektirmez. [Ortak motor](../Common/swap_stable.py) eski/yeni kodu START/END, Title ve Description ile belgeler. Önceki motor korunur. Her deney ayrı ağırlık ve test sonucu üretir.

İlk RGB epoch'unda sıfır gradyan saptanarak çalışma durdu. Yeni protokolde sıfır gradyan kontrolü korunur ve doygunluk bilgisi kaydedilir; eğitim kayıpları kırpılmamış artık toplamında hesaplanır, test çıktısı aynı şekilde kırpılır; gradyan normu 1.0 ile sınırlanır ve ortak Adam başlangıç öğrenme hızı 0.0001'dir. Eski checkpoint kimliği değiştirilmez; farklı deney adı gerekir. Yeni sonuç henüz doğrulanmadı.

<!-- TRAINING-LOSS-STANDARD -->
## Eğitim kayıpları, aktif ağlar ve optimizasyon

RGB: yalnız imzalı RGB dikkat ağı; Spatial: yalnız karanlık kapılı uzamsal kazanç ağı; RGB-Spatial: ikisi birlikte. Aynı sabit 3C DecomNet ve Wiener refiner kullanılır; RelightNet yerine Tapetum gelir. Dondurulan ağların ağırlıkları güncellenmez. Adam varsayılan LR 0.0001, gradyan normu sınırı 1.0; eğitim kaybı son kırpma öncesi artık toplamında hesaplanır. GAN/discriminator yoktur.

| Kayıp / fonksiyon | Katsayı | Görev | Kaynak |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Piksel farkını dayanıklı L1 benzeri kayıpla azaltır. | [`losses.py`:29](../Standalone/losses.py#L29) |
| ssim_loss | 0.35 | Yapısal benzerlik kaybı, 1 − SSIM. | [`losses.py`:46](../Standalone/losses.py#L46) |
| chroma_consistency_loss | 0.12 | Renk oranlarını normal hedefe yaklaştırır. | [`losses.py`:83](../Standalone/losses.py#L83) |
| luminance-charbonnier | 1.0 | Parlaklık farkını Charbonnier ile azaltır. | [`losses.py`:29](../Standalone/losses.py#L29) |
| luminance-ssim | 0.35 | Parlaklık yapısının benzerliğini korur. | [`losses.py`:46](../Standalone/losses.py#L46) |
| illumination_smoothness_loss | 0.06 | Aydınlatma haritasını görüntü kenarlarına duyarlı düzenler. | [`losses.py`:163](../Standalone/losses.py#L163) |

RGB önerilen başlangıç seti ilk üç satır; Spatial son üç satır; birleşik koşu ikisini seçebilir. CLI `--losses` açıkça seçilen terimleri ve katsayıları gerektirir; altı terimin hepsi her çalışmada zorunlu değildir. Gerçek kullanılan değerler protokolde kaydedilir. Diğer ortak kayıplar mevcut olsa da bu üç deneyin motoru yalnız bu altı anahtarı kabul eder.

Varsayılanlar: [`tapetum_pipeline.py`:41](../Common/tapetum_pipeline.py#L41); objective: [`tapetum_pipeline.py`:75](../Common/tapetum_pipeline.py#L75); aktif ağlar: [`swap_stable.py`:42](../Common/swap_stable.py#L42); düzeltme: [`swap_stable.py`:48](../Common/swap_stable.py#L48).
