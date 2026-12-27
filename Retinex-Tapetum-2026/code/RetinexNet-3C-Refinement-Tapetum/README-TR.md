# RetinexNet-3C-Refinement-Tapetum

Üç ayrı Tapetum mekanizması: RGB, uzamsal ve birleşik. Sabit 3C ile refinement kaynakları ayrı klasörlerdedir. Gerçek eğitim sonuçları ayrı ölçülür; özgün Retinex-Tapetum ayrı modeldir.

<!-- TRAINING-LOSS-STANDARD -->
## Eğitim kayıpları, aktif ağlar ve optimizasyon

RGB: yalnız imzalı RGB dikkat ağı; Spatial: yalnız karanlık kapılı uzamsal kazanç ağı; RGB-Spatial: ikisi birlikte. Aynı sabit 3C DecomNet ve Wiener refiner kullanılır; RelightNet yerine Tapetum gelir. Dondurulan ağların ağırlıkları güncellenmez. Adam varsayılan LR 0.0001, gradyan normu sınırı 1.0; eğitim kaybı son kırpma öncesi artık toplamında hesaplanır. GAN/discriminator yoktur.

| Kayıp / fonksiyon | Katsayı | Görev | Kaynak |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Piksel farkını dayanıklı L1 benzeri kayıpla azaltır. | [`losses.py`:29](Common/Reference/losses.py#L29) |
| ssim_loss | 0.35 | Yapısal benzerlik kaybı, 1 − SSIM. | [`losses.py`:46](Common/Reference/losses.py#L46) |
| chroma_consistency_loss | 0.12 | Renk oranlarını normal hedefe yaklaştırır. | [`losses.py`:83](Common/Reference/losses.py#L83) |
| luminance-charbonnier | 1.0 | Parlaklık farkını Charbonnier ile azaltır. | [`losses.py`:29](Common/Reference/losses.py#L29) |
| luminance-ssim | 0.35 | Parlaklık yapısının benzerliğini korur. | [`losses.py`:46](Common/Reference/losses.py#L46) |
| illumination_smoothness_loss | 0.06 | Aydınlatma haritasını görüntü kenarlarına duyarlı düzenler. | [`losses.py`:163](Common/Reference/losses.py#L163) |

RGB önerilen başlangıç seti ilk üç satır; Spatial son üç satır; birleşik koşu ikisini seçebilir. CLI `--losses` açıkça seçilen terimleri ve katsayıları gerektirir; altı terimin hepsi her çalışmada zorunlu değildir. Gerçek kullanılan değerler protokolde kaydedilir. Diğer ortak kayıplar mevcut olsa da bu üç deneyin motoru yalnız bu altı anahtarı kabul eder.

Varsayılanlar: [`tapetum_pipeline.py`:41](Common/tapetum_pipeline.py#L41); objective: [`tapetum_pipeline.py`:75](Common/tapetum_pipeline.py#L75); aktif ağlar: [`swap_stable.py`:42](Common/swap_stable.py#L42); düzeltme: [`swap_stable.py`:48](Common/swap_stable.py#L48).
