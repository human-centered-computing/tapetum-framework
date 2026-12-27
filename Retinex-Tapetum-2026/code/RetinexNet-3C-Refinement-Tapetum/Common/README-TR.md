# Retinex-3C-Refinement-Tapetum-Common

Bağımsız çalıştırmak için tüm model ailesi klasörünü alın; [Türkçe bağımsız çalıştırma ve kaynak açıklaması](../README-TR.md). Bu dosyadaki deney tanımı ve önceki kaynak kayıtları korunmuştur.

Üç bağımsız koşunun ortak ve doğrulanmış motoru; koşular birbirinin eğitilmiş ağırlığını kullanmaz. Referans: [Retinex-3C-Refinement](../../RetinexNet-3C-Refinement/README-TR.md). Eski 5.3.1–3 kaynak kodu `swap_previous.py` olarak, SHA-256 9e4b4a960a607d664cef2cd9dad9ca623a1957ec00593b9c1fa81cd0c7094b63 ile korunur.

`swap_stable.py` değişiklikleri: predict aşamasında eğitim kaybı final kırpma öncesi artık toplamında hesaplanır, test kırpması ve temel girdi korunur. Train aşamasında sıfır/eksik/sonlu olmayan gradyan kontrolü kalır; doygunluk bilgisi ve 1.0 gradyan normu sınırı eklenir. Main aşamasında 0.001 → 0.0001 Adam başlangıç hızı kullanılır; üç deney için eşit, farklı deney protokolüdür. İlk gerçek RGB epoch'u sıfır gradyanla durdu; kırpma ve doygunluğun neden-sonuç katkısı henüz gerçek veriyle ölçülmedi.

`launcher.py` kanonik kaynakları SHA ile doğrulayıp ayrı çalışma dizinine yerleştirir; uyuşmayan dosyanın üstüne yazmaz. `comparison.py` kayıtlı sonuçları yeniden eğitmeden karşılaştırır. Her değişiklik START/END, Title ve Description ile izlenebilir. `python -m unittest test_stable`: sentetik kırpma ve gradyan regresyonu, üç koşuda sabit ağırlık ve aktif parametre kontrolü. Gerçek eğitim/test henüz doğrulanmadı.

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

Varsayılanlar: [`tapetum_pipeline.py`:41](tapetum_pipeline.py#L41); objective: [`tapetum_pipeline.py`:75](tapetum_pipeline.py#L75); aktif ağlar: [`swap_stable.py`:42](swap_stable.py#L42); düzeltme: [`swap_stable.py`:48](swap_stable.py#L48).
