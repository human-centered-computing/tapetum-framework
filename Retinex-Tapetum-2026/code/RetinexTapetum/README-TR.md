# RetinexTapetum — Uçtan uca ortak eğitim

Özgün RetinexNet ile karşılaştırmak için yeni, bağımsız model. Önceden eğitilmiş başka model veya checkpoint gerektirmez. Eski tez modeli ayrı `Retinex-Tapetum` klasöründe korunur.

## Üç ana geliştirme

1. **RetinexNet-3C ayrıştırması:** R ve L üçer kanaldır. Maksimum RGB yardımcı girişini kaldırdık; yalnız RGB giriş, 64 özellik, 9×9 ilk konvolüsyon, beş 3×3 ara konvolüsyon, tek 6 kanallı çıkış ve sigmoid. [DecomNet](model.py).
2. **Tapetum:** RelightNet yerine RGB dikkat (sigmoid, [0,1]) ve karanlık kapılı uzamsal kazanç. D = 1 − Y(L), Λ = λmax × spatial(L,D) × D, L'=L × (1+Λ×T). Aydınlatma bastırılmaz, yalnız artırılır.
3. **Wiener rehberli ayrıntı:** R ve L ayrı ayrı kanal bazlı yerel Wiener süzgecinden geçer; temiz R×L parlaklığının yerel ortalaması çıkarılarak işaretli yüksek frekans haritası üretilir. Orijinal 13 kanallı Refinement ağı bu haritayı diğer 12 girişle alır; ±0.08 sınırlı RGB artık düzeltmesi yapar. Wiener filtresi sabit işlemdir, eğitilen ağ değildir.

[model.py](model.py) bütün mimariyi doğrudan içerir; çalışma anında yama ya da dış model indirme yoktur. Dört ağın tamamı aynı PyTorch geri yayılımında eğitilir.

## Kayıp (cezalandırma) fonksiyonları

Tek toplam kayıp = Decomposition + RGB + Spatial + Refinement. Her grubun aşağıdaki iç katsayıları vardır. Gruplar farklı kayıp amaçlarını ifade eder; ağlar dondurulmaz ve gradyanlar ortak modelde yayılır. [joint_losses.py](joint_losses.py) hesaplamanın kaynağıdır. [losses.py](losses.py) ortak kayıp yardımcılarını içerir.

| Grup | Fonksiyon | Katsayı | Görevi |
|---|---|---:|---|
| DecomNet | L1 düşük yeniden oluşturma | 1 | R×L düşük ışık girişine yaklaşır |
| DecomNet | L1 normal yeniden oluşturma | 1 | R×L normal hedefe yaklaşır |
| DecomNet | L1 çapraz düşük | .001 | Normal yansımayla düşük aydınlatmayı birleştirir |
| DecomNet | L1 çapraz normal | .001 | Düşük yansımayla normal aydınlatmayı birleştirir |
| DecomNet | Retinex smooth düşük | .1 | Kenar duyarlı aydınlatma düzgünlüğü |
| DecomNet | Retinex smooth normal | .1 | Normal aydınlatma düzgünlüğü |
| DecomNet | L1 yansıma tutarlılığı | .01 | İki yansıma haritasını birbirine yaklaştırır |
| RGB | Charbonnier | 1 | Tapetum temel görüntüsünün piksel farkı |
| RGB | SSIM | .35 | Temel görüntünün yapısal benzerliği |
| RGB | Chroma | .12 | Renk oranlarını korur |
| Spatial | Luminance Charbonnier | 1 | Temel görüntünün parlaklık farkı |
| Spatial | Luminance SSIM | .35 | Parlaklık yapısını korur |
| Spatial | Illumination smoothness | .06 | Aydınlatma haritasının kenar duyarlı düzgünlüğü |
| Refinement | Charbonnier | 1 | Son görüntünün piksel farkı |
| Refinement | SSIM | .35 | Son görüntünün yapısal benzerliği |

Adam, tek optimizer, varsayılan LR 0.0001, gradyan normu sınırı 1.0. Ortak başlangıç varsayılanları 100 epoch, batch 16, crop 96, seed 42. Parametreler Colab'da değiştirilebilir. GAN veya adversarial discriminator yoktur; LPIPS burada test metriğidir, eğitim kaybı değildir.

## Kayıt ve eğitim/test

- [workflow.py](workflow.py): ortak eğitim ve bağımsız test, eşleşmiş Train/validation bölümleri, SHA256 doğrulaması, best.pt/last.pt (model ve optimizer), protokol, history ve complete.json.
- [colab_ui.py](colab_ui.py): ortak Start değerleri, Test/Result, yeniden başlatma/üzerine yazma, Drive seçimi, metrik seçimleri, eğitim ve test için ayrı PNG checkbox'ları.
- Result ağırlıkları `models/RetinexTapetum/<dataset>/checkpoints`, değerlendirme `results/RetinexTapetum/<dataset>`; Test modunda tarihli düzenlenebilir deneme kökü.
- Eğitimde sabit validation örneğinin ara haritaları `TrainingVisuals/epoch-xxxx` altında ve Colab'da görüntülenir. Testte seçilirse her görüntünün tüm ara haritaları PNG olarak kaydedilir; kapalıysa yalnız giriş, hedef (varsa) ve son görüntü. Eğitim checkpoint'ten devam eder, PNG'lerden değil.
- [evaluate_metrics.py](evaluate_metrics.py) diğer modellerle aynı doğrulanmış 8-bit RGB değerlendirme motorudur. Karşılaştırmanın ana hedefi RetinexNet; yeni modelin gerçek GPU eğitimi ve ortak karşılaştırma paneline eklenmesi henüz doğrulanmadı.


Varsayılan ortak özellik genişliği 64: 312.503 eğitilebilir parametre; 32 için 234.043, 128 için 614.575. Ayrıştırma genişliği sabit 64, RGB giriş/çıkışları üç kanaldır.
