# RetinexNet-3C

Güncel model adı: `RetinexNet-3C`. Refinement içeren model. Eğitim / test: `standard_panel.py`; normal eğitim devam eder, reset tarihli yedekle baştan başlar. Aşağıdaki eski deney notları tarihsel bağlamdır.

# Retinex-3C-Refinement

Sabit [RetinexNet-3C](../RetinexNet-3C/workflow.py) enhancement çıktısına eklenen Wiener rehberli RGB artık ağ. [Özgün yazar modeli](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py) ve [daha önce çalıştırılan 046ef6b kodu](https://github.com/human-centered-computing/tapetum-framework/tree/046ef6b1d94f39b7ea3537f1614b78d5afb9d3d8/Retinex-Tapetum-2026/source/Tests/5-RetinexNet-3C-Detail) referanstır.
- wiener_workflow.py: güncel kaynak SHA-256 eee4e7854ffe7d5d09a9dddbaeaf48ca2c5b64bbcd86451908445e6376cb46b1
- wiener_residual.py: SHA-256 9365cbd6fe72919b06a8a0b4b1922452742fc6257ee84dbd44423c8448d9090d

| Dosya / konum | Ek ve gerekçe |
|---|---|
| wiener_residual.py 7–9 | Seçilebilir girişler, üç mod ve RGB luminance ağırlıkları |
| 17–37 | Ortak düz bölge proxy, kanal bazlı Wiener; gerçek gürültü iddiası yok |
| 38–51 | R×L veya temizlenmiş R×L işaretli yüksek frekansı |
| 53–65 | Yeni RGB artık ağ, 0.08 tanh sınırı ve [0,1] kırpma |
| wiener_workflow.py 13–20, 40–67 | Charbonnier/SSIM; mevcut 3C ağırlığı doğrulanıp dondurulur |
| 73–101 | Seçilmeyen girişler sıfır; 22 toplam kanal: 18 yardımcı, 3 temel, 1 yapı. Low+yapı 7 etkin kanal |
| 102–147 | Yalnız artık ağ, Train ve ayrı doğrulama, Normal hedef |
| 153–254 | Test metrikleri, görüntü kayıtları ve eşleşen temel karşılaştırma |

Yorumlu dosyalarda START, Title, Description ve END kullanılır. Özgün RetinexNet'te artık ağ yoktur; hayali eski kod yazılmaz. Yorumlu kaynakların AST'si çalıştırılan kodla eşdeğerdir. Önceki kaynak SHA değerleri, ağırlıklar, deney ve kayıt yolları aynen korunur. Colab sabit GitHub commit'inden doğrulama yaparak çeker.

## Bağımsız standart kontroller

`colab_ui.py` eğitim ve test bölümlerini bağımsız sunar; `colab_runner.py` güncel standart kaynakları SHA256 ile doğrular ve RetinexNet-3C ağırlıklarını değiştirmeden yalnız residual ağı eğitir. Kayıtlar `models/RetinexNet-3C-Refinement/<dataset>/checkpoints` ve `results/RetinexNet-3C-Refinement/<dataset>`; farklı test veri seti için `Cross-Dataset/<test>/trained-on-<train>` kullanılır. Deney ismi yoktur. Uyumlu yarım eğitim sürdürülebilir; tamamlanana kadar eski kayıt korunur ve varsayılan olarak tarihli yedeği alınır. Yeni ortak proje varsayılanları: 100 epoch, batch 16, crop 96. Tarihsel çalışma 120 epoch/crop 48 kullanmıştı. Modele özel sabit Adam LR .001, seed 42, Low+Wiener yapısal girdi, Charbonnier 1.0 ve SSIM .35 korunur. Uyumsuz tarihsel eğitim sessizce sürdürülmez.

Bağımsız değerlendirmede referanslı/referanssız test desteği vardır; referans yoksa PSNR, SSIM ve LPIPS kapalıdır. Aynı 4.1 sabit RGB 8-bit değerlendirme motoru kullanılır. Görüntü başına ve özet CSV, protokol ve SHA256 kayıtları, Hyperparameters.json ve complete.json oluşturulur. Gerçek GPU eğitimi ve gerçek veri seti testi yerel olarak çalıştırılmadı; sözdizimi, yol, metrik seçimi ve eski kayıt koruma testleri sentetik olarak geçmiştir.

## Güncel kaynak ve kayıt standardı

Çalıştırıcı mevcut code/RetinexNet-3C/workflow.py, code/RetinexNet/model.py ve doğrulanmış ortak kayıp kodunu okur; eski kaynak klasörlerini yeniden indirmez. Result modunda başlangıç checkpoint yolu sabittir; Test modunda standart models yolu önerilir ve ilgili models/tests checkpoint yolu düzenlenebilir. Refinement ağırlıkları kendi model klasörüne, temiz değerlendirme results altına; deneme çıktıları tests altına kaydedilir. Temel 3C ağırlıkları değiştirilmez. Yeni kaynak hash’i nedeniyle eski Refinement protokolü sessizce devam ettirilmez.

<!-- TRAINING-LOSS-STANDARD -->
## Eğitim kayıpları ve düzeltme

Taban DecomNet/RelightNet dondurulur; Adam (varsayılan LR 0.001) yalnız Wiener rehberli RGB artık ağını eğitir. Son görüntü = base + ±0.08 sınırındaki öğrenilen artık, [0,1] kırpılır. Wiener filtre eğitilebilir ağ veya kayıp değildir. GAN/discriminator yoktur.

| Kayıp / fonksiyon | Katsayı | Görev | Kaynak |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Piksel farkını dayanıklı L1 benzeri kayıpla azaltır. | [`losses.py`:29](../RetinexNet-3C-Refinement-Tapetum/Common/Reference/losses.py#L29) |
| ssim_loss | 0.35 | Yapısal benzerlik kaybı, 1 − SSIM. | [`losses.py`:46](../RetinexNet-3C-Refinement-Tapetum/Common/Reference/losses.py#L46) |

Kayıp birleşimi: [`wiener_workflow.py`:17](wiener_workflow.py#L17).

## Taşınabilir bağımsız komut satırı (yeni)

Yalnız bu model klasörünü, veri setini ve varsa uyumlu sabit checkpoint klasörünü kopyalayın. Başka model projesinin kaynak kodu veya çalışma anında internetten model kodu indirme gerekmez. Normal Python bağımlılıkları requirements.txt dosyasındadır; isteğe bağlı LPIPS/NIQE/BRISQUE/PI metrik ağırlıkları çevrimdışı test için önceden alınmalıdır.

```bash
python standalone.py verify-source
python standalone.py train-base --dataset /data/paired --output /work/base
python standalone.py train --dataset /data/paired --frozen /work/base/RetinexNet-3C --output /work/refinement
python standalone.py test --dataset /data/paired --frozen /work/base/RetinexNet-3C --weights /work/refinement --output /work/result --paired --metrics psnr ssim loe visual
```

train-base yalnız uyumlu sabit ağırlık yoksa açıkça çalıştırılır, otomatik değildir. Refinement yalnız residual ağı eğitir; sabit RetinexNet ağırlıklarını değiştirmez. Temel eğitim varsayılanı 100+100 epoch, batch 16, crop 96; residual 100 epoch, batch 16, crop 96, sabit Adam LR .001, Low+Wiener, Charbonnier 1.0 ve SSIM .35. Testte checkpoint protokolü, tüm ağırlık SHA256 ve kaynak SHA doğrulanır; yalnız sabit ağırlığın mutlak dosya konumu değişebilir. Taşınmış eski checkpoint'e eğitim otomatik devam etmez; aynı protokol/yol veya yeni eğitim gerekir. Gerçek GPU eğitimi doğrulanmadı; yerel CPU residual ileri geçişi başarılı.

Kaynak: `_portable/manifest.json` kopyalanan bütün dosyaların tam SHA256 özetini içerir. Temel workflow, losses/config [45cf011](https://github.com/human-centered-computing/tapetum-framework/tree/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source), özgün RetinexNet [fdc15eb](https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5) MIT (lisans dahil), değerlendirici [c7cdef4](https://github.com/human-centered-computing/tapetum-framework/tree/c7cdef4a1ab0e470a675980b31d868dcb7a24aa6/Retinex-Tapetum-2026/source/Model-Evaluation). Wiener workflow/residual dosyaları mevcut proje kaynaklarının birebir kopyası; 1C için önceki Colab'daki aynı kesin dönüşüm uygulanır. Mevcut Colab akışına dokunulmadı.

### Tekrarlanabilir kabul testi

27 Aralık 2026: ayrı klasörde gerçek CPU temel eğitim (her aşama 1 epoch), residual eğitim (1 epoch), küçük sentetik veri setinde referanslı/referanssız test, doğru metrik kapatma ve farklı konuma taşınmış sabit ağırlık SHA doğrulaması başarılıdır. Gereksinimlerden sonra `python smoke_standalone.py` ile tekrarlanabilir. TensorFlow 2.16.2, tf-keras 2.16, PyTorch 2.2.2, NumPy 1.26.4; proje verisi, GPU kalite sonucu, isteğe bağlı metrik ağırlıkları veya harici model kaynağı test edilmedi.


**Güncel karşılaştırma (shared-refinement-64-v1):** Dört modelde ortak 13→64→64→3 Refinement, aynı Wiener rehberi ve 13 giriş sırası (Low/Base/R/L/HF), LeakyReLU, 44.675 parametre, lineer artık, Adam .001 ilk 20 epoch, sonra .0001; 100 epoch, 1/1/1 Charbonnier/SSIM/kenar duyarlı gürültü. Eski 32 veya farklı girişli sonuçlar tarihsel; yeni karşılaştırmaya alınmaz.
