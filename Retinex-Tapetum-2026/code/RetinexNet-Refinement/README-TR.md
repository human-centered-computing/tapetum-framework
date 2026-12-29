# RetinexNet-Refinement

Güncel model adı: `RetinexNet-Refinement`. Refinement içeren model. Eğitim / test: `standard_panel.py`; normal eğitim devam eder, reset tarihli yedekle baştan başlar. Aşağıdaki eski deney notları tarihsel bağlamdır.

# RetinexNet-Refinement

<!-- TRAINING-LOSS-STANDARD -->
## Eğitim kayıpları ve düzeltme

Taban DecomNet/RelightNet dondurulur; Adam (varsayılan LR 0.001) yalnız Wiener rehberli RGB artık ağını eğitir. Son görüntü = base + ±0.08 sınırındaki öğrenilen artık, [0,1] kırpılır. Wiener filtre eğitilebilir ağ veya kayıp değildir. GAN/discriminator yoktur.

| Kayıp / fonksiyon | Katsayı | Görev | Kaynak |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Piksel farkını dayanıklı L1 benzeri kayıpla azaltır. | [`losses.py`:29](../RetinexNet-3C-Refinement-Tapetum/Common/Reference/losses.py#L29) |
| ssim_loss | 0.35 | Yapısal benzerlik kaybı, 1 − SSIM. | [`losses.py`:46](../RetinexNet-3C-Refinement-Tapetum/Common/Reference/losses.py#L46) |

Kayıp birleşimi: [`wiener_workflow.py`:17](../RetinexNet-3C-Refinement/wiener_workflow.py#L17).

## Taşınabilir bağımsız komut satırı (yeni)

Yalnız bu model klasörünü, veri setini ve varsa uyumlu sabit checkpoint klasörünü kopyalayın. Başka model projesinin kaynak kodu veya çalışma anında internetten model kodu indirme gerekmez. Normal Python bağımlılıkları requirements.txt dosyasındadır; isteğe bağlı LPIPS/NIQE/BRISQUE/PI metrik ağırlıkları çevrimdışı test için önceden alınmalıdır.

```bash
python standalone.py verify-source
python standalone.py train-base --dataset /data/paired --output /work/base
python standalone.py train --dataset /data/paired --frozen /work/base/RetinexNet-1C --output /work/refinement
python standalone.py test --dataset /data/paired --frozen /work/base/RetinexNet-1C --weights /work/refinement --output /work/result --paired --metrics psnr ssim loe visual
```

train-base yalnız uyumlu sabit ağırlık yoksa açıkça çalıştırılır, otomatik değildir. Refinement yalnız residual ağı eğitir; sabit RetinexNet ağırlıklarını değiştirmez. Temel eğitim varsayılanı 100+100 epoch, batch 16, crop 96; residual 100 epoch, batch 16, crop 96, sabit Adam LR .001, Low+Wiener, Charbonnier 1.0 ve SSIM .35. Testte checkpoint protokolü, tüm ağırlık SHA256 ve kaynak SHA doğrulanır; yalnız sabit ağırlığın mutlak dosya konumu değişebilir. Taşınmış eski checkpoint'e eğitim otomatik devam etmez; aynı protokol/yol veya yeni eğitim gerekir. Gerçek GPU eğitimi doğrulanmadı; yerel CPU residual ileri geçişi başarılı.

Kaynak: `_portable/manifest.json` kopyalanan bütün dosyaların tam SHA256 özetini içerir. Temel workflow, losses/config [45cf011](https://github.com/human-centered-computing/tapetum-framework/tree/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source), özgün RetinexNet [fdc15eb](https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5) MIT (lisans dahil), değerlendirici [c7cdef4](https://github.com/human-centered-computing/tapetum-framework/tree/c7cdef4a1ab0e470a675980b31d868dcb7a24aa6/Retinex-Tapetum-2026/source/Model-Evaluation). Wiener workflow/residual dosyaları mevcut proje kaynaklarının birebir kopyası; 1C için önceki Colab'daki aynı kesin dönüşüm uygulanır. Mevcut Colab akışına dokunulmadı.

### Tekrarlanabilir kabul testi

27 Aralık 2026: ayrı klasörde gerçek CPU temel eğitim (her aşama 1 epoch), residual eğitim (1 epoch), küçük sentetik veri setinde referanslı/referanssız test, doğru metrik kapatma ve farklı konuma taşınmış sabit ağırlık SHA doğrulaması başarılıdır. Gereksinimlerden sonra `python smoke_standalone.py` ile tekrarlanabilir. TensorFlow 2.16.2, tf-keras 2.16, PyTorch 2.2.2, NumPy 1.26.4; proje verisi, GPU kalite sonucu, isteğe bağlı metrik ağırlıkları veya harici model kaynağı test edilmedi.


**Güncel karşılaştırma (shared-refinement-64-v1):** Dört modelde ortak 13→64→64→3 Refinement, aynı Wiener rehberi ve 13 giriş sırası (Low/Base/R/L/HF), LeakyReLU, 44.675 parametre, lineer artık, Adam .001 ilk 20 epoch, sonra .0001; 100 epoch, 1/1/1 Charbonnier/SSIM/kenar duyarlı gürültü. Eski 32 veya farklı girişli sonuçlar tarihsel; yeni karşılaştırmaya alınmaz.
