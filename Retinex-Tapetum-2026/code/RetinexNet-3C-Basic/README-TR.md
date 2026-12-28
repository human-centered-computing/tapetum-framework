# RetinexNet-3C-Basic

Güncel model adı: `RetinexNet-3C-Basic`. Refinement kapalı (Base-only). Eğitim / test: `standard_panel.py`; normal eğitim devam eder, reset tarihli yedekle baştan başlar. Aşağıdaki eski deney notları tarihsel bağlamdır.

# RetinexNet-3C

RetinexNet-3C, [özgün RetinexNet](https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5) modelinin tek kanallı aydınlatmasının RGB'ye dönüştürülmesiyle geliştirilmiştir. RetinexNet'in MIT lisansı korunur. Yansıma, kayıp katsayıları, Adam ve iki aşamalı eğitim aynıdır.

## RetinexNet'e göre değişiklikler

Yedi değişiklik [model.py](model.py) içinde, START/END ve eski satırlarla işaretlenmiştir.

| Fonksiyon/blok | Eski | Yeni | Gerekçe |
|---|---|---|---|
| [DecomNet projeksiyonu](model.py#L23) | 4 kanal | 6 kanal | 3 yansıma + 3 aydınlatma |
| [DecomNet L dilimi](model.py#L31) | 3:4 | 3:6 | RGB aydınlatmayı koruma |
| [RelightNet son konvolüsyon](model.py#L59) | 1 kanal | 3 kanal | Kanal bazlı aydınlatma |
| [lowlight_enhance, düşük ışık L](model.py#L81) | Tek kanalı 3 kez birleştir | I_low | Zaten RGB |
| [lowlight_enhance, normal L](model.py#L87) | Tek kanalı 3 kez birleştir | I_high | Zaten RGB |
| [lowlight_enhance, iyileştirilmiş L](model.py#L93) | Tek kanalı 3 kez birleştir | I_delta | Zaten RGB |
| [gradient](model.py#L144) | Tek kanallı conv2d | Çoğaltılmış çekirdek + depthwise_conv2d | Her kanalda aynı özgün uzamsal gradyan |

## Bağımsız çalıştırma

Sadece bu klasör, veri seti ve Python ortamı yeterlidir. Model doğrudan `model.py` dosyasından yüklenir; harici model kaynak kodu alınmaz. `utils.py` özgün RetinexNet'in aynen alınmış yardımcı dosyasıdır. `evaluate.py` ortak proje metriklerinin sabit revizyonudur (c7cdef4a1ab0e470a675980b31d868dcb7a24aa6; SHA-256 9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023). `model.py` içindeki tek ek teknik düzenleme TensorFlow compat.v1 importudur. `standalone_train.py` ve `standalone_test.py` yeni yerel giriş dosyalarıdır; mimari veya eğitim kayıplarını değiştirmez. Colab için önceki sabit iş akışı ve ağırlıklar korunur.

Veri düzeni: `Train/Low`, `Train/Normal`, `Test/Low`, `Test/Normal`; eşlenik isimler. Varsayılan 100+100 epoch, batch 16, crop 96, seed 42, Adam LR 0.001 (20. epoch sonrasında 0.0001). Mevcut tamamlanmış 3C checkpoint'i de bağımsız testte kullanılabilir. Referanssız testte `--paired` verilmez; PSNR/SSIM/LPIPS hesaplanmaz. Standart metrik paketlerinin algısal ağ ağırlıkları ilk kullanışta indirilebilir; bunlar RetinexNet-3C model kodu değildir.

```bash
python -m pip install -r requirements-metrics.txt
python standalone_train.py --dataset /path/RetinexNet-Dataset --model-root ./models
python standalone_test.py --dataset /path/RetinexNet-Dataset --weights ./models/RetinexNet-3C --output ./results/RetinexNet-Dataset --paired --metrics psnr ssim lpips niqe brisque pi loe reflectance-noise illumination-noise relit-noise enhanced-noise performance visual
```

<!-- TRAINING-LOSS-STANDARD -->
## Eğitim kayıpları ve optimizasyon

DecomNet ilk yedi terimi, RelightNet son iki terimi kullanır. 3C sürümünde aynı katsayılar korunur, aydınlatma ve aydınlatma gradyanı üç kanallıdır; değişiklikler [workflow.py](workflow.py#L24-L41) içinde. Adam, ayrı aşamalarda ilk 20 epoch 0.001, sonra 0.0001 (varsayılan başlangıç LR). GAN/discriminator yoktur.

| Kayıp / fonksiyon | Katsayı | Görev | Kaynak |
|---|---:|---|---|
| recon_loss_low | 1.0 | Düşük ışık görüntüsünü R × L ile yeniden oluşturur. | [model.py](model.py) |
| recon_loss_high | 1.0 | Normal ışık görüntüsünü yeniden oluşturur. | [model.py](model.py) |
| recon_loss_mutal_low | 0.001 | Normal yansımayı düşük aydınlatma ile eşleştirir. | [model.py](model.py) |
| recon_loss_mutal_high | 0.001 | Düşük yansımayı normal aydınlatma ile eşleştirir. | [model.py](model.py) |
| equal_R_loss | 0.01 | Aynı sahnenin iki yansımasını birbirine yaklaştırır. | [model.py](model.py) |
| Ismooth_loss_low | 0.1 | Düşük aydınlatmanın kenar duyarlı düzgünlüğü. | [model.py](model.py) |
| Ismooth_loss_high | 0.1 | Normal aydınlatmanın kenar duyarlı düzgünlüğü. | [model.py](model.py) |
| relight_loss | 1.0 | İyileştirilmiş RGB görüntüsünü Normal hedefe yaklaştırır. | [model.py](model.py) |
| Ismooth_loss_delta | 3.0 | Güncellenmiş aydınlatmayı kenar duyarlı düzenler. | [model.py](model.py) |

Toplam kayıplar: [model.py](model.py).
