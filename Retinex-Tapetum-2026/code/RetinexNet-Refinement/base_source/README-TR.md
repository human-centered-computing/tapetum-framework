# RetinexNet

## Bağımsız eğitim ve değerlendirme

Özgün RetinexNet mimarisi, tek kanallı aydınlatma, kayıp fonksiyonları, optimizer ve yazarın üç kaynak dosyası değiştirilmemiştir. Bu düzenleme yalnızca Colab 4.1 ile aynı bilimsel karşılaştırma protokolünün bağımsız pakete taşınmasıdır. Tek başına bu klasörü kopyalayın; komşu model klasörlerinde kaynak kod gerekmez.

| Dosya | Kaynak / paketleme değişikliği |
|---|---|
| `model.py`, `main.py`, `utils.py` | [Özgün RetinexNet, sabit sürüm](https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5); baytlar birebir korunmuştur; MIT lisansı yerindedir. |
| `protocol_workflow.py` | [Doğrulanmış proje iş akışı](https://github.com/human-centered-computing/tapetum-framework/blob/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source/Retinex-3C/workflow.py), SHA-256 `d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890`. Birebir kopya; bağımsız girişler yalnızca 1 kanal ve yerelde doğrulanmış yazar modeli ile veri/eğitim/gürültü yardımcılarını kullanır. Tarihsel indirme fonksiyonu çağrılmaz. |
| `evaluate.py` | [Ortak değerlendirme kodu](https://github.com/human-centered-computing/tapetum-framework/blob/c7cdef4a1ab0e470a675980b31d868dcb7a24aa6/Retinex-Tapetum-2026/source/Model-Evaluation/evaluate.py), SHA-256 `9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023`. Metrik kodu birebir yerel kopyadır. |
| `standalone_train.py` | `train_one` / `main`: açık veri ve hedef yolu, tek kanallı eğitim, yerel kaynak SHA doğrulaması; aynı eğitim döngüsü, LR takvimi, seed, optimizer ve protokol kimliği. |
| `standalone_test.py` | `run` / `main`: bağımsız test, yerel kaynak ve uyumlu checkpoint kanıtı; ortak metrikler/çıktı standardı aynı. `local_checkpoint` taşınan checkpoint'in yerel adını metadata değiştirmeden çözer. |
| `requirements*.txt`, `test_standalone.py` | Taşınabilir ortam ve çevrimdışı tekrarlanabilirlik kontrolleri. |

Python 3.10 ya da 3.11 sanal ortamında:

```bash
python -m pip install -r requirements.txt
# İsteğe bağlı LPIPS / NIQE / BRISQUE / PI metrikleri:
python -m pip install -r requirements-metrics.txt
```

Eğitim veri seti `Train/Low`, `Train/Normal`, `Test/Low`, `Test/Normal` dizinlerine ve eşleşen dosya adlarına sahip olmalıdır. Bu klasörde:

```bash
python standalone_train.py --dataset /veri/dataset --model-root ./models/RetinexNet/checkpoints
python standalone_test.py --dataset /veri/dataset --weights ./models/RetinexNet/checkpoints --output ./results/RetinexNet --paired --metrics psnr ssim lpips niqe brisque pi loe reflectance-noise illumination-noise relit-noise enhanced-noise performance visual
```

Varsayılan: sırasıyla DecomNet 100 ve RelightNet 100 epoch, batch 16, crop 96, seed 42, her aşamada ilk 20 epoch 0.001 LR, sonra 0.0001. `--resume` tamamen aynı eğitim protokolü gerektirir; yeni eğitim mevcut hedefin üzerine yazmaz. Aynı doğrulanmış Colab 4.1 protokolünün `complete.json`, `Decom/`, `Relight/` içeren tamamlanmış checkpoint klasörü doğrudan bağımsız testte kullanılabilir; yeniden eğitim gerekmez. Eşlenmemiş testte `--paired` kullanılmaz, referanssız metrikler seçilir. Sonuç hedefi yeni bir klasör olmalıdır. Standart kütüphaneler ve isteğe bağlı metrik model ağırlıkları kurulum/indirme gerektirebilir; kaynak kod yereldir.

Doğrulama: `python -m unittest -v test_standalone`. Küçük gerçek TensorFlow eğitim/test kontrolü TensorFlow ve legacy Keras kuruluysa çalışır.

<!-- TRAINING-LOSS-STANDARD -->
## Eğitim kayıpları ve optimizasyon

DecomNet ilk yedi terimi, RelightNet son iki terimi kullanır. Özgün modelin tek kanallı aydınlatması korunur. Adam, ayrı aşamalarda ilk 20 epoch 0.001, sonra 0.0001 (varsayılan başlangıç LR). GAN/discriminator yoktur.

| Kayıp / fonksiyon | Katsayı | Görev | Kaynak |
|---|---:|---|---|
| recon_loss_low | 1.0 | Düşük ışık görüntüsünü R × L ile yeniden oluşturur. | [`model.py`:76](model.py#L76) |
| recon_loss_high | 1.0 | Normal ışık görüntüsünü yeniden oluşturur. | [`model.py`:77](model.py#L77) |
| recon_loss_mutal_low | 0.001 | Normal yansımayı düşük aydınlatma ile eşleştirir. | [`model.py`:78](model.py#L78) |
| recon_loss_mutal_high | 0.001 | Düşük yansımayı normal aydınlatma ile eşleştirir. | [`model.py`:79](model.py#L79) |
| equal_R_loss | 0.01 | Aynı sahnenin iki yansımasını birbirine yaklaştırır. | [`model.py`:80](model.py#L80) |
| Ismooth_loss_low | 0.1 | Düşük aydınlatmanın kenar duyarlı düzgünlüğü. | [`model.py`:83](model.py#L83) |
| Ismooth_loss_high | 0.1 | Normal aydınlatmanın kenar duyarlı düzgünlüğü. | [`model.py`:84](model.py#L84) |
| relight_loss | 1.0 | İyileştirilmiş RGB görüntüsünü Normal hedefe yaklaştırır. | [`model.py`:81](model.py#L81) |
| Ismooth_loss_delta | 3.0 | Güncellenmiş aydınlatmayı kenar duyarlı düzenler. | [`model.py`:85](model.py#L85) |

Toplam kayıplar: [`model.py`:87](model.py#L87).
