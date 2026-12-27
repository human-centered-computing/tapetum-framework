# Retinex-3C

RetinexNet'in üç kanallı aydınlatma sürümüdür; yansıma RGB kalır. [Özgün yazar model.py kaynağı](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py) (MIT), Git blob ad784fbd80cc1eea6cd36fe6ced4944c77fd4af0. LICENSE korunur. [Daha önce çalıştırılan kaynak](https://github.com/human-centered-computing/tapetum-framework/blob/f6c3ee9ddd10073a7131680d0f4531f91515c967/Retinex-Tapetum-2026/source/Tests/6-RetinexNet-Full/workflow.py), SHA-256 d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890.

`upstream_model.py` birebir özgün kaynaktır. `model.py` gerçek yedi dönüşümü, her değişiklik için START, Title, Description, yorumlanmış eski satır, yeni kod ve END ile gösterir.

| Fonksiyon/blok | Eski | Yeni | Gerekçe |
|---|---|---|---|
| DecomNet projeksiyonu | 4 kanal | 6 kanal | 3 yansıma + 3 aydınlatma |
| DecomNet L dilimi | 3:4 | 3:6 | RGB aydınlatmayı koruma |
| RelightNet son konvolüsyon | 1 kanal | 3 kanal | Kanal bazlı aydınlatma |
| lowlight_enhance, düşük ışık L | Tek kanalı 3 kez birleştir | I_low | Zaten RGB |
| lowlight_enhance, normal L | Tek kanalı 3 kez birleştir | I_high | Zaten RGB |
| lowlight_enhance, iyileştirilmiş L | Tek kanalı 3 kez birleştir | I_delta | Zaten RGB |
| gradient | Tek kanallı conv2d | Çoğaltılmış çekirdek + depthwise_conv2d | Her kanalda aynı özgün uzamsal gradyan |

`workflow.py` gerçek eğitim/test kodudur; 9–23 kaynak doğrulama, 24–46 dönüşümler, 47–56 grafik oluşturma, 94–138 eğitim, 155–192 test, 204–280 karşılaştırma. Dosya baytları, veri bölmesi, kayıp katsayıları, optimizer ve checkpoint biçimi aynıdır. Yorumlu modelin AST'si gerçek 3C dönüşümüyle aynıdır. Colab sabit commit'ten kaynak çekip SHA doğrular; eski ağırlık/sonuçlar korunur. Kaynak taşınması yeni eğitim değildir.

Doğrulama: bu klasörde `RETINEX_UPSTREAM_SOURCE="$PWD/upstream_model.py" python -m unittest test_workflow`.

## Bağımsız Colab arayüzü (5.1.1)
RetinexNet-3C özgün RetinexNet ile aynı 100+100 epoch, batch 16, crop 96 ve yazarın öğrenme hızı takvimini kullanır. `colab_train.py`, `colab_ui.py`, `colab_test.py` bağımsızdır; arayüz referansı 4a6c48def0338c1d297a3fb5038972682bb1cadb sürümündeki özgün RetinexNet panelidir. Kanal sayısı, model kimliği, kayıt yolu ve RGB aydınlatmanın korunması farklıdır. Checkpoint: `models/RetinexNet-3C/<dataset>/checkpoints/{Decom,Relight,Resume}`. Test: `Result/RetinexNet-3C/<dataset>/`. Çapraz veri seti testleri ayrı tutulur. Eğitime devam etme, üzerine yazma, yedekleme ve referanslı/referanssız metrik seçimi desteklenir. Özgün RetinexNet ağırlıkları ayrıdır.

Eğitim ve bağımsız test artık güncel code/RetinexNet-3C/workflow.py ile code/RetinexNet/model.py dosyalarını doğrular; eski model kaynaklarını yeniden indirmez. Model grafı ve checkpoint protokolü değişmedi.

<!-- TRAINING-LOSS-STANDARD -->
## Eğitim kayıpları ve optimizasyon

DecomNet ilk yedi terimi, RelightNet son iki terimi kullanır. 3C sürümünde aynı katsayılar korunur, aydınlatma ve aydınlatma gradyanı üç kanallıdır; değişiklikler [workflow.py](workflow.py#L24-L41) içinde. Adam, ayrı aşamalarda ilk 20 epoch 0.001, sonra 0.0001 (varsayılan başlangıç LR). GAN/discriminator yoktur.

| Kayıp / fonksiyon | Katsayı | Görev | Kaynak |
|---|---:|---|---|
| recon_loss_low | 1.0 | Düşük ışık görüntüsünü R × L ile yeniden oluşturur. | [`model.py`:76](../RetinexNet/model.py#L76) |
| recon_loss_high | 1.0 | Normal ışık görüntüsünü yeniden oluşturur. | [`model.py`:77](../RetinexNet/model.py#L77) |
| recon_loss_mutal_low | 0.001 | Normal yansımayı düşük aydınlatma ile eşleştirir. | [`model.py`:78](../RetinexNet/model.py#L78) |
| recon_loss_mutal_high | 0.001 | Düşük yansımayı normal aydınlatma ile eşleştirir. | [`model.py`:79](../RetinexNet/model.py#L79) |
| equal_R_loss | 0.01 | Aynı sahnenin iki yansımasını birbirine yaklaştırır. | [`model.py`:80](../RetinexNet/model.py#L80) |
| Ismooth_loss_low | 0.1 | Düşük aydınlatmanın kenar duyarlı düzgünlüğü. | [`model.py`:83](../RetinexNet/model.py#L83) |
| Ismooth_loss_high | 0.1 | Normal aydınlatmanın kenar duyarlı düzgünlüğü. | [`model.py`:84](../RetinexNet/model.py#L84) |
| relight_loss | 1.0 | İyileştirilmiş RGB görüntüsünü Normal hedefe yaklaştırır. | [`model.py`:81](../RetinexNet/model.py#L81) |
| Ismooth_loss_delta | 3.0 | Güncellenmiş aydınlatmayı kenar duyarlı düzenler. | [`model.py`:85](../RetinexNet/model.py#L85) |

Toplam kayıplar: [`model.py`:87](../RetinexNet/model.py#L87).
