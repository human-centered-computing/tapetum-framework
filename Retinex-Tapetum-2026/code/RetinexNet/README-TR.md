# RetinexNet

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
