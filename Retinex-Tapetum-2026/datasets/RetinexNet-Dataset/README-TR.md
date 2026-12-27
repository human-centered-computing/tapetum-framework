# RetinexNet-Dataset

Wei ve diğerlerinin *Deep Retinex Decomposition for Low-Light Enhancement* (BMVC 2018) makalesinin 3. ve 4.1. bölümlerindeki eğitim/test ayrımının yeniden üretilebilir, yerel birleştirme tarifi. Yeni veri seti sahipliği veya ham görüntü dağıtımı iddiası içermez.

| Kaynak | Eğitim çifti | Test çifti |
|---|---:|---:|
| LOL (gerçek çekim) | 485 | 15 |
| BrighteningTrain (RAISE kaynaklı sentetik) | 1.000 | 0 |
| Toplam | 1.485 | 15 |

Kaynaklar:
- [Makale](https://arxiv.org/abs/1808.04560), [yazarların proje sayfası](https://daooshee.github.io/BMVC2018website/), [özgün kod](https://github.com/weichen582/RetinexNet)
- [LOLdataset.zip](https://drive.google.com/file/d/157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB/view), 347.426.968 bayt, MD5 `b9f64b10fe26b6c7eccf841b1eca8acc`
- [BrighteningTrain.zip](https://drive.google.com/file/d/1G6fi9Kiu7CDnW2Sh7UQ5ikvScRv8Q14F/view), 466.146.101 bayt, MD5 `bec57735e101a5bf6083509988d8d32b`. Gerçek arşivde 1.000 eşleşen düşük/normal ışıklı RGB PNG çifti, 384×384. Makalede 400×600 belirtilir; arşivdeki boyut korunur.
- RAISE kaynağı: [resmî veri seti](https://loki.disi.unitn.it/RAISE/) ve [özgün lisans](https://loki.disi.unitn.it/RAISE/data/RAISE_License.pdf); Duc-Tien Dang-Nguyen ve diğerleri, *RAISE: a raw images dataset for digital image forensics* (MMSys 2015). Ticari olmayan araştırma/eğitim; kopya ve türevlerde telif, lisans koşulları ve kaynak korunmalıdır. LOL görüntülerini yeniden dağıtma izni doğrulanmamıştır.

Kod lisansı, görüntülerin yeniden dağıtım iznini kanıtlamaz. Ham görüntüler, arşivler ve özel Drive bağlantıları Git'e eklenmez; yazarların özgün bağlantılarından edinilir. LOL bağlantısı geçici indirme kotasına takılabilir. Var olan izinli standart LOL-v1 yedeği kullanılabilir, ancak özgün arşivle bayt doğrulaması yapılmış gibi gösterilmez.

```bash
python3 prepare.py --lol LOLdataset.zip --synthetic BrighteningTrain.zip --output "RetinexNet-Dataset"
```

Çıktıda `Train/Low`, `Train/Normal`, `Test/Low`, `Test/Normal` bulunur. Kaynak ön ekleri dosya adlarının çakışmasını önler, sayı ve eşleşmeler, PNG boyutu, SHA-256 ve eğitim/test ayrımı kontrol edilir; görüntü içeriği değişmez. Yerel manifest kaynak izini kaydeder. Var olan çıktıların üzerine yazılmaz; testte sentetik çift kullanılmaz.

[English](README.md)
