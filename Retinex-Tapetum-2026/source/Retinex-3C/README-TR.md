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
