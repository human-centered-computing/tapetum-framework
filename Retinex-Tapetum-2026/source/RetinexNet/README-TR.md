# RetinexNet — özgün tek kanallı referans

Colab 4.1 çalıştırıcısı [Wei ve diğerlerinin](https://github.com/weichen582/RetinexNet) özgün TensorFlow grafiğini, sabit 45cf011c3b3f0542cee3b44e76e22eb3638c8e7a sürümündeki `Retinex-3C/workflow.py` üzerinden 1C olarak kullanır. Mimari ve iki aşamalı eğitim korunur. [Makale](https://arxiv.org/abs/1808.04560) 4.1: batch 16, crop 96; her ağda 100 epoch, ilk 20 epoch 0,001, sonrası 0,0001 yazar kodundan. Makalede ayrıca söz edilen uçtan uca ince ayar bu çalıştırıcıda uygulanmaz.

Changed by Murat Delen: `colab_41.py` elle deney adı yerine sabit model/dataset kayıt yolu, açık üzerine yazma ve tarihli yedekleme seçenekleri, tamamlanan gerçek protokolden hiperparametre kaydı ekler. Yeni çalışma tamamlanmadan mevcut kayıt değiştirilmez. Modelin yazar ağırlıkları ile bizim eğittiğimiz sonuçlar karıştırılmaz. Hiperparametre araması ve aramanın en iyi checkpoint'i ayrı süreçtir; bu çalıştırıcı arama yapmaz.

Modeller: `models/5/RetinexNet/<dataset>/checkpoints/latest/RetinexNet-1C`; kendi sonuçlarımız: `Result/RetinexNet/<dataset>/RetinexNet-1C`.
