# RetinexNet — özgün tek kanallı referans

Colab 4.1 çalıştırıcısı [Wei ve diğerlerinin](https://github.com/weichen582/RetinexNet) özgün TensorFlow grafiğini, sabit 45cf011c3b3f0542cee3b44e76e22eb3638c8e7a sürümündeki `Retinex-3C/workflow.py` üzerinden 1C olarak kullanır. Mimari ve iki aşamalı eğitim korunur. [Makale](https://arxiv.org/abs/1808.04560) 4.1: batch 16, crop 96; her ağda 100 epoch, ilk 20 epoch 0,001, sonrası 0,0001 yazar kodundan. Makalede ayrıca söz edilen uçtan uca ince ayar bu çalıştırıcıda uygulanmaz.

Changed by Murat Delen: `colab_41.py` elle deney adı yerine sabit model/dataset kayıt yolu, açık üzerine yazma ve tarihli yedekleme seçenekleri, tamamlanan gerçek protokolden hiperparametre kaydı ekler. Yeni çalışma tamamlanmadan mevcut kayıt değiştirilmez. Modelin yazar ağırlıkları ile bizim eğittiğimiz sonuçlar karıştırılmaz. Hiperparametre araması ve aramanın en iyi checkpoint'i ayrı süreçtir; bu çalıştırıcı arama yapmaz.

Modeller: `models/RetinexNet/<dataset>/checkpoints`; kendi sonuçlarımız: `Result/RetinexNet/<dataset>`.

## Bağımsız eğitim ve test kontrolleri (4.1)
`colab_ui.py` eğitim ile testi görsel olarak ayırır. Devam et varsayılan açık, yalnız uyumlu tamamlanmamış checkpoint kullanılabilir; kapatılınca yeni hazırlık klasöründe sıfırdan eğitim yapılır. Üzerine yaz ve yedekle ayrı seçimlerdir. Seed 42 bizim tekrarlanabilirlik seçimimizdir, makale/yazar kodu ayarı değildir. `colab_test.py` tamamlanmış 1C ağırlıklarını kullanarak bağımsız test veri setinde yalnız düşük ışık girdisiyle çıkarım yapar. Referanslı veri setinde tüm metrikler; referanssız sette PSNR, SSIM ve LPIPS dışındaki metrikler seçilebilir. Görseller, görüntü bazında ve özet CSV, checkpoint ve kaynak kimliği ile kaydedilir. Kalite metrikleri ortak 8-bit RGB çıktı protokolündedir. Özgün eğitim grafiği ve kayıplar değişmez. `python test_colab_controls.py` kontrol ve devam testlerini çalıştırır; gerçek GPU uçtan uca test ayrıdır.

Aynı veri seti sonuçları doğrudan model/veri seti klasöründedir; çapraz veri seti sonuçları `Result/RetinexNet/Cross-Dataset/<test-dataset>/trained-on-<train-dataset>` altında ayrılır. Checkpoint dosyaları değişmez; ana kayıt yolu sadeleştirildi. Mevcut sonuçlar yalnız testte açıkça üzerine yaz seçilirse değiştirilir.
