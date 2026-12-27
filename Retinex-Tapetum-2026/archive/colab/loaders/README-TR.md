# Colab deney başlatıcıları (5.1–5.3)

`manifest.json` güncel araştırma defterindeki değiştirilecek özgün hücre kimliklerini gösterir. Kodlar sabit [45cf011c3b3f0542cee3b44e76e22eb3638c8e7a](https://github.com/human-centered-computing/tapetum-framework/tree/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source) GitHub sürümünden çekilir ve SHA256 özeti doğrulanır. Form seçenekleri ve eski deney yolları korunur.

5.1.1–3: 1C, 3C ve mevcut sonuç karşılaştırması. 5.2.1: özgün tarihsel artık iyileştirme akışı. 5.2.2: seçilebilir Wiener/yüksek frekans iyileştirme. 5.3.1–3: RGB, uzamsal, RGB+uzamsal Tapetum, ortak sabit DecomNet ve Wiener ağı; 5.3.4: yalnız kayıtlı dört model sonucunu karşılaştırır.

5.3 yeni varsayılan deney adı `5.3-tapetum-swap-v2`, öğrenme oranı 0.0001'dir; eski v1 adı reddedilir. Yeni kayıt yolu `models/5/<model>/<dataset>/checkpoints/<experiment>`; önceki sabit ağırlıklar, referans sonuçlar ve R/L önbelleği eski konumlarından okunur. Üç test aynı sonuç kökündeki kendi alt klasörüne kaydedilir.

5.1 mevcut TensorFlow cihaz-metadata uyumluluk kodunu korur. 5.2.1, eski tam yürütülebilir kodu aynen çekerek on özgün form değerini geçirir. Bu tarihsel deneyin önceki 1C/3C image-I/O araştırma kaynaklarına (9440565e) ve eski ağırlık/test çıktılarına bağımlılığı korunmuştur; eksik kaynak varsa hata verir. Temiz Colab ortamında bu tarihsel bağımlılık henüz çözülmemiştir.

Dokuz hücrenin Python sözdizimi, gerçek defterle form parametrelerinin aynı olması (yalnız 5.3 v2 ad ve öğrenme oranı farklı), dört 5.3 hücresinde yerel kaynak baytlarının SHA256 doğrulaması ve geçici dizinde sahte-process komut yönlendirme testleri başarılıdır. Canlı Colab değiştirilmedi; gerçek GPU eğitimi, test veya yeni ölçüm yapılmadı.
