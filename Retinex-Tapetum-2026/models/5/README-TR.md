# Checkpoint klasör yapısı

Dört veri kümesi: LOL-v1, LOL-v2/Real_captured, LOL-v2/Synthetic ve UHD-LL down4. Sekiz karşılaştırma modeli ve altı deneysel varyant aynı düzeni kullanır: `models/5/<model>/<dataset>/checkpoints/<deney>/`. Yayımlanan ağırlıklar ve özel deney kayıtları ayrılır. Varsa Decom, Relight, Refinement ve Resume alt klasörleri korunur. Kaynak commit’i, ağırlık özetleri, veri bölmesi, ayarlar ve tamamlanma kanıtı kaydedilir. Eski veya yarım koşuların üzerine yazılmaz. GitHub'da yalnızca klasör yapısı ve dokümantasyon yer alır; ağırlıklar Drive'da tutulur.
