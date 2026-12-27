# Retinex-3C-Refinement

Sabit [RetinexNet-3C](../Retinex-3C/workflow.py) enhancement çıktısına eklenen Wiener rehberli RGB artık ağ. [Özgün yazar modeli](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py) ve [daha önce çalıştırılan 046ef6b kodu](https://github.com/human-centered-computing/tapetum-framework/tree/046ef6b1d94f39b7ea3537f1614b78d5afb9d3d8/Retinex-Tapetum-2026/source/Tests/5-RetinexNet-3C-Detail) referanstır.
- wiener_workflow.py: SHA-256 218cb52bc2105d1bd88059689414f2f34ae48207f2f2e01d7f657a72e66014a9
- wiener_residual.py: SHA-256 9365cbd6fe72919b06a8a0b4b1922452742fc6257ee84dbd44423c8448d9090d

| Dosya / konum | Ek ve gerekçe |
|---|---|
| wiener_residual.py 7–9 | Seçilebilir girişler, üç mod ve RGB luminance ağırlıkları |
| 17–37 | Ortak düz bölge proxy, kanal bazlı Wiener; gerçek gürültü iddiası yok |
| 38–51 | R×L veya temizlenmiş R×L işaretli yüksek frekansı |
| 53–65 | Yeni RGB artık ağ, 0.08 tanh sınırı ve [0,1] kırpma |
| wiener_workflow.py 13–20, 40–67 | Charbonnier/SSIM; mevcut 3C ağırlığı doğrulanıp dondurulur |
| 73–101 | Seçilmeyen girişler sıfır; 22 toplam kanal: 18 yardımcı, 3 temel, 1 yapı. Low+yapı 7 etkin kanal |
| 102–147 | Yalnız artık ağ, Train ve ayrı doğrulama, Normal hedef |
| 153–254 | Test metrikleri, görüntü kayıtları ve eşleşen temel karşılaştırma |

Yorumlu dosyalarda START, Title, Description ve END kullanılır. Özgün RetinexNet'te artık ağ yoktur; hayali eski kod yazılmaz. Yorumlu kaynakların AST'si çalıştırılan kodla eşdeğerdir. Önceki kaynak SHA değerleri, ağırlıklar, deney ve kayıt yolları aynen korunur. Colab sabit GitHub commit'inden doğrulama yaparak çeker.
