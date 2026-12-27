# Retinex-Refinement

[Özgün RetinexNet](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py) artık iyileştirme ağı içermez. Bu bağımsız ek deney önceki Retinex-Tapetum `source/model.py` içindeki ColorRefinement ağını ve eski Colab 5.2.1 akışını kullanır.

`colab_workflow.py`: önceki formun çalıştırılan gövdesi, baytları korunarak ayrıldı (SHA-256 3ebb9fbc6032936d59ee3cb6e44a8699fa50fc1eb31d3a59616338a00440fa48). `colab_workflow_annotated.py`: aynı mantık, START/END, Title ve Description ile belgelenir. `refinement.py`, `workflow.py` ve `test_refinement.py`: bağımsız tarihsel kaynak ve test.

| Konum | Değişiklik / gerekçe |
|---|---|
| 5–18 | İşaretli tek kanallı yüksek frekans |
| 19–98 | Önceki residual head ve ±0.08 sınırı korunur |
| 105–136 | 13 girişten 4'e: RGB birleştirme + yüksek frekans; Tapetum ve uzamsal girdi yok |
| 190–221 | Eş görüntüler ve kayıtlı HF doğrulaması |
| 239–289 | Yalnız artık ağ eğitimi ve ayrı test; hedef Low |
| 290 ve sonrası | Eş görüntülerde PSNR/SSIM/LPIPS ve görselleştirme |
| 383–426 | Sabit DecomNet eğitim çıktısı ve kayıt kopyasının doğrulanması |

Yorumlu kaynakta eski 13 kanallı giriş ve birleştirme satırları START/END arasında, yeni kodla birlikte gösterilmiştir. Özgün RetinexNet'te artık ağ olmadığı için tüm ek blok yeni olarak belirtilir. Colab formu, seçili ayarları GitHub'dan çekilen koda aktarır. Eski Low hedefi Normal ışık enhancement ile karıştırılmaz; eski kayıt yolları ve ağırlıkları değişmez.
