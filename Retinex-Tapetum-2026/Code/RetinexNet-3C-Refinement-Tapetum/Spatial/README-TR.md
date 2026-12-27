# Retinex-3C-Refinement-Tapetum-Spatial

Referans: [Retinex-3C-Refinement](../Retinex-3C-Refinement/README-TR.md). Özgün [RetinexNet kaynak commit'i](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py); [5.2 kaynak commit'i](https://github.com/human-centered-computing/tapetum-framework/tree/046ef6b1d94f39b7ea3537f1614b78d5afb9d3d8/Retinex-Tapetum-2026/source/Tests/5-RetinexNet-3C-Detail).

- Eski akış: DecomNet → RelightNet → RGB birleştirme → Wiener artık iyileştirme.
- Yeni akış: sabit 3C DecomNet → Karanlık kapılı uzamsal güçlendirme; RGB dikkat bir olarak sabit ve RGB ağ eğitilmez. → RGB birleştirme → sabit Wiener artık iyileştirme.
- `workflow.py` yalnız `spatial` koşulunu çalıştırır; başka Tapetum koşusunu gerektirmez. [Ortak motor](../Retinex-3C-Refinement-Tapetum-Common/swap_stable.py) eski/yeni kodu START/END, Title ve Description ile belgeler. Önceki motor korunur. Her deney ayrı ağırlık ve test sonucu üretir.

İlk RGB epoch'unda sıfır gradyan saptanarak çalışma durdu. Yeni protokolde sıfır gradyan kontrolü korunur ve doygunluk bilgisi kaydedilir; eğitim kayıpları kırpılmamış artık toplamında hesaplanır, test çıktısı aynı şekilde kırpılır; gradyan normu 1.0 ile sınırlanır ve ortak Adam başlangıç öğrenme hızı 0.0001'dir. Eski checkpoint kimliği değiştirilmez; farklı deney adı gerekir. Yeni sonuç henüz doğrulanmadı.
