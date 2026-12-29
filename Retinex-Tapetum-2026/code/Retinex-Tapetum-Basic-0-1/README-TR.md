# Retinex-Tapetum-Basic-0-1

**Güncel deney sözleşmesi (T22):** RGB Dikkat Ağı doğrudan yansıma girdisi almaz. Düşük ışık RGB (3), aydınlatma RGB (3), karanlık (1), RGB özellikleri (15) = 22 kanal; 22→64→64→3. Aşağıdaki T25/HF26 açıklamaları tarihsel sürümlerdir. Ortak Refinement ve uzamsal güçlendirme değişmez.

Kontrollü aralık ablasyonu: Refinement yok. H=sigmoid(z), [0,1]; Lambda=H*(1-max_RGB(L)), L_t=L+T*Lambda. Uzamsal hedef kaybı da [0,1] ile sınırlı. Başlangıç H değeri mevcut Basic ile eşit; topoloji, parametre sayısı, diğer kayıp katsayıları ve ayarlar aynı. Dört veri setinin resmi Train tamamı 100 epoch; Test sadece final değerlendirme. Ağırlıklar ve sonuçlar ayrıdır. Optuna yok. Gürültü, ayrıntı korunumu, PSNR, SSIM, LPIPS karşılaştırılır.
