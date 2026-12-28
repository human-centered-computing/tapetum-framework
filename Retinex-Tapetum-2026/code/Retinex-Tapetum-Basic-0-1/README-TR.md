# Retinex-Tapetum-Basic-0-1

Kontrollü aralık ablasyonu: Refinement yok. H=sigmoid(z), [0,1]; Lambda=H*(1-max_RGB(L)), L_t=L+T*Lambda. Uzamsal hedef kaybı da [0,1] ile sınırlı. Başlangıç H değeri mevcut Basic ile eşit; topoloji, parametre sayısı, diğer kayıp katsayıları ve ayarlar aynı. Dört veri setinin resmi Train tamamı 100 epoch; Test sadece final değerlendirme. Ağırlıklar ve sonuçlar ayrıdır. Optuna yok. Gürültü, ayrıntı korunumu, PSNR, SSIM, LPIPS karşılaştırılır.
