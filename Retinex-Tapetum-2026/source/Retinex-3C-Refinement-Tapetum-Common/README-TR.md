# Retinex-3C-Refinement-Tapetum-Common

Üç bağımsız koşunun ortak ve doğrulanmış motoru; koşular birbirinin eğitilmiş ağırlığını kullanmaz. Referans: [Retinex-3C-Refinement](../Retinex-3C-Refinement/README-TR.md). Eski 5.3.1–3 kaynak kodu `swap_previous.py` olarak, SHA-256 9e4b4a960a607d664cef2cd9dad9ca623a1957ec00593b9c1fa81cd0c7094b63 ile korunur.

`swap_stable.py` değişiklikleri: predict aşamasında eğitim kaybı final kırpma öncesi artık toplamında hesaplanır, test kırpması ve temel girdi korunur. Train aşamasında sıfır/eksik/sonlu olmayan gradyan kontrolü kalır; doygunluk bilgisi ve 1.0 gradyan normu sınırı eklenir. Main aşamasında 0.001 → 0.0001 Adam başlangıç hızı kullanılır; üç deney için eşit, farklı deney protokolüdür. İlk gerçek RGB epoch'u sıfır gradyanla durdu; kırpma ve doygunluğun neden-sonuç katkısı henüz gerçek veriyle ölçülmedi.

`launcher.py` kanonik kaynakları SHA ile doğrulayıp ayrı çalışma dizinine yerleştirir; uyuşmayan dosyanın üstüne yazmaz. `comparison.py` kayıtlı sonuçları yeniden eğitmeden karşılaştırır. Her değişiklik START/END, Title ve Description ile izlenebilir. `python -m unittest test_stable`: sentetik kırpma ve gradyan regresyonu, üç koşuda sabit ağırlık ve aktif parametre kontrolü. Gerçek eğitim/test henüz doğrulanmadı.
