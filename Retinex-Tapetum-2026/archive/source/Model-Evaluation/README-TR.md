# Ortak Model Değerlendirme

Modelin özgün mimarisi ve eğitim/test ayarları değişmeden kalır. Başlangıç formunda veri kümesi, bir veya birkaç model, Original Default (yazarın ağırlıkları ve özgün ayarları) veya Custom Comparison (proje ayarları), eğitim/test/mevcut çıktı değerlendirmesi, metrikler ve Drive kaydı seçilir. Varsayılanlar modele göre yüklenir; özel ayarlar değiştirilebilir. Start öncesinde eğitim ve test başlamaz. Desteklenmeyen veya doğrulanamayan kaynak ve ağırlıklar açıkça engel olarak gösterilir.

[Ek açıklamalar ve kaynaklar](REFERENCE-CARDS-TR.md) kapalı açılır bölümlerde sunulur. Makale değerleri, bağımsız makalelerin ölçümleri ve proje ölçümleri birbirine karıştırılmaz. Normal ışıklı referansın test sırasında modeli yönlendirdiği yazar protokolleri, yalnız düşük ışıklı girdiyle yapılan custom karşılaştırmadan ayrılır.

Referanslı metrikler PSNR, SSIM, LPIPS; referans gerektirmeyen NIQE, BRISQUE ve düşük ışıklı girdiye göre normalize LOE'dir. Referanssız veri kümelerinde tam referans metrikleri N/A kalır. LOE [0,1] aralığında normalize sıralama hatasıdır; makaledeki ham LOE ile eşit değildir. Yeni değerlendirme 8-bit dışa aktarılmış RGB görüntülerde gerçekleştirilir, geçmiş ham float protokolünün değerleri yeniden yazılmaz. Görüntü adları, boyutları ve sayıları eksiksiz eşleşmelidir. Hız/FPS yalnız belgelenmiş gerçek çıkarım ölçümünden hesaplanır.

Her koşunun özeti, görüntü bazlı metrikler, görsel karşılaştırma, kullanılan paket sürümleri, kaynak ve checkpoint kanıtları ayrı deney klasörüne kaydedilir. Eksik koşu tamamlanmış sayılmaz. GitHub'daki dört veri kümesi için klasör standardı: `models/5/<model>/<dataset>/checkpoints/<deney>`. Ağırlıklar Drive'da kalır.

Yerel sentetik testler gerçek model eğitimini veya GPU çıkarımını doğrulamaz. Tüm farklılıklar tezde açıkça raporlanmalıdır.
