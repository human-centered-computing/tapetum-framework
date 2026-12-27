# Ayrı çıkarım hızı ölçümü

Kalite karşılaştırmasından bağımsızdır. Eğitim yapılmaz; mevcut sonuç ve ağırlıklar değiştirilmez. RetinexNet, RetinexNet-3C, RetinexNet-Refinement, RetinexNet-3C-Refinement ve RetinexTapetum desteklenir. JointAblation bölümündeki 20 özgül anahtar birleşimi de desteklenir. Örneğin `JointAblation/rgb-spatial-refinement--darkgate-on--hf-off` anahtarı, yalnız o eğitilmiş ağırlık klasörünü alır. İç içe anahtarların ağırlıkla aynı olduğu doğrulanır. 5.3 için altı ek deney de desteklenir: RGB, Spatial ve Both; her biri Tapetum ve Tapetum + yeni Refinement olmak üzere. Her biri gerçek 3C DecomNet ve kendi tamamlanmış Tapetum ağırlığını kullanır; Refinement aşaması için aynı Tapetum ile eğitilmiş yeni Refinement ağırlığı ayrıca zorunludur. Eski 5.2 Refinement ve eski 5.3 deney ağırlıkları kabul edilmez.

Her model aynı A100 GPU'da, ayrı Python sürecinde, aynı RGB görüntülerle ve aynı çözünürlükte çalışır. Batch 1; varsayılan 10 ısınma, her görüntü için 10 ölçüm. Model ve veri önceden yüklenir. Ölçüme bellek aktarımı, gerekli ön işlemler (Wiener dahil), modelin tamamı ve çıktının CPU'ya aktarımı girer. Dosya okuma, yeniden boyutlandırma, kalite ölçütleri, PNG yazma ve ağırlık yükleme girmez. TensorFlow çağrısı bloklayıcıdır; PyTorch CUDA senkronizasyonu yapılır. GPU'da başka işlem çalıştırılmamalıdır.

Colab'da `example_config.json` içindeki yolları mevcut `complete.json` bulunan gerçek ağırlık klasörleriyle değiştirin. Refinement için eğitimde kullanılan dondurulmuş temel modelin yolu da gerekir. 5.3 için ortak üst klasör değil, doğrudan rgb-tapetum__ID ve rgb-refinement__ID gibi tamamlanmış özgül klasör yolları girilmelidir. Ardından [README](README.md) içindeki ayrı Colab hücresini çalıştırın; yeni bir hız sonuç klasörü seçin.

Çıktılar:
- `speed_summary.csv`: ortalama/medyan gecikme (ms), FPS = 1000/gecikme, A100 kimliği ve görüntü boyutu. Ayrıca etkin modelin toplam parametre sayısı, ilgili eğitim aşamasında eğitilen parametre sayısı ve yalnız bu parametre tensörlerinin MB cinsinden mantıksal ağırlık boyutu (dosya/optimizasyon verisi hariç). Dondurulan ağlar toplam sayıya dahil, ilgili aşamada eğitilen sayıya dahil değildir.
- `speed_per_image.csv`: her görüntü ve tekrar için gecikme.
- `speed_protocol.json`: koşullar ve checkpoint kaynak doğrulamaları.

CPU seçeneği yalnız sentetik kontrol içindir; tez için A100 sonuçları alınmalıdır.
