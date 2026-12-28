# Birlikte eğitimli bileşen deneyleri (Bölüm 6)

[English](README.md)

Tek seçilebilir model, sekiz ayrı kombinasyon ve açıkça seçilen normal Relight kontrolü. Her deney sıfırdan başlar; yalnız aktif bloklar birlikte eğitilir. Tam RetinexTapetum modelinin mevcut eğitimi ve kayıtları değişmez; tüm ana anahtarlar açık olduğunda modelin mimarisi ve kaybı birebir aynıdır.

| Deney | Öğrenilen bloklar | Aydınlatma |
|---|---|---|
| decom | Yalnız DecomNet | L değişmez |
| rgb | DecomNet + RGB Tapetum | L × (1 + λmax × D × T) |
| spatial | DecomNet + Spatial Tapetum | L × (1 + Λ) |
| rgb-spatial | DecomNet + RGB + Spatial Tapetum | L × (1 + Λ × T) |
| refinement | DecomNet + Refinement | L değişmez, ardından artık iyileştirme |
| rgb-refinement | DecomNet + RGB + Refinement | L × (1 + λmax × D × T), ardından artık iyileştirme |
| spatial-refinement | DecomNet + Spatial + Refinement | L × (1 + Λ), ardından artık iyileştirme |
| rgb-spatial-refinement | DecomNet + RGB + Spatial + Refinement | L × (1 + Λ × T), ardından artık iyileştirme |
| relight-refinement | DecomNet + normal RelightNet + Wiener destekli Refinement | RelightNet(R,L) |
| Tam model (referans) | Mevcut bütünleşik RetinexTapetum | L × (1 + Λ × T), ardından artık iyileştirme |

D, 1 eksi aydınlatmanın luma değeridir, [0,1] aralığındadır. RGB deneyinde λmax × D sabittir; öğrenilen Spatial ağı yoktur. Spatial deneyinde T=1'dir, öğrenilen RGB ağı yoktur. Refinement yalnız seçildiğinde çalışır. Tümü kapalıysa R×L yeniden oluşturulur; ek iyileştirme yoktur. Yalnız Refinement açıksa R×L'ye sınırlı öğrenilen artık uygulanır. Bulunmayan öğrenilen haritaların Refinement yuvaları sıfırdır. Ayrı normal RelightNet kontrolü yalnız iki Tapetum anahtarı kapalı ve Refinement açık iken seçilebilir; kendiliğinden devreye girmez. Bu kontrolde normal RelightNet doğrusal çıktı verir; özgün 3C gibi L1 yeniden oluşturma + 3 × Retinex yumuşaklık kaybı kullanır. Tam modelle aynı Wiener destekli Refinement mimarisi ve kaybı vardır; bulunmayan RGB ve Spatial haritalarının giriş yuvaları sıfırdır. Her deneyde ayrıştırma kayıpları ve yalnız mevcut bloklara ait kayıp grupları kullanılır. Bir Adam optimizasyonu, tek checkpoint; hiçbir aktif blok dondurulmaz. İlk eğitim grubunda tüm aktif ağların sonlu ve sıfırdan farklı gradyan aldığı denetlenir.

**Karşılaştırma sınırı:** Bölüm 6, tam modeldeki ortak 3 RGB girişli DecomNet'i esas alır (64 özellik, 9×9 ilk katman, beş 3×3 katman ve tek altı kanallı 3×3 çıkış). Önceki aşamalı RetinexNet-3C'nin maksimum-RGB ek kanalı burada yoktur. Normal RelightNet'in 3C katman yapısı PyTorch'a aktarılmıştır (TensorFlow SAME, en yakın komşu büyütme ve atlama bağlantıları); eski TensorFlow eğitimi ve başlangıç ağırlıkları aynı değildir. Normal Relight kontrolü aşamalı 3C ile birebir aynı değildir; ortak 3 RGB altyapısında Tapetum olmayan kontrollü bir birlikte eğitim karşılaştırmasıdır. Aynı iyileştirme başlığı tam modelden gelir; ayrı aşamalı Refinement kodu kullanılmaz. Aşamalı sonuçlar ile karşılaştırma yapılırken bu farklar açıklanmalıdır. Deneyler mimari ve aktif kayıp grubunun her etkisini birbirinden tek başına ayırmaz.

Bağımsız yüksek frekans anahtarı varsayılan olarak açıktır. Eğitim ve testte --no-high-frequency verilirse yalnız Wiener destekli yüksek frekans girişi sıfırlanır. Refinement kapalıysa bu anahtarın etkisi yoktur ve uygulanamaz olarak kaydedilir. Karanlık öncülü her durumda hesaplanır; mimari, parametre sayısı, diğer giriş haritaları ve Wiener ile temizlenen R/L değişmez. Tümü açıkken özgün bütünleşik modelin kopyalanmış ileri geçişi ve ortak kaybı doğrudan çalıştırılır.

Bağımsız açık Spatial karanlık kapısı varsayılan olarak açıktır. Spatial seçiliyken --no-darkness-gate seçilirse Λ içindeki çarpımsal D faktörü yerine 1 kullanılır. Öğrenilen Spatial ağı hâlâ karanlık öncülünü özellik olarak alır, RGB giriş özellikleri değişmez; bu deney öncülü değil açık çarpımsal kapının katkısını ölçer. Spatial kapalıysa (yalnız RGB dahil) bu anahtar uygulanamaz ve etkisizdir. Kapı ayarı checkpoint içinde kaydedilir ve testte doğrulanır.

## Çalıştırma

    python -m pip install -r requirements.txt
    python workflow.py train --variant rgb --dataset /data/RetinexNet-Dataset --output /runs/joint-rgb --device cuda --png
    python workflow.py test --variant rgb --dataset /data/RetinexNet-Dataset --weights /runs/joint-rgb --output /results/joint-rgb --paired --metrics psnr ssim lpips niqe brisque pi loe reflectance-noise illumination-noise relit-noise enhanced-noise visual --device cuda --png

İstediğiniz deney adını ve ayrı çıktı dizinlerini yazıp tekrarlayın. Test seçimi, yüksek frekans ve karanlık kapısı ayarı checkpoint içindeki anahtarlarla birebir eşleşmelidir. Veri dizininde Train/Low, Train/Normal, Test/Low, Test/Normal eşlenik dosyaları bulunur. Varsayılanlar 64 özellik, crop 96, batch 16, 100 epoch, lr 0.0001, seed 42 ve λmax 1.35. Eğitim/doğrulama %90/%10 ayırımı tam modelle aynıdır. Kalite metrikleri aynı 8-bit değerlendirme protokolüyle hesaplanır, eğitilebilir parametre sayısı özete otomatik eklenir; FPS/hız ölçümü yoktur. LPIPS/NIQE/BRISQUE/PI için requirements-metrics.txt ve ilgili ağırlıklar gerekebilir. Gürültü ölçüsü ortak girdi maskesinde göreli luma RMS göstergesidir; sensör gürültüsünü doğrudan ölçmez. PNG seçeneği ara görüntüleri kaydeder; öğrenme checkpoint'ten sürdürülür. Aynı ayarlar/kaynaklar ile --resume yarıda kesileni sürdürür; mevcut tamamlanmış çıktılar açık --overwrite olmadan korunur.

## Kaynaklar

joint_reference.py, joint_losses.py, losses.py ve config.py mevcut bütünleşik RetinexTapetum kaynaklarının yerel kopyalarıdır. workflow.py aynı modelin iş akışından uyarlanmıştır (deney seçimi, aktif gradyan kontrolü, ara görüntü seçimi, parametre sayımı, hız kaldırma). objective.py mevcut kayıp terimlerini ve normal Relight kaybını kullanır. model.py kontrollü deneyleri ve RetinexNet-3C/model.py içindeki RelightNet mimarisinin PyTorch uyarlamasını içerir. evaluate_metrics.py c7cdef4a1ab0e470a675980b31d868dcb7a24aa6 revizyonundaki ortak değerlendirme kodunun değiştirilmemiş kopyasıdır. Her koşu protokolünde kaynak/checkpoint/girdi hash'leri saklanır. Mevcut AGPL-3.0 ve özgün RetinexNet kaynağı korunur: Chen Wei, Wenjing Wang, Wenhan Yang, Jiaying Liu, “Deep Retinex Decomposition for Low-Light Enhancement,” BMVC 2018; <https://github.com/weichen101/RetinexNet>.
