# Retinex-Tapetum

**Güncel deney sözleşmesi (T22):** RGB Dikkat Ağı doğrudan yansıma girdisi almaz. Düşük ışık RGB (3), aydınlatma RGB (3), karanlık (1), RGB özellikleri (15) = 22 kanal; 22→64→64→3. Aşağıdaki T25/HF26 açıklamaları tarihsel sürümlerdir. Ortak Refinement ve uzamsal güçlendirme değişmez.

Güncel model adı: `Retinex-Tapetum`. Refinement içeren model. Eğitim / test: `standard_panel.py`; normal eğitim devam eder, reset tarihli yedekle baştan başlar. Aşağıdaki eski deney notları tarihsel bağlamdır.

**Güncel kaynak düzeni (3.5):** [model.py](model.py), ayrıştırma, RGB dikkat, işaretli uzamsal güçlendirme ve yeniden oluşturmayı içerir. [shared_refinement.py](shared_refinement.py), standart 13→64→64→3 doğrusal artık ağını ve ortak Wiener rehberini sağlar. [legacy_refinement.py](legacy_refinement.py), yalnız açıkça seçilen eski original/cnn64 yolları için ResidualBlock, ChannelGate ve ilgili ağları ayırır; bunlar standart 3.5 başlığı değildir. Aşağıdaki T25/HF26 açıklamaları tarihsel sürümlerdir. İsteğe bağlı HF23 dikkat girişi deneysel olup karşılaştırma panelinde kapalıdır. Mevcut checkpoint'ler özgün SHA-sabit kaynaklarıyla kullanılmalıdır; temizlik checkpoint geçişi değildir.


# RetinexTapetum — Uçtan uca ortak eğitim

**Veri seti profilleri ve Optuna:** ortak varsayılanlar config/config.py, veri setine özel config/config-lolv1.py gibi dosyalar. Eğitim Config ve eğitim verisi; testte Eğitilen Config, Eğitilen veri ve Test verisi bağımsız seçilir. Normal sonuçlar results altında düz isimlerle; çapraz sonuçlar resultcross/RetinexTapetum/<eğitilen>/<test edilen> altında, LOL-v2-Real_captured ve LOL-v2-Synthetic aynı seviyede saklanır. Optuna önce SSIM, sonra önceki SSIM kazanımını koruyarak LPIPS, son olarak ikisini koruyarak PSNR arar. Test setini okumaz, yalnız Train/Validation kullanır. Tüm aşamalar tamamlandıktan sonra profil kaydedilebilir.

**İsteğe bağlı iki aşamalı eğitim:** RetinexTapetum-Staged ayrı kayıt yoludur. Önce DecomNet/T/H normal referansla 100 epoch eğitilir, en iyi doğrulama Base ağırlığı seçilip üç ağ dondurulur; ardından yalnız daha önce eğitilmemiş Refinement aynı normal referansla 100 epoch öğrenir. Otomatik test Base ve son görüntüyü ayrı değerlendirir; V7 ortak eğitim kayıtları korunur.


**Güncel gürültü duyarlı eğitim (v7):** RGB Attention 25 kanallı v5 düzenine döner (377.879 parametre). İşaretli Wiener yüksek frekansı yalnız Refinement girdisinde kalır. Refinement öncesi Base üzerinde düz bölgelerde parlaklık yüksek geçiren bileşenini, kenarlarda işaretli gradyanı referansla eşleştiren kenar duyarlı gürültü kaybı eklenir (0,05). Yeni yardımcı kayıp yalnız T ve H’ye gradyan iletir; DecomNet ve Refinement etkilenmez. Önceki kayıplar ve katsayılar aynıdır. Tarihsel V5/HF26 checkpointleri yalnız doğrulanmış özgün protokolle test edilebilir.

Özgün RetinexNet ile karşılaştırmak için yeni, bağımsız model. Önceden eğitilmiş başka model veya checkpoint gerektirmez. Eski tez modeli ayrı `Retinex-Tapetum` klasöründe korunur.

## Üç ana geliştirme

1. **RetinexNet-3C ayrıştırması:** R ve L üçer kanaldır. Maksimum RGB yardımcı girişini kaldırdık; yalnız RGB giriş, 64 özellik, 9×9 ilk konvolüsyon, beş 3×3 ara konvolüsyon, tek 6 kanallı çıkış ve sigmoid. [DecomNet](model.py).
2. **Tapetum:** RelightNet yerine RGB dikkat (sigmoid, [0,1]) ve işaretli uzamsal güçlendirme (tanh, [−1,1]). Her pikselde H, G ve Λ tek kanallıdır: H<0 için G=min_RGB(L), H≥0 için G=1−max_RGB(L); Λ=H×G. Ortak güvenli pay tüm RGB kanallarını sınırlar; renk seçiciliğini T sağlar. Yeni aydınlatma L'=L+Λ×T. Aydınlatma hem azaltılabilir hem artırılabilir; sonuç [0,1] aralığında kalır.
3. **Wiener rehberli ayrıntı:** R ve L ayrı ayrı kanal bazlı yerel Wiener süzgecinden geçer; temiz R×L parlaklığının yerel ortalaması çıkarılarak işaretli yüksek frekans haritası üretilir. Orijinal 13 kanallı Refinement ağı bu haritayı diğer 12 girişle alır; v6 RGB dikkat ağında da 26. girdi olur; ±0.08 sınırlı RGB artık düzeltmesi yapar. Wiener filtresi sabit işlemdir, eğitilen ağ değildir.

[model.py](model.py) ayrıştırma, dikkat, uzamsal güçlendirme ve yeniden oluşturmayı içerir; Refinement ağları ayrı dosyalardadır; çalışma anında yama ya da dış model indirme yoktur. Dört ağın tamamı aynı PyTorch geri yayılımında eğitilir.

## Kayıp (cezalandırma) fonksiyonları

Tek toplam kayıp = Decomposition + RGB + RGB Tapetum + Spatial + Refinement. Ortak eğitim devam eder; ek RGB Tapetum terimlerinde R/L/D/Λ ve giriş bağlamı ayrılır, bu terimlerden yalnız T CNN gradyan alır. [joint_losses.py](joint_losses.py) hesaplamanın kaynağıdır. [losses.py](losses.py) ortak kayıp yardımcılarını içerir.

| Grup | Fonksiyon | Katsayı | Görevi |
|---|---|---:|---|
| DecomNet | L1 düşük yeniden oluşturma | 1 | R×L düşük ışık girişine yaklaşır |
| DecomNet | L1 normal yeniden oluşturma | 1 | R×L normal hedefe yaklaşır |
| DecomNet | L1 çapraz düşük | .001 | Normal yansımayla düşük aydınlatmayı birleştirir |
| DecomNet | L1 çapraz normal | .001 | Düşük yansımayla normal aydınlatmayı birleştirir |
| DecomNet | Retinex smooth düşük | .1 | Kenar duyarlı aydınlatma düzgünlüğü |
| DecomNet | Retinex smooth normal | .1 | Normal aydınlatma düzgünlüğü |
| DecomNet | L1 yansıma tutarlılığı | .01 | İki yansıma haritasını birbirine yaklaştırır |
| RGB | Charbonnier | 1 | Tapetum temel görüntüsünün piksel farkı |
| RGB | SSIM | .35 | Temel görüntünün yapısal benzerliği |
| RGB | Chroma | 1 | Renk oranlarını korur |
| RGB Tapetum | Ek SSIM | .65 | T toplam SSIM katsayısı 1 |
| RGB Tapetum | Güven ağırlıklı erişilebilir T hedefi | 1 | Sıfıra yakın eğim veya [0,1] dışında hedefler maskelenir |
| RGB Tapetum | Lab renk kaybı | 1 | Referans renk bileşenlerini eşler |
| RGB Tapetum | Renk artığı | .1 | Kanal farkları ve ortalamaları eşler |
| RGB Tapetum | Çok ölçekli işaretli RGB gradyanı | .2 | Referans kenar ve doku yapısını eşler |
| Spatial | Luminance Charbonnier | 1 | Temel görüntünün parlaklık farkı |
| Spatial | Luminance SSIM | .35 | Parlaklık yapısını korur |
| Spatial | Illumination smoothness | .06 | Aydınlatma haritasının kenar duyarlı düzgünlüğü |
| Spatial | İşaretli uzamsal hedef | .5 | Ayrılmış H hedefi |
| Refinement | Charbonnier | 1 | Son görüntünün piksel farkı |
| Refinement | SSIM | .35 | Son görüntünün yapısal benzerliği |

Adam, tek optimizer, varsayılan LR 0.0001, gradyan normu sınırı 1.0. Ortak başlangıç varsayılanları 100 epoch, batch 16, crop 96, seed 42. Parametreler Colab'da değiştirilebilir. GAN veya adversarial discriminator yoktur; LPIPS burada test metriğidir, eğitim kaybı değildir.

## Kayıt ve eğitim/test

- [workflow.py](workflow.py): ortak eğitim ve bağımsız test, eşleşmiş Train/validation bölümleri, SHA256 doğrulaması, best.pt/last.pt (model ve optimizer), protokol, history ve complete.json.
- [colab_ui.py](colab_ui.py): ortak Start değerleri, Test/Result, yeniden başlatma/üzerine yazma, Drive seçimi, metrik seçimleri, eğitim ve test için ayrı PNG checkbox'ları.
- Result ağırlıkları `models/RetinexTapetum/<dataset>/checkpoints`, değerlendirme `results/RetinexTapetum/<dataset>`; Test modunda tarihli düzenlenebilir deneme kökü.
- Eğitimde sabit validation örneğinin ara haritaları `TrainingVisuals/epoch-xxxx` altında ve Colab'da görüntülenir. Testte seçilirse her görüntünün tüm ara haritaları PNG olarak kaydedilir; kapalıysa yalnız giriş, hedef (varsa) ve son görüntü. Eğitim checkpoint'ten devam eder, PNG'lerden değil.
- [evaluate_metrics.py](evaluate_metrics.py) diğer modellerle aynı doğrulanmış 8-bit RGB değerlendirme motorudur. Karşılaştırmanın ana hedefi RetinexNet; yeni modelin gerçek GPU eğitimi ve ortak karşılaştırma paneline eklenmesi henüz doğrulanmadı.


**64 özellik kanallı kapasite varyantı (v5):** Varsayılan base=64 için 377.879 eğitilebilir parametre (önceki V4: 292.679; +85.200). Yalnız gizli özellik genişlikleri değişir: T 25→64→64→3, H 12→64→64→64→64→1. DecomNet 64 ve Refinement varsayılan 32 özellik kanalı olarak sabit kalır. H/G/Λ tek, T ve Lₜ üç kanallıdır; matematiksel formül değişmez. Kayıp protokolü `joint-rgb-tapetum-structure-chroma1-v2`: yalnız kromatik tutarlılık katsayısı 0.12 yerine 1; diğer kayıplar değişmez. Yeni mimari ayrı eğitim gerektirir; önceki V4 checkpoint ve sonuçları korunmalıdır.

**Tarihsel işaretli Wiener yüksek frekans girdisi (v6):** T artık 26→64→64→3 kanallıdır. 26. girdi, düşük ışıklı görüntüden türetilen R ve L ile mevcut Wiener işleminden elde edilen tek kanallı işaretli yüksek frekans haritasıdır; eğitimde kırpılan görüntü, testte tam görüntüyle aynı uzamsal boyuttadır. Dokuz genel bağlam özelliği eskisi gibi kırpmadan önce tam düşük ışık görüntüsünden hesaplanır. RGB yardımcı kayıp yolunda bu girdi de gradyandan ayrılır. Chroma=1 dahil kayıp katsayıları, H/G/Λ, Refinement ve matematiksel aydınlatma denklemi değişmez. Varsayılan eğitilebilir parametre sayısı 378.455 (+576). Yeni mimari kimliği `joint-3c-rgb-wiener-single-lambda-rich-h-global-attention-width64-hf26-v6` ile ayrı eğitim gerekir. Tarihsel v5 yüklemeleri özgün protokol ve kodla yapılır; özel tarihsel yükleyiciler için `attention_high_frequency=False` seçeneği eski 25 kanallı tensör düzenini korur. Otomatik ağırlık uyarlaması yoktur.

## Bağımsız model klasörü (Colab paneli ve proje üst klasörü olmadan)

`RetinexTapetum` klasörünün tamamını herhangi bir dizine kopyalayın.
Python 3.9+ (PyTorch platform desteğine göre) ve `requirements.txt`
paketleri, eğitim ve temel değerlendirme için yeterli. LPIPS ve PyIQA
ölçütleri için `requirements-metrics.txt` ek bağımlılıklarını kurun;
öğrenilmiş kalite ölçütleri standart önbellekte kendi paket ağırlıklarını
isteyebilir. **Model eğitimi, dışarıdan başka model ağırlığı veya kardeş
klasörden model kaynak kodu indirmez.**

Veri düzeni: `Train/Low`, `Train/Normal`, `Test/Low`, `Test/Normal`;
eşleşmiş dosya gövdeleri. Yeni ve birbirinden ayrı çıktı yolları kullanın:

```bash
python -m pip install -r requirements.txt
python standalone.py train --dataset /veri/dataset --output /yeni/checkpoints --epochs 100 --batch-size 16 --crop 96 --seed 42 --base 64 --lr 0.0001
python standalone.py test --dataset /veri/dataset --weights /yeni/checkpoints --output /yeni/results --paired --metrics psnr ssim loe performance visual --png
```

CUDA varsa otomatik GPU, yoksa CPU kullanılır; `--device cpu` veya
`--device cuda` ile açıkça belirlenebilir. Eşlenmemiş veri için
`--paired` kullanılmaz; referans gerektirmeyen ölçütler seçilir. LPIPS,
NIQE, BRISQUE ve PI için isteğe bağlı paket ve önbellek gerekir. Var olan
çıktıya açıkça `--overwrite` verilmeden yazılmaz; devam eğitimi aynı
protokolü gerektirir. Colab proje arayüzü isteğe bağlıdır ve bu komutla
çalışmaz.

### Kaynak kökeni ve yeniden üretilebilirlik

- Çekirdek model, eğitim ve kayıp kaynakları, doğrulanmış
  [5c4c86d](https://github.com/human-centered-computing/tapetum-framework/tree/5c4c86db5533889de90a601a2d6f08d605462b64/Retinex-Tapetum-2026/code/RetinexTapetum)
  revizyonundaki dosyalardır. Önceki yerel kopyadaki 32/128 varsayılan
  genişlik farkları, yalnız bu doğrulanmış değişiklikler eşleştirilerek 64
  ile güncellendi. Bu tarihsel sürümün üzerine global Attention güncellemesi uygulanmıştır.
- Ayrıştırma topolojisi RetinexNet-3C deneyinden uyarlanmıştır; PyTorch
  modelinin tüm katmanları `model.py` içinde doğrudan tanımlıdır.
  Çalışma anında model yaması veya başka model import'u yoktur. Özgün
  [RetinexNet kaynağı](https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5)
  bilimsel referanstır; TensorFlow çalıştırılabilir kodunun kopyası değildir.
- `evaluate_metrics.py`, ortak
  [c7cdef4](https://github.com/human-centered-computing/tapetum-framework/blob/c7cdef4a1ab0e470a675980b31d868dcb7a24aa6/Retinex-Tapetum-2026/source/Model-Evaluation/evaluate.py)
  değerlendirme motorunun birebir kopyasıdır. SHA-256
  `9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023`.
- Bu paketleme yalnız `standalone.py`, bağımlılık listeleri ve
  dokümantasyon ekler; doğrulanmış çekirdek eğitim hash'lerini değiştirmez.
  Checkpoint doğrulaması aynen sürer; farklı tarihsel kaynakla üretilen
  ağırlıkların kökeni sessizce değiştirilmez.

Bağımsız klasörde, depo kökündeki özgün AGPL-3.0 lisansı [LICENSE](LICENSE) dosyasında korunur. Paketleme farklı lisans getirmez.


Uzamsal H haritası piksel başına tek kanallıdır; pozitif veya negatif değer RGB aydınlatma bütçesine yayılır ve RGB dikkat T ile çarpılır.

## 28 Aralık 2026 — Global RGB Attention

Tarihsel V4 öncesi T yapısı: 25→32→32→3, 3×3 / 3×3 / 1×1 evrişim, Leaky ReLU(0.1), sigmoid; 16.579 dikkat parametresi. Tam düşük ışık görüntüsünün 9 genel bağlamı kırpmadan önce hesaplanır; çıkarımda yalnız giriş görüntüsü kullanılır. RGB kaybına 0.10 MSE(T,T*) eklendi; T* hedefi gradyandan ayrılır. L+Λ×T ve tek kanallı H/G korunur. Geceki pilot donmuş ayrıştırma/H/refinement ile çalışmıştı; bu ortak tam eğitim ayrı doğrulama gerektirir. Yeni mimari kimliği eski checkpoint protokolüyle uyuşmaz; geçmiş ağırlıklar korunur.

- Formüllü dört sütunlu önizleme: `map_preview.py` gerçek PNG/NPY haritalarını değiştirmeden `Preview-Formulas.png` üretir. H, 1−L, işarete bağlı G, Λ=H×G, T, Λ×T ve Lₜ=L+Λ×T ayrı etiketlenir; ham NPY üzerinden formül hatası ve min/max/std gösterilir. Önceden kaydedilmiş bir klasör için `python map_preview.py /path/to/TrainingVisuals` çalıştırılabilir.

## Uzamsal H CNN güncellemesi

Önceki üç kanallı Λ pilotunda LambdaMap 4→32→32→1 (3×3, genişletilmiş 3×3 dilation=2, 1×1, LeakyReLU 0.1, Tanh) yapısını kullanır. Λ=H×G, G=L (H<0), G=1−L (H≥0), Lₜ=L+Λ×T değişmedi. Eğitimde R/L/T sabit varsayılan imzalı en küçük kareler H hedefi, Spatial kaybına 0.5 ağırlıkla eklenir; hedef ayrık ve güven ağırlıklıdır. RGB Attention ağı ve hedefi değiştirilmedi. T=1, Refinement kapalı bağımsız pilotta 15 LOL-v1 testinde 8.7228→17.6635 PSNR, 0.5533→0.7029 SSIM, H uzamsal std 0.00409→0.08349; birleşik ağın yeniden eğitimi gereklidir.

### Tek kanallı uzamsal güçlendirme (v3)
H, G, Λ: 1 kanal; T, ΔL, Lₜ: 3 kanal. G= min_RGB(L) (H<0), aksi halde 1−max_RGB(L). Lₜ=L+Λ×T. H hedefi aynı tek kanallı kapı üzerinden hesaplanır. T ağı ve refinement parametreleri değişmez; Λ refinement girdisinde yalnızca üç kez kopyalanır. Önceki üç kanallı Λ deneyleri yeni sürümle karıştırılmamalıdır.


### Kontrast zenginleştirilmiş uzamsal H (v4)

Tarihsel V4 H: 12→48→48→48→48→1; 3×3 (dilation 1, 2, 4, 1), 1×1, LeakyReLU 0.1, tanh. Girdiler RGB L, D, log-L, iki yerel kontrast, kenar, normalize log-L ve düşük ışıklı X'in log-parlaklığı/iki yerel kontrastıdır. Hepsi düşük ışık girdisinden türetilir; fiziksel L, tek kanallı G/Λ, RGB T ve ortak kayıp aynıdır. R/L/T sabit, Refinement kapalı pilotta aday doğrulama ile seçildi; 15 LOL-v1 testinde H std 0.00886→0.02796, PSNR 18.2818→18.3033, SSIM 0.75541→0.75469. Bu, birleşik tam kalite artışı kanıtı değildir; aynı protokolle yeniden eğitim gerekir. Mimari kimliği eski checkpointleri kabul etmez.

## Sabit ağırlıklarla ağ seçimli test

Mevcut test panelinde RGB Attention (T), uzamsal güçlendirme (H), Residual Refinement ve Wiener High Frequency bağımsız olarak seçilebilir. Dördü varsayılan olarak açık; tümü açık olduğunda özgün model ileri geçişi aynıdır. DecomNet her zaman çalışır, eğitim/optimizer kullanılmaz ve checkpoint değişmez. T kapalıysa T=1; H kapalı fakat T açıksa H=+1 ve ortak headroom; ikisi de kapalıysa H=0 ve Lₜ=L. Refinement kapalıysa artık=0. Wiener High Frequency kapalıysa v6 RGB Attention ve Refinement girdilerindeki işaretli yüksek frekans sıfırlanır; tarihsel 25 kanallı modelde yalnız Refinement etkilenir. İki tüketici de kapalıysa yalnız harita etkilenir. Dördü de kapalıysa çıktı R×L'dir.

Test ağırlığı seçiminde tamamlanmış yedek checkpointler listelenir; geçmiş checkpoint testleri ayrı sonuç yoluna kaydedilir. Her ablasyon ayrı kardeş `-Ablation-T{0|1}-H{0|1}-R{0|1}-W{0|1}` klasöründe, seçilen ağlar, kapatma tanımları, checkpoint karması ve çıkarım kaynağı kaydedilir. Ara haritalar varsayılan açık; istenen haritalar tek tek seçilebilir. Girdi, eşleşmiş referans ve Enhanced daima kaydedilir. Ablasyonda veya özel harita seçiminde ara haritalar PNG ve ham NPY olarak kaydedilir; kapalı ağların sabit haritaları açıkça etiketlenir. Bilinen tarihsel width64-v5 checkpointleri yalnız mimari, kayıp protokolü ve kaynak karmaları tam eşleşirse testte kullanılabilir; eğitimden devam etme uyumluluğu gevşetilmez.


**Güncel karşılaştırma (shared-refinement-64-v1):** Dört modelde ortak 13→64→64→3 Refinement, aynı Wiener rehberi ve 13 giriş sırası (Low/Base/R/L/HF), LeakyReLU, 44.675 parametre, lineer artık, Adam .001 ilk 20 epoch, sonra .0001; 100 epoch, 1/1/1 Charbonnier/SSIM/kenar duyarlı gürültü. Eski 32 veya farklı girişli sonuçlar tarihsel; yeni karşılaştırmaya alınmaz.
