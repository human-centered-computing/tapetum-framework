# RetinexNet-3C-Refinement-Tapetum

RetinexNet → RetinexNet-3C → RetinexNet-3C-Refinement kökenli üç kontrollü Tapetum deneyi: **RGB**, **Spatial** ve **RGB-Spatial**. RelightNet yerine seçilmiş Tapetum mekanizması gelir; 3C ayrıştırma ve Wiener artık iyileştirme ağları sabit kalır. Üç deney birbirinin ağırlığıyla eğitilmez.

## Bağımsız çalıştırma

Bu **model ailesi klasörünün tamamını** (`Standalone/` dahil) kopyalayın. `standalone.py` başka proje kaynak klasörüne, GitHub'dan kaynak indirmeye veya Colab hücresine ihtiyaç duymaz. Eski Colab bağlantıları için `RGB/`, `Spatial/`, `RGB-Spatial/` ve `Common/` çalıştırıcıları değişmeden korunur. Uyumlu sabit model ağırlıkları, aynı veri seti ve önceki test çıktıları açık veri girdisidir; kaynak kodu bağımlılığı değildir.

```bash
python -m pip install -r requirements.txt
python standalone.py --verify-only
python standalone.py --help
python standalone.py --mode rgb --train --test \
  --dataset /data/paired --frozen /data/weights/RetinexNet-3C \
  --refiner /data/weights/wiener-hf --native-test /data/results/RetinexNet-3C \
  --baseline /data/results/wiener-hf --cache /work/cache \
  --models /work/models --output /work/results \
  --epochs 120 --lr 0.0001 --losses '{"charbonnier":1.0,"ssim":0.35,"chroma":0.12}' \
  --metrics psnr ssim noise performance visual
```

`spatial` için seçilebilir temel kayıplar `{"luminance-charbonnier":1.0,"luminance-ssim":0.35,"illumination-smoothness":0.06}`; `both` için iki kayıp kümesi birlikte seçilebilir. `--train` / `--test` açıkça seçilir; `--compare --baseline … --output …` eğitim yapmadan kayıtlı sonuçları karşılaştırır. Özgün deney motoru varsa CUDA, yoksa CPU kullanır; crop/batch/seed uyumlu refiner protokolünden alınır. LPIPS isteğe bağlıdır; seçilirse kullanılan standart algısal metriğin önceden eğitilmiş ağırlıkları gerekebilir (modelin kaynak kodu değildir).

### Uyumlu veri girdileri

- `--dataset`: aynı isimli eşler; `Train/Low`, `Train/Normal`, `Test/Low`, `Test/Normal`.
- `--frozen`: Decom ve Relight ağırlık dosyaları, `complete.json` bulunan tamamlanmış RetinexNet-3C klasörü; eğitim veri parmak izi eşleşmeli.
- `--refiner`: `best.pt` ve `complete.json` bulunan tamamlanmış Wiener-HF refinement; **yalnız Low + Structure girişleri** (`['low','structure']`, 22 giriş kanalı). Tüm girişler açık veya farklı seçilmiş bir refinement ile aynı deney değildir ve reddedilir. Tarihsel checkpoint kimliği mutlak ağırlık yolu da içerdiğinden kayıtlı yolları koruyun veya hedef bilgisayarda uyumlu bir temel deney üretin. Eski metadata sessizce değiştirilmez.
- `--native-test`: `complete.json` test parmak izleri ve eğitim protokolü ile her görüntünün kayıtlı `Reflectance.npy`, `Illumination.npy` dosyaları bulunan önceki tam 3C test düzeni.
- `--baseline`: aynı Wiener-HF değerlendirmesinin `complete.json` ve `per_image.csv` içeren önceki çıktı düzeni. Test parmak izleri, refiner özeti ve kaynak kimliği eşleşmeli.

İki önkoşulun çalışma kodları paket içindedir: `python native_workflow.py --help` ve `python Standalone/Tests/5-RetinexNet-3C-Detail/wiener_workflow.py --help`. Native başlatıcı doğrulanmış yerel kaynağı otomatik seçer (`--upstream-cache` vermeyin); TensorFlow CPU aygıt açıklaması kaydındaki uyumluluğu eski model veya kaynak özetini değiştirmeden sağlar. Refinement komutunda `--upstream-cache Standalone/upstream_model.py` açıkça verin. Aynı veri setini, 3C kanal seçimini, crop/batch/seed ve Low + Structure refinement koşulunu kullanın. Farklı bir checkpoint'i kabul ettirmek için protokolü değiştirmeyin.

### Bilimsel değişiklikler ve kaynak yerleri

| Dosya / fonksiyon | Önceki modele göre deney farkı |
|---|---|
| [`Standalone/Tests/7-Tapetum-Pipeline/tapetum_pipeline.py`](Standalone/Tests/7-Tapetum-Pipeline/tapetum_pipeline.py) / `Pipeline.forward` | RelightNet yerine RGB dikkat, karanlık kapılı uzamsal kazanç veya birleşik mekanizma; kapalı kol için sabit/nötr kontrol. |
| [`Standalone/model_signed.py`](Standalone/model_signed.py) / `SignedAttention.forward`, `signed_illumination` | Bu deney ailesindeki tarihsel işaretli RGB dikkat. Bu, yeni yalnız pozitif dikkat kullanan bütünleşik RetinexTapetum ile aynı model değildir. |
| [`Standalone/Tests/8-Tapetum-Swap/swap_stable.py`](Standalone/Tests/8-Tapetum-Swap/swap_stable.py) / `configure`, `predict` | Yalnız seçilen Tapetum kol(lar)ı eğitilir; aynı 3C DecomNet ve Wiener refiner dondurulur. Çıkarım kırpılmış çıktı, eğitim kırpma öncesi artık toplamı. |
| Aynı dosya / `train`, CLI | Adam öğrenme hızı 0.0001, gradyan norm sınırı 1.0, doyum tanılama; mevcut düzeltilmiş deney protokolü. |
| `standalone.py`, `Standalone/sources.json`, `requirements.txt` | Yalnız paket düzeni: SHA-256 doğrulanan birebir yerel kaynaklar, açık girdi ve çalıştırma. Bilimsel değişiklik yoktur. |

[Özgün RetinexNet MIT kaynak kodu](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py) [lisansıyla](Standalone/LICENSE-RetinexNet) paket içindedir. [Kaynak manifesti](Standalone/sources.json) her dosyanın kaynak yolunu, sabit commit ve SHA-256 özetini içerir. Daha önce doğrulanan swap motoru ve sabit kaynaklar birebir korunmuştur; içteki tarihsel klasör düzeni kaynak parmak izlerini korumak içindir. Eski model yeni bütünleşik RetinexTapetum olarak kullanılmaz. İzole kaynak/değiştirilmiş dosyayı reddetme denetimleri ile sentetik CPU gradyan/sabit refiner testleri için `python -m unittest test_standalone`. TensorFlow 2.16.2 ve PyTorch 2.2.2 ile izole sentetik CPU uçtan uca denemesi başarılıdır: gerçek native Decom/Relight ve Low + Structure Wiener ağırlıkları eğitilip geri yüklendi; RGB/Spatial/Both eğitim ve testleri (her biri bir epoch, dört eğitim ve iki test çifti) ve dört model karşılaştırması tamamlandı. PSNR, SSIM, gürültü ve görsel çıktılar doğrulandı; LPIPS, GPU ve gerçek veri seti denenmedi.

<!-- TRAINING-LOSS-STANDARD -->
## Eğitim kayıpları, aktif ağlar ve optimizasyon

RGB: yalnız imzalı RGB dikkat ağı; Spatial: yalnız karanlık kapılı uzamsal kazanç ağı; RGB-Spatial: ikisi birlikte. Aynı sabit 3C DecomNet ve Wiener refiner kullanılır; RelightNet yerine Tapetum gelir. Dondurulan ağların ağırlıkları güncellenmez. Adam varsayılan LR 0.0001, gradyan normu sınırı 1.0; eğitim kaybı son kırpma öncesi artık toplamında hesaplanır. GAN/discriminator yoktur.

| Kayıp / fonksiyon | Katsayı | Görev | Kaynak |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Piksel farkını dayanıklı L1 benzeri kayıpla azaltır. | [`losses.py`:29](Standalone/losses.py#L29) |
| ssim_loss | 0.35 | Yapısal benzerlik kaybı, 1 − SSIM. | [`losses.py`:46](Standalone/losses.py#L46) |
| chroma_consistency_loss | 0.12 | Renk oranlarını normal hedefe yaklaştırır. | [`losses.py`:83](Standalone/losses.py#L83) |
| luminance-charbonnier | 1.0 | Parlaklık farkını Charbonnier ile azaltır. | [`losses.py`:29](Standalone/losses.py#L29) |
| luminance-ssim | 0.35 | Parlaklık yapısının benzerliğini korur. | [`losses.py`:46](Standalone/losses.py#L46) |
| illumination_smoothness_loss | 0.06 | Aydınlatma haritasını görüntü kenarlarına duyarlı düzenler. | [`losses.py`:163](Standalone/losses.py#L163) |

RGB önerilen başlangıç seti ilk üç satır; Spatial son üç satır; birleşik koşu ikisini seçebilir. CLI `--losses` açıkça seçilen terimleri ve katsayıları gerektirir; altı terimin hepsi her çalışmada zorunlu değildir. Gerçek kullanılan değerler protokolde kaydedilir. Diğer ortak kayıplar mevcut olsa da bu üç deneyin motoru yalnız bu altı anahtarı kabul eder.

Varsayılanlar: [`tapetum_pipeline.py`:41](Common/tapetum_pipeline.py#L41); objective: [`tapetum_pipeline.py`:75](Common/tapetum_pipeline.py#L75); aktif ağlar: [`swap_stable.py`:42](Common/swap_stable.py#L42); düzeltme: [`swap_stable.py`:48](Common/swap_stable.py#L48).

## Ana güncel 5.3: Tapetum ve refinement ayrı ayrı eğitilir

Güncel RetinexNet-Dataset ve eğitilmiş dondurulmuş 3C DecomNet kullanılır.
Özgün native checkpoint kimliğinin bir parçası olan RelightNet ağırlığı
doğrulanır fakat RelightNet **çalıştırılmaz**. 5.2 refinement ağırlıkları kullanılmaz.

1. **Tapetum:** RGB, Spatial ve Both ayrı ayrı yalnız Tapetum olarak sıfırdan 100 epoch öğrenir.
   `T∈[0,1]`, yalnız pozitif güçlendirme `Lt=L*(1+D*strength*T)`, 64 özellik
   kanalı ve önceki kol kayıpları. Ham `R*Lt` üzerinde eğitim, kırpılmış
   görüntüyle test; refinement çalışmaz ve parametreleri sayılmaz.
2. **Refinement:** yalnız bu üç deneyden sonra en iyi **Both** Tapetum checkpoint'i aynen yüklenir; DecomNet ve
   Tapetum ağları dondurulur. Sıfırdan 32 genişlikli residual ağ 100 epoch,
   5.2 ile aynı Charbonnier=1 ve SSIM=.35 kaybıyla eğitilir.
   Yedi yardımcı girdi aktiftir: low, reflectance, illumination, Tapetum
   güçlendirilmiş illumination, clean reflectance, clean illumination,
   Wiener structure. Sabit sıra 18 yardımcı RGB + 3 base RGB + 1 HF kanalıdır.
3. Her aşamanın ortak RGB çıktı metrikleri ayrı değerlendirilir; dört koşunun
   kalite tablosu, ayrı parametre tablosu ve birleşik modelin refinement katkısı
   üretilir. Baştan sona birlikte eğitilen RetinexTapetum ayrı bir deneydir;
   projenin ortak değerlendirme yöntemiyle kıyaslanır.

Kodda `current.py:predict` ilk aşamada refinement'ı tamamen atlar;
`stage_config/train` eğitilen ağları belirler; `main` sıfırdan refiner
   oluşturur; `evaluate/compare` ayrı sonuçları ve önceki checkpoint özetini
   doğrular. Pozitif Tapetum mimarisi ve değişmeyen Wiener rehberi,
   `current_fixed.py:make_positive` ve doğrulanmış kaynaktan alınır.
   Eğitilmiş native modelin kökeni RetinexNet'tir.

```bash
python current.py --mode rgb --stage tapetum --train --test \
  --dataset DATASET --frozen NATIVE_CHECKPOINTS \
  --cache CACHE --models NEW_MODEL_ROOT --output NEW_RESULT_ROOT
# Önce --mode spatial --stage tapetum, sonra --mode both --stage tapetum.
# Refinement yalnız birleşik Both için:
python current.py --mode both --stage refinement --train --test \
  --dataset DATASET --frozen NATIVE_CHECKPOINTS \
  --cache CACHE --models NEW_MODEL_ROOT --output NEW_RESULT_ROOT
python compare_primary.py --output NEW_RESULT_ROOT
```

Varsayılan: her aşama 100 epoch, Tapetum genişlik 64, refiner genişlik 32,
crop 96, batch 16, seed 42, Tapetum LR .0001 ve refinement LR .001.
`--stage tapetum` veya `--stage refinement` yalnız ilgili aşamayı çalıştırır
(ikincisi uyumlu tamamlanmış Tapetum checkpoint'i ister). Tamamlanmış uyumlu
sonuç korunur; checkpoint sadece aynı protokolle sürdürülür. Sonuçlar:
`rgb-tapetum/`, `spatial-tapetum/`, `both-tapetum/`, `both-refinement/`. Her aşama için görüntüler, kalite CSV,
parametre sayısı ve kaynak/kayıt doğrulaması saklanır. Karşılaştırmada
`quality.csv`, `parameters.csv`, `refinement_contribution.csv` ayrıdır.
Hız/FPS kalite tablosunda bulunmaz; ayrı ölçülür.
Eski altı-koşulu isteğe bağlı deney için `current.py --compare` ayrı sonuç kökünde kullanılabilir.
`python -m unittest test_current test_compare_primary` ve `python smoke_current.py` aşama ayrımını
ve izole sentetik gerçek eğitim/test kayıtlarını doğrular.

## İsteğe bağlı sabit Wiener tanı deneyi (ana 5.3 deneyi değildir)

`current_fixed.py` yalnız ayrı bir sabit refiner tanı deneyi için kullanılır; yukarıdaki tarihsel işaretli, Low +
Structure deneyinden farklıdır. Güncel 5.1 RetinexNet-3C ve 5.2 eğitilmiş
22 giriş kanallı Wiener checkpoint'leri doğrudan kullanılır. Seçili
yardımcı girdiler, refiner genişliği, Wiener ayarları ve ağırlıkları kayıt
meta verilerinden okunur; yedi seçili girişin tamamı desteklenir. Kaynak,
eğitim bölmesi, checkpoint parça özetleri ve refiner ağırlıkları doğrulanır.
Tapetum için yalnız DecomNet geri yüklenir. Önceden kaydedilmiş test çıktısı
gerekmez. Güncel kaynak dosyaları ve ortak değerlendirici `Current/` altında
birebir korunmuştur; manifestte kaynak özetleri bulunur.

- `current_fixed.py:make_positive`: tarihsel işaretli tanh yerine RGB sigmoid
  `T∈[0,1]`; `L_t=L*(1+D*strength*T)`. Spatial-only deneyinde `T=1`;
  RGB-only deneyinde güç 1 sabittir, ikili deneyde iki kol öğrenir.
  Aydınlatma bastırılmaz. Varsayılan özellik genişliği 64, tarihsel aşamalı
  uzamsal üst sınır 1,35 olarak korunur.
- `current_fixed.py:validated_checkpoint`, `FrozenDecom`: DecomNet ve güncel
  5.2 Wiener refiner dondurulur. RelightNet yerine Tapetum kullanılır;
  refiner'ın seçilmiş relit girişi de Tapetum L_t olur. Girdi sırası,
  Wiener ayarları ve ağırlıklar değiştirilmez.
- `current_fixed.py:evaluate`: bütün görüntü adları desteklenir, ortak RGB çıktı
  ölçüm protokolü kullanılır. Aynı test kümesinde dondurulmuş 3C+Wiener
  baseline da yeniden değerlendirilir. Eski işaretli model ve kayıtlar
  değiştirilmez.

Varsayılan crop 96, batch 16, epoch 100, seed 42; crop/batch/seed 5.2 ile
uyumlu olmalıdır. Yeni model ve sonuç klasörleri seçin; örnek:

```bash
python current_fixed.py --mode rgb --train --test \
  --dataset DATASET --frozen NATIVE_CHECKPOINTS --refiner WIENER_CHECKPOINTS \
  --cache CACHE --models NEW_MODEL_ROOT --output NEW_RESULT_ROOT
# Aynısını --mode spatial ve --mode both ile çalıştırın.
python current_fixed.py --mode baseline --test \
  --dataset DATASET --frozen NATIVE_CHECKPOINTS --refiner WIENER_CHECKPOINTS \
  --cache CACHE --models NEW_MODEL_ROOT --output NEW_RESULT_ROOT
python current_fixed.py --compare --output NEW_RESULT_ROOT
```

Varsayılan PSNR, SSIM, LPIPS, NIQE, BRISQUE, PI, LOE, dört gürültü ölçüsü
ve görsel çıktılardır. `--metrics` ile ortak alt küme seçilebilir; hız
(`performance`) ayrıca aynı donanımda ölçülmelidir. Referanssız ölçümler
için `pyiqa` gerekir. Çıktı: `Images/<key>/`, `per_image.csv`,
`summary.csv`, `protocol.json`. Karşılaştırma veri ve dondurulmuş
checkpoint kimliğini doğrular; mevcut sonuç üstüne yazılmaz.

Doğrulama: `python -m unittest test_current_fixed` pozitif güçlendirmeyi, yedi
yardımcı girdinin sırasını, aktif gradyanı ve sabit refiner ağırlıklarını test
eder. `python smoke_current_fixed.py` sıfırdan izole sentetik veri ve gerçek
checkpoint üreterek dört değerlendirme çalıştırır. CPU testi TF 2.16.2 /
PyTorch 2.2.2 ile başarılıdır; pozitif aralık, bastırmama ve ortak karşılaştırma
doğrulanmıştır. Baseline PNG'leri ve PSNR, SSIM, LOE, nihai gürültü ve parametre
sayıları bağımsız güncel 5.2 değerlendiricisiyle birebir eşleşmiştir.
LPIPS/NIQE/BRISQUE/PI, tam veri seti ve GPU bu testte denenmemiştir.

### 5.3 v2: Toplamsal aydınlatma
Sabit DecomNet, aynı 64 kanal ve kayıp ağırlıkları. RGB ve uzamsal sigmoid çıktıları [0,1], kanal başına D=1−L; Λ=H⊙D ve L_t=L+Λ⊙T. λ_max yok. RGB-only H=1; Spatial-only T=1. Yeni kayıt yolu Staged-Additive-Headroom-Fresh-Refinement-v2. Eski v1 ağırlıkları ve sonuçlarıyla karıştırılmaz. Visuals ve NPY ara haritaları T, H, D, Λ ve Tapetum artışını gösterir.
