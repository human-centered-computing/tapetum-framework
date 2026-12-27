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
