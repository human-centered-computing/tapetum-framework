# @title RetinexNet ve RetinexNet 3C — İyileştirme Sonuçlarının Karşılaştırılması
DATASET="UHD-LL down4" # @param ["LOL-v1", "LOL-v2 / Real_captured", "LOL-v2 / Synthetic", "UHD-LL down4", "UHD-LL 4K", "LSRW / Huawei", "LSRW / Nikon", "LoLI-Street"]
EXPERIMENT="full-20261226-v1" # @param {type:"string"}
SAVE_TO_DRIVE=True # @param {type:"boolean"}
# @markdown **Referanslı kalite metrikleri: normal ışıklı görüntüye göre final enhancement.**
# @markdown PSNR ↑ — Piksel hatasından dB benzerlik; yüksek daha iyi.
CALCULATE_PSNR=True # @param {type:"boolean"}
# @markdown SSIM ↑ — Yerel yapı, parlaklık ve kontrast benzerliği; yüksek daha iyi.
CALCULATE_SSIM=True # @param {type:"boolean"}
# @markdown LPIPS ↓ — Derin özelliklerle algısal uzaklık; düşük daha iyi.
CALCULATE_LPIPS=True # @param {type:"boolean"}
# @markdown **Referanssız gürültü göstergesi: ortak Low girdisinde en düz %20 bölge, 15×15 yerel ortalamaya göre göreceli luminans RMS. 7 piksel sınır hariç. Düşük daha iyi; doğrudan fiziksel gürültü/renk gürültüsü ölçümü değil.**
# @markdown Yansıma gürültüsü ↓ — R bileşeninde göreceli dalgalanma.
CALCULATE_REFLECTANCE_NOISE=True # @param {type:"boolean"}
# @markdown Aydınlatma gürültüsü ↓ — İlk L bileşenindeki göreceli dalgalanma.
CALCULATE_ILLUMINATION_NOISE=True # @param {type:"boolean"}
# @markdown İyileştirilmiş aydınlatma gürültüsü ↓ — RelightNet çıkışındaki göreceli dalgalanma.
CALCULATE_RELIT_NOISE=True # @param {type:"boolean"}
# @markdown Son görüntü gürültüsü ↓ — R×L_enhanced sonucundaki göreceli dalgalanma.
CALCULATE_ENHANCED_NOISE=True # @param {type:"boolean"}
# @markdown Görsel: 1C ve 3C için Input | Illumination | Reflectance | Enhanced | Normal.
VISUAL_COMPARISON=True # @param {type:"boolean"}
# @markdown Performans: parametre, eğitim süresi, aynı cihazda batch=1 çıkarım süresi (ısınma sonrası, dosya işlemleri hariç) ve FPS.
MEASURE_PERFORMANCE=True # @param {type:"boolean"}
SHOW_IMAGES=3 # @param {type:"integer"}
IMAGE_ID="741_uhd_ll" # @param {type:"string"}
RUN_COMPARISON=True # @param {type:"boolean"}
# @markdown Yalnız seçilen metrikler yeniden hesaplanır. Aynı tensörlerin geçerli mevcut metrikleri korunur. + kalite iyileşmesi, − kötüleşme. Performans farkı ayrıca 3C eksi 1C.
from pathlib import Path
import sys, subprocess, hashlib, urllib.request, importlib.util
from google.colab import drive
from IPython.display import display, Image
import pandas as pd
root=Path('/content/Retinex-Tapetum-2026')
drive_root=Path('/content/drive/MyDrive')
if SAVE_TO_DRIVE and not drive_root.is_dir(): drive.mount('/content/drive')
base=drive_root/'Retinex-Tapetum-2026' if SAVE_TO_DRIVE else root
parts=DATASET.split(' / ')
model=base.joinpath('models','RetinexNet-Full',*parts,EXPERIMENT)
output=base.joinpath('tests','1-RetinexNet-Full',*parts,EXPERIMENT)
source=root/'source'/'Tests'/'6-RetinexNet-Full'/'workflow.py'
expected='d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890'
if RUN_COMPARISON:
    if not all((output/f'RetinexNet-{c}C'/'complete.json').is_file() for c in (1,3)): raise FileNotFoundError('Önce 1C ve 3C tam model testlerini tamamlayın.')
    if not source.exists() or hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
        source.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen('https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source/Retinex-3C/workflow.py',timeout=60) as r: payload=r.read()
        if hashlib.sha256(payload).hexdigest()!=expected: raise ValueError('Kod hash eşleşmedi.')
        source.write_bytes(payload)
    # Pin the byte-identical original RetinexNet model in this same GitHub commit.
    upstream_cache=source.parent/'upstream'/'model.py'
    upstream_expected='a53c8aea6e7129ff5ec076e7391fc33120c05554b826fad1881f844bfe4dac31'
    if not upstream_cache.is_file():
        with urllib.request.urlopen('https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source/Retinex-3C/upstream_model.py',timeout=60) as response: upstream_payload=response.read()
        if hashlib.sha256(upstream_payload).hexdigest()!=upstream_expected: raise ValueError('Upstream SHA mismatch.')
        upstream_cache.parent.mkdir(parents=True,exist_ok=True); upstream_cache.write_bytes(upstream_payload)
    if hashlib.sha256(upstream_cache.read_bytes()).hexdigest()!=upstream_expected: raise ValueError('Existing upstream source differs; preserve it and select a clean runtime.')
    print('Verified immutable GitHub source.', flush=True)
    chosen=[name for name,on in [('psnr',CALCULATE_PSNR),('ssim',CALCULATE_SSIM),('lpips',CALCULATE_LPIPS),('reflectance-noise',CALCULATE_REFLECTANCE_NOISE),('illumination-noise',CALCULATE_ILLUMINATION_NOISE),('relit-noise',CALCULATE_RELIT_NOISE),('enhanced-noise',CALCULATE_ENHANCED_NOISE),('visual',VISUAL_COMPARISON),('performance',MEASURE_PERFORMANCE)] if on]
    if not chosen: raise ValueError('En az bir karşılaştırma seçin.')
    if CALCULATE_LPIPS and importlib.util.find_spec('lpips') is None: subprocess.run([sys.executable,'-m','pip','install','-q','lpips'],check=True)
    subprocess.run([sys.executable,'-u',str(source),'--dataset',str(root.joinpath('datasets',*parts)),'--model-root',str(model),'--output',str(output),'--upstream-cache',str(source.parent/'upstream'/'model.py'),'--compare','--metrics',*chosen],check=True)
    comp=output/'Comparison'
    for filename in ['mean_improvement.csv','performance.csv']:
        if (comp/filename).exists(): display(pd.read_csv(comp/filename))
    if VISUAL_COMPARISON:
        image=comp/'Visuals'/(IMAGE_ID.casefold()+'.png')
        if image.is_file(): display(Image(filename=str(image)))
        for image in sorted((comp/'Visuals').glob('*.png'))[:SHOW_IMAGES]: display(Image(filename=str(image)))
    print('Sonuçlar:',comp)
else: print('Karşılaştırma hazır; seçimleri işaretleyip çalıştırın.')
