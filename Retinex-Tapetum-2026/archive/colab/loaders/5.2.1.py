# @title Refinement — RetinexNet ve RetinexNet-3C
# @markdown **Dataset**
DATASET="UHD-LL down4" # @param ["LOL-v1", "LOL-v2 / Real_captured", "LOL-v2 / Synthetic", "UHD-LL down4", "UHD-LL 4K", "LSRW / Huawei", "LSRW / Nikon", "LoLI-Street"]
# @markdown **Run refinement training**
RUN_TRAIN=True # @param {type:"boolean"}
# @markdown **Run refinement test**
RUN_TEST=True # @param {type:"boolean"}
# @markdown **Save to Drive**
SAVE_TO_DRIVE=True # @param {type:"boolean"}
# @markdown **Visual comparison**
VISUAL_COMPARISON=True # @param {type:"boolean"}
# @markdown **PSNR**
CALCULATE_PSNR=True # @param {type:"boolean"}
# @markdown **SSIM**
CALCULATE_SSIM=True # @param {type:"boolean"}
# @markdown **LPIPS**
CALCULATE_LPIPS=True # @param {type:"boolean"}
# @markdown **Output root**
OUTPUT_ROOT="/content/Retinex-Tapetum-2026/tests/4-Refinement" # @param {type:"string"}
# @markdown **Drive output root**
DRIVE_OUTPUT_ROOT="/content/drive/MyDrive/Retinex-Tapetum-2026/tests/4-Refinement" # @param {type:"string"}
# @markdown İki model sırayla çalışır. Eğitim yalnız Train kümesinde ve sabit ayrıştırma ağırlıklarıyla yapılır. Hedef özgün düşük ışıklı giriş (renk/yeniden inşa düzeltmesi); normal ışık enhancement deneyi ayrı tutulur.
from pathlib import Path
import hashlib, urllib.request, runpy

if RUN_TRAIN or RUN_TEST:
    source = Path('/content/Retinex-Tapetum-2026/pinned-source/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Refinement/colab_workflow.py')
    expected = '3ebb9fbc6032936d59ee3cb6e44a8699fa50fc1eb31d3a59616338a00440fa48'
    print('Kaynak doğrulanıyor: Retinex-Refinement/colab_workflow.py', flush=True)
    if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        with urllib.request.urlopen('https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source/Retinex-Refinement/colab_workflow.py', timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('Kaynak SHA uyuşmuyor.')
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(data)
    selections = {k: globals()[k] for k in ["DATASET","RUN_TRAIN","RUN_TEST","SAVE_TO_DRIVE","VISUAL_COMPARISON","CALCULATE_PSNR","CALCULATE_SSIM","CALCULATE_LPIPS","OUTPUT_ROOT","DRIVE_OUTPUT_ROOT"]}
    print('Refinement iş akışı başlıyor.', flush=True)
    runpy.run_path(str(source), init_globals=selections, run_name='__main__')
else:
    print('Hazır. Eğitim ve test kutularını seçin.')
