# @title 5.3.3 RetinexNet 3C + RGB ve Uzamsal Tapetum + Sabit Refinement
DATASET = "UHD-LL down4" # @param ["UHD-LL down4"]
EXPERIMENT = "5.3-tapetum-swap-v2" # @param {type:"string"}
EPOCHS = 120 # @param {type:"integer"}
LEARNING_RATE = 0.0001 # @param {type:"number"}
RGB_CHARBONNIER = True # @param {type:"boolean"}
RGB_CHARBONNIER_WEIGHT = 1.0 # @param {type:"number"}
RGB_SSIM = True # @param {type:"boolean"}
RGB_SSIM_WEIGHT = 0.35 # @param {type:"number"}
RGB_CHROMA = True # @param {type:"boolean"}
RGB_CHROMA_WEIGHT = 0.12 # @param {type:"number"}
LUMINANCE_CHARBONNIER = True # @param {type:"boolean"}
LUMINANCE_CHARBONNIER_WEIGHT = 1.0 # @param {type:"number"}
LUMINANCE_SSIM = True # @param {type:"boolean"}
LUMINANCE_SSIM_WEIGHT = 0.35 # @param {type:"number"}
ILLUMINATION_SMOOTHNESS = True # @param {type:"boolean"}
ILLUMINATION_SMOOTHNESS_WEIGHT = 0.06 # @param {type:"number"}
METRIC_PSNR = True # @param {type:"boolean"}
METRIC_SSIM = True # @param {type:"boolean"}
METRIC_LPIPS = True # @param {type:"boolean"}
METRIC_NOISE = True # @param {type:"boolean"}
METRIC_PERFORMANCE = True # @param {type:"boolean"}
METRIC_VISUAL = True # @param {type:"boolean"}
RUN_TRAIN = True # @param {type:"boolean"}
RUN_TEST = True # @param {type:"boolean"}
SAVE_TO_DRIVE = True # @param {type:"boolean"}

from pathlib import Path
import hashlib, json, sys, subprocess, importlib.util, importlib.metadata, urllib.request
from google.colab import drive as colab_drive

if RUN_TRAIN or RUN_TEST:
    print('Başlangıç: Drive bağlantısı ve çalışma ortamı kontrol ediliyor.', flush=True)
    if not Path('/content/drive/MyDrive').is_dir():
        colab_drive.mount('/content/drive')
    root=Path('/content/drive/MyDrive/Retinex-Tapetum-2026')
    local=Path('/content/Retinex-Tapetum-2026')
    storage=root if SAVE_TO_DRIVE else local
    if not EXPERIMENT or EXPERIMENT in ('.','..') or '/' in EXPERIMENT or chr(92) in EXPERIMENT:
        raise ValueError('Geçersiz deney adı')
    if EXPERIMENT == '5.3-tapetum-swap-v1':
        raise ValueError('v1 korunmalıdır; yeni kaynak v2 ile çalıştırılır.')
    rev='45cf011c3b3f0542cee3b44e76e22eb3638c8e7a'
    source=local/f'5.3-source-canonical-{rev[:12]}'/'source'
    runtime=local/f'5.3-runtime-v2-{rev[:12]}'/'source'
    raw='https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source/'
    expected={
            "Retinex-3C/workflow.py": "d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890",
            "Retinex-3C/upstream_model.py": "a53c8aea6e7129ff5ec076e7391fc33120c05554b826fad1881f844bfe4dac31",
            "Retinex-3C-Refinement/wiener_workflow.py": "218cb52bc2105d1bd88059689414f2f34ae48207f2f2e01d7f657a72e66014a9",
            "Retinex-3C-Refinement/wiener_residual.py": "9365cbd6fe72919b06a8a0b4b1922452742fc6257ee84dbd44423c8448d9090d",
            "Retinex-3C-Refinement-Tapetum-Common/launcher.py": "6a3aba79cb13b31c2661c8dce73478fb9374bf1a4d1934a4328e59b3633c9b95",
            "Retinex-3C-Refinement-Tapetum-Common/swap_stable.py": "44f2ae2cd7d8bb777b00e713fa1aa00ef4f3ca980e814d1a04b230cd248d0e41",
            "Retinex-3C-Refinement-Tapetum-Common/tapetum_pipeline.py": "b7d1d155cecde3c0c8e414bfa596ced494a0494639c25f2a2794410dfb4446db",
            "Retinex-3C-Refinement-Tapetum-RGB-Spatial/workflow.py": "ade69b2576e1b913c8d4f22ae7a41c1c12c39062013762bb7d2500657a11af82",
            "model.py": "fa185998e38499d9470cd91b4858842e38b65fd6d44b6a7e501e0c6964ef3815",
            "model_signed.py": "69b82572c6d1ff9784b7e1f2d06732902af1c8bc13ef673ef016749f915763f4",
            "model_refinement.py": "2d3054a81de3bc17f851984b8de9ad1d6cead07a6de9d8ddababc42776234b41",
            "losses.py": "50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6",
            "config.py": "d9dfabf0be599ba647637e33d54672aeb0a128a7ceb6c09780121d43f4447fc2"
    }
    print('Sabit GitHub kaynakları SHA256 ile doğrulanıyor.', flush=True)
    for i,(rel,digest) in enumerate(expected.items(),1):
        dest=source/rel
        if not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest()!=digest:
            with urllib.request.urlopen(raw+rel,timeout=60) as response:
                data=response.read()
            if hashlib.sha256(data).hexdigest()!=digest:
                raise ValueError('Kaynak SHA uyuşmuyor: '+rel)
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(data)
        print(f'[{i}/{len(expected)}] Doğrulandı: {rel}',flush=True)
    print('Veri seti ve önceki deney kayıtları belirleniyor.',flush=True)
    dataset=local/'datasets'/DATASET
    if not (dataset/'Train').is_dir(): dataset=root/'datasets'/DATASET
    frozen=root/'models'/'RetinexNet-Full'/DATASET/'full-20261226-v1'/'RetinexNet-3C'
    refiner=root/'models'/'RetinexNet-3C-Wiener-Residual'/DATASET/'wiener-residual-v1__low-structure__ee0e9e947ad2'/'wiener-hf'
    native_test=root/'tests'/'1-RetinexNet-Full'/DATASET/'full-20261226-v1'/'RetinexNet-3C'
    baseline=root/'tests'/'2-Wiener-Residual'/DATASET/'wiener-residual-v1__low-structure__ee0e9e947ad2'/'test-psnr-ssim-lpips-noise-performance-visual'/'wiener-hf'
    upstream=source/'Retinex-3C'/'upstream_model.py'
    output=storage/'tests'/'5.3-Tapetum-Swap'/DATASET/EXPERIMENT
    models=storage/'models'/'5'/'Retinex-3C-Refinement-Tapetum-RGB-Spatial'/DATASET/'checkpoints'/EXPERIMENT
    cache=local/'cache'/'5.3-frozen-decom'
    print('Checkpoint:', models, '\nSonuç:', output, flush=True)
    cmd=[sys.executable,'-u',str(source/'Retinex-3C-Refinement-Tapetum-RGB-Spatial/workflow.py'),'--runtime-root',str(runtime),'--dataset',str(dataset),'--frozen',str(frozen),'--refiner',str(refiner),'--native-test',str(native_test),'--baseline',str(baseline),'--upstream',str(upstream),'--cache',str(cache),'--models',str(models),'--output',str(output)]
    if RUN_TRAIN and importlib.util.find_spec('tf_keras') is None:
        print('TensorFlow Keras bağımlılığı hazırlanıyor.', flush=True)
        tf_version=importlib.metadata.version('tensorflow').split('.')
        subprocess.run([sys.executable,'-m','pip','install','-q','tf-keras=='+'.'.join(tf_version[:2])+'.*'],check=True)
    if RUN_TEST and METRIC_LPIPS and importlib.util.find_spec('lpips') is None:
        print('LPIPS dependency is being prepared.',flush=True)
        subprocess.run([sys.executable,'-m','pip','install','-q','lpips==0.1.4'],check=True)
    losses={k:w for k,on,w in [('charbonnier',RGB_CHARBONNIER,RGB_CHARBONNIER_WEIGHT),('ssim',RGB_SSIM,RGB_SSIM_WEIGHT),('chroma',RGB_CHROMA,RGB_CHROMA_WEIGHT),('luminance-charbonnier',LUMINANCE_CHARBONNIER,LUMINANCE_CHARBONNIER_WEIGHT),('luminance-ssim',LUMINANCE_SSIM,LUMINANCE_SSIM_WEIGHT),('illumination-smoothness',ILLUMINATION_SMOOTHNESS,ILLUMINATION_SMOOTHNESS_WEIGHT)] if on}
    metrics=[k for k,on in [('psnr',METRIC_PSNR),('ssim',METRIC_SSIM),('lpips',METRIC_LPIPS),('noise',METRIC_NOISE),('performance',METRIC_PERFORMANCE),('visual',METRIC_VISUAL)] if on]
    if not metrics: raise ValueError('Metrik seçin')
    cmd += ['--epochs',str(EPOCHS),'--lr',str(LEARNING_RATE),'--losses',json.dumps(losses),'--metrics',*metrics]
    if RUN_TRAIN: cmd.append('--train')
    if RUN_TEST: cmd.append('--test')
    print('Sonuç:', output, flush=True)
    print("İşlem başlatılıyor; ilerleme satırları aşağıda.", flush=True)
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
        for line in p.stdout: print(line,end='',flush=True)
        if p.wait(): raise RuntimeError('5.3 işlemi durdu; kayıtlar korunmuştur.')
else: print('Hazır; çalıştırma seçeneklerini seçin.')
