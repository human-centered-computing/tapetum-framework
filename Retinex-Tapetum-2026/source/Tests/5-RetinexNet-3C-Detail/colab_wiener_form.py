# @title 6.2 — RetinexNet-3C Wiener rehberli artık iyileştirme
# @markdown **Temel girdi:** Tam RetinexNet-3C Enhancement RGB. Yedi ek bilgi, iki kayıp ve tüm test metrikleri seçilebilir. Tapetum yok; DecomNet + RelightNet sabit.
DATASET = "UHD-LL down4" # @param ["LOL-v1","LOL-v2 / Real_captured","LOL-v2 / Synthetic","UHD-LL down4","UHD-LL 4K","LSRW / Huawei","LSRW / Nikon","LoLI-Street"]
FULL_EXPERIMENT = "full-20261226-v1" # @param {type:"string"}
EXPERIMENT = "wiener-residual-v1" # @param {type:"string"}
EPOCHS = 120 # @param {type:"integer"}
BATCH = 16 # @param {type:"integer"}
CROP = 48 # @param {type:"integer"}
LR = 0.001 # @param {type:"number"}
SEED = 42 # @param {type:"integer"}
WIDTH = 32 # @param {type:"integer"}
WIENER_WINDOW = 3 # @param {type:"integer"}
WIENER_STRENGTH = 1.0 # @param {type:"number"}
HF_POOL = 15 # @param {type:"integer"}
# @markdown **Ek bilgiler — seçilmeyen girişler sıfırla nötrlenir; temel RetinexNet-3C sonucu sabittir.**
INPUT_LOW = True # @param {type:"boolean"}
INPUT_REFLECTANCE = False # @param {type:"boolean"}
INPUT_ILLUMINATION = False # @param {type:"boolean"}
INPUT_RELIT = False # @param {type:"boolean"}
INPUT_CLEAN_REFLECTANCE = False # @param {type:"boolean"}
INPUT_CLEAN_ILLUMINATION = False # @param {type:"boolean"}
INPUT_STRUCTURE = False # @param {type:"boolean"}
# @markdown **Kayıp fonksiyonları — eğitimde seçilenler uygulanır, aynı ayarlar testte doğrulanır.**
CHARBONNIER = True # @param {type:"boolean"}
# @markdown Piksel ve renk hatalarını azaltır.
CHAR_WEIGHT = 1.0 # @param {type:"number"}
SSIM = True # @param {type:"boolean"}
# @markdown Yapısal benzerliği korumayı hedefler.
SSIM_WEIGHT = 0.35 # @param {type:"number"}
# @markdown **Metrikler — normal referansa karşı başlangıç ve artık ağ sonucu.**
PSNR = True # @param {type:"boolean"}
SSIM_METRIC = True # @param {type:"boolean"}
LPIPS = True # @param {type:"boolean"}
NOISE = True # @param {type:"boolean"}
VISUAL = True # @param {type:"boolean"}
PERFORMANCE = True # @param {type:"boolean"}
SAVE_TO_DRIVE = True # @param {type:"boolean"}
RUN_TRAIN = False # @param {type:"boolean"}
RUN_TEST = False # @param {type:"boolean"}
RUN_COMPARISON = False # @param {type:"boolean"}
from pathlib import Path
import subprocess,sys,json,hashlib
base=Path('/content/Retinex-Tapetum-2026')
drive=Path('/content/drive/MyDrive/Retinex-Tapetum-2026')
parts=DATASET.split(' / ')
dataset=base/'datasets'/Path(*parts)
source=base/'source'/'Tests'/'5-RetinexNet-3C-Detail'
full_code=base/'source'/'Tests'/'6-RetinexNet-Full'
frozen=drive/'models'/'RetinexNet-Full'/Path(*parts)/FULL_EXPERIMENT/'RetinexNet-3C'
storage=drive if SAVE_TO_DRIVE else base
inputs=[k for k,v in [('low',INPUT_LOW),('reflectance',INPUT_REFLECTANCE),('illumination',INPUT_ILLUMINATION),('relit',INPUT_RELIT),('clean-reflectance',INPUT_CLEAN_REFLECTANCE),('clean-illumination',INPUT_CLEAN_ILLUMINATION),('structure',INPUT_STRUCTURE)] if v]
identity=dict(inputs=inputs,epochs=EPOCHS,batch=BATCH,crop=CROP,lr=LR,seed=SEED,width=WIDTH,window=WIENER_WINDOW,strength=WIENER_STRENGTH,pool=HF_POOL,char=CHAR_WEIGHT if CHARBONNIER else 0,ssim=SSIM_WEIGHT if SSIM else 0,full=FULL_EXPERIMENT)
run_id=EXPERIMENT+'__'+('-'.join(inputs) or 'base-only')+'__'+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
model_root=storage/'models'/'RetinexNet-3C-Wiener-Residual'/Path(*parts)/run_id
metrics=[k for k,v in [('psnr',PSNR),('ssim',SSIM_METRIC),('lpips',LPIPS),('noise',NOISE),('performance',PERFORMANCE),('visual',VISUAL)] if v]
out=storage/'tests'/'2-Wiener-Residual'/Path(*parts)/run_id/('test-'+'-'.join(metrics))
print('Seçili deney:',run_id,'\nAğırlıklar:',model_root,'\nTest:',out,flush=True)
if RUN_TRAIN or RUN_TEST or RUN_COMPARISON:
    for name in (FULL_EXPERIMENT,EXPERIMENT):
        if not name or name in ('.','..') or '/' in name or '\\' in name:raise ValueError('Geçerli deney adı girin.')
    from google.colab import drive as colab_drive
    if not drive.is_dir():colab_drive.mount('/content/drive')
    if not (frozen/'complete.json').is_file():raise FileNotFoundError('Önce tam RetinexNet-3C eğitimi bitmeli.')
    if not (source/'wiener_workflow.py').is_file():raise FileNotFoundError('6.2 yeni kaynak kodunu Colab source altına alın.')
    cmd=[sys.executable,'-u',str(source/'wiener_workflow.py'),'--dataset',str(dataset),'--frozen-model',str(frozen),
          '--upstream-cache',str(full_code/'upstream'/'model.py'),'--model-dir',str(model_root),'--output',str(out),
          '--modes','wiener-hf','--inputs',*inputs,'--epochs',str(EPOCHS),'--batch',str(BATCH),'--crop',str(CROP),'--lr',str(LR),
          '--seed',str(SEED),'--width',str(WIDTH),'--pool',str(HF_POOL),'--window',str(WIENER_WINDOW),'--strength',str(WIENER_STRENGTH),
          '--w-char',str(CHAR_WEIGHT if CHARBONNIER else 0),'--w-ssim',str(SSIM_WEIGHT if SSIM else 0),'--metrics',*metrics]
    if (RUN_TEST or RUN_COMPARISON) and not metrics:raise ValueError('En az bir test ölçütü seçin.')
    if RUN_TRAIN:cmd.append('--smoke')
    for flag,on in [('--train',RUN_TRAIN),('--test',RUN_TEST),('--compare',RUN_COMPARISON)]:
        if on:cmd.append(flag)
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
        for line in proc.stdout:print(line,end='',flush=True)
        if proc.wait():raise RuntimeError('6.2 işlemi başarısız; logları kontrol edin.')
else:print('6.2 hazır. Eğitim/Test/Comparison kutularını seçin. Çalışan 6.1 eğitimi etkilenmez.')
