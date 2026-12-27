# @title RetinexNet — Tam DecomNet + RelightNet Eğitim ve Test
DATASET="UHD-LL down4" # @param ["LOL-v1", "LOL-v2 / Real_captured", "LOL-v2 / Synthetic", "UHD-LL down4", "UHD-LL 4K", "LSRW / Huawei", "LSRW / Nikon", "LoLI-Street"]
EXPERIMENT="full-20261226-v1" # @param {type:"string"}
EPOCHS_DECOM=120 # @param {type:"integer"}
EPOCHS_RELIGHT=120 # @param {type:"integer"}
BATCH_SIZE=16 # @param {type:"integer"}
CROP_SIZE=48 # @param {type:"integer"}
LEARNING_RATE=0.001 # @param {type:"number"}
SEED=42 # @param {type:"integer"}
SAVE_TO_DRIVE=True # @param {type:"boolean"}
RUN_TRAIN=False # @param {type:"boolean"}
RUN_TEST=True # @param {type:"boolean"}
CHANNELS=1
from pathlib import Path
import sys, subprocess, os, hashlib, urllib.request, importlib.util, importlib.metadata
from google.colab import drive
from IPython.display import display, Image as DisplayImage
root=Path('/content/Retinex-Tapetum-2026')
drive_root=Path('/content/drive/MyDrive')
parts=DATASET.split(' / ')
if not EXPERIMENT or '/' in EXPERIMENT or EXPERIMENT in ('.','..'): raise ValueError('Geçerli deney adı seçin.')
dataset=root.joinpath('datasets',*parts)
for split in ('Train','Test'):
    for role in ('Low','Normal'):
        folder=dataset/split/role
        if not folder.is_dir() or not any(folder.iterdir()):
            raise FileNotFoundError(f'{folder} hazır değil. Önce 2. Dataset Manager ile veriyi Colab’a alın.')
print('Hazır veri kümesi:',dataset,flush=True)
if SAVE_TO_DRIVE and not drive_root.is_dir():
    drive.mount('/content/drive')
source=root/'source'/'Tests'/'6-RetinexNet-Full'/'workflow.py'
source.parent.mkdir(parents=True,exist_ok=True)
url='https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source/Retinex-3C/workflow.py'
expected='d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890'
if not source.exists() or hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
    with urllib.request.urlopen(url,timeout=60) as response: payload=response.read()
    if hashlib.sha256(payload).hexdigest()!=expected: raise ValueError('Kod özeti eşleşmedi.')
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
base=drive_root/'Retinex-Tapetum-2026' if SAVE_TO_DRIVE else root
model=base.joinpath('models','RetinexNet-Full',*parts,EXPERIMENT)
output=base.joinpath('tests','1-RetinexNet-Full',*parts,EXPERIMENT)
cmd=[sys.executable,'-u',str(source),'--dataset',str(dataset),'--model-root',str(model),'--output',str(output),'--upstream-cache',str(source.parent/'upstream'/'model.py'),'--epochs-decom',str(EPOCHS_DECOM),'--epochs-relight',str(EPOCHS_RELIGHT),'--batch',str(BATCH_SIZE),'--crop',str(CROP_SIZE),'--lr',str(LEARNING_RATE),'--seed',str(SEED),'--channels',str(CHANNELS),'--resume']
def run_live(command, stage):
    print(f'Başlıyor: {stage}', flush=True)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
        code=process.wait()
    if code:
        raise subprocess.CalledProcessError(code,command)
    print(f'Tamamlandı: {stage}', flush=True)
# Yalnız test sonu cihaz metadata uyumluluğu; sabit kaynak ve bilimsel protokol değişmez.
test_adapter = '''import sys
from pathlib import Path
source = Path(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path.insert(0, str(source.parent))
code = source.read_text()
assert code.count("v.physical_device_desc") == 1
code = code.replace("v.physical_device_desc", "getattr(v, 'physical_device_desc', None)")
exec(compile(code, str(source), 'exec'), {'__name__':'__main__', '__file__':str(source)})
'''
if RUN_TRAIN or RUN_TEST:
    if RUN_TRAIN and subprocess.run(['nvidia-smi'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0: raise RuntimeError('GPU bağlanmalı; CPU üzerinde uzun eğitim başlatılmadı.')
    if importlib.util.find_spec('tf_keras') is None:
        tfversion=importlib.metadata.version('tensorflow').split('.')
        run_live([sys.executable,'-m','pip','install','tf-keras=='+'.'.join(tfversion[:2])+'.*'],'TensorFlow uyumluluğu')
    run_live(cmd+['--smoke'],'Ağ doğrulaması')
    if RUN_TRAIN: run_live(cmd+['--train'],'Eğitim: DecomNet + RelightNet')
    if RUN_TEST:
        from datetime import datetime
        out_arm=output/f'RetinexNet-{CHANNELS}C'
        if not (model/f'RetinexNet-{CHANNELS}C'/'complete.json').is_file(): raise FileNotFoundError('Tam eğitim kaydı yok; test yapılmadı.')
        if out_arm.exists() and not (out_arm/'complete.json').is_file():
            backup=out_arm.with_name(out_arm.name+'-incomplete-backup-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
            out_arm.rename(backup)
            print('Yarım test klasörü korundu:',backup,flush=True)
        if not (out_arm/'complete.json').is_file(): run_live([sys.executable,'-u','-c',test_adapter,*cmd[2:],'--test'],'Test')
        else: print('Bu yeni deneyin test çıktısı zaten tamamlanmış.')
    print('Tamamlanan model:',model, 'Test:',output,flush=True)
else: print('Hazır. Eğitim ve test kutularını seçin.')
