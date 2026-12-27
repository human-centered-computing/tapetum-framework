# @title 4.1. RetinexNet — Eğitim ve Test
DATASET="RetinexNet-Dataset" # @param ["RetinexNet-Dataset", "LOL-v1", "LOL-v2 / Real_captured", "LOL-v2 / Synthetic", "UHD-LL down4", "UHD-LL 4K", "LSRW / Huawei", "LSRW / Nikon", "LoLI-Street"]
EPOCHS_DECOM=100 # @param {type:"integer"}
EPOCHS_RELIGHT=100 # @param {type:"integer"}
BATCH_SIZE=16 # @param {type:"integer"}
CROP_SIZE=96 # @param {type:"integer"}
LEARNING_RATE=0.001 # @param {type:"number"}
SEED=42 # @param {type:"integer"}
SAVE_TO_DRIVE=True # @param {type:"boolean"}
RUN_TRAIN=False # @param {type:"boolean"}
RESUME_TRAIN=True # @param {type:"boolean"}
RUN_TEST=False # @param {type:"boolean"}
Üzerine_yaz=False # @param {type:"boolean"}
Eskisini_yedekle=True # @param {type:"boolean"}
OVERWRITE=Üzerine_yaz
BACKUP_OLD=Eskisini_yedekle
# @markdown Overwrite only selected model/dataset; keep dated sibling backup when selected.
# @markdown Author schedule: 0.001 for epochs 1–20, then 0.0001, separately for each stage.
CHANNELS=1
from pathlib import Path
import sys, subprocess, os, hashlib, urllib.request, importlib.util, importlib.metadata, shutil, json, re
from datetime import datetime
from google.colab import drive
from IPython.display import display, Image as DisplayImage
def run_live(command, stage):
    print(f'Başlıyor: {stage}', flush=True)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
        code=process.wait()
    if code:
        raise subprocess.CalledProcessError(code,command)
    print(f'Tamamlandı: {stage}', flush=True)
# The verified scientific workflow is executed with a routing-only adapter.
# Its original __file__ and SHA remain the provenance of the training graph.
def native_adapter(source):
    code=source.read_text()
    changes={
        "a.model_root/f'RetinexNet-{c}C'":"a.model_root",
        "out=a.output/f'RetinexNet-{c}C'":"out=a.output",
        "existing=out.exists()":"existing=(out/'protocol.json').is_file()",
        "for c in (1,3):":"for c in a.channels:",
        "v.physical_device_desc":"getattr(v, 'physical_device_desc', None)",
        "{c}C ":"RetinexNet ",
    }
    counts=[2,1,1,1,1,6]
    for (old,new),count in zip(changes.items(),counts):
        if code.count(old)!=count:raise ValueError('Unexpected pinned workflow routing: '+old)
        code=code.replace(old,new)
    return code

def run_native(source):
    # The subprocess retains the pinned original source path for provenance checks.
    return [sys.executable,'-u','-c',
            "import sys; from pathlib import Path; source=Path(sys.argv[1]); sys.argv=sys.argv[1:]; sys.path.insert(0,str(source.parent)); exec(compile("+repr(native_adapter(source))+",str(source),'exec'),{'__name__':'__main__','__file__':str(source)})",
            str(source)]

# START — Changed by Murat Delen
# Title: Canonical latest folders and transactional replacement
# Description: Preserve old checkpoints/results unless explicitly selected for replacement.
# Train or test into separate sibling staging folders; promote only after completion.
# Previous model and result are moved to dated backups if requested.
def rebase_paths(folder, old, new):
    """Rebase only TensorFlow path metadata, never weight bytes or protocol."""
    if not folder.exists():
        return
    old, new = str(old), str(new)
    for path in [*folder.glob('*/checkpoint'), folder/'complete.json']:
        if not path.is_file(): continue
        body=path.read_text()
        if old in body:
            path.write_text(body.replace(old,new))

def hyperparameters(model_arm, destination, dataset_name):
    """Read actual completed protocol; never infer unknown settings."""
    done=json.loads((model_arm/'complete.json').read_text())
    protocol=done['protocol']
    report={'model':'RetinexNet','channels':protocol['channels'],
            'dataset':dataset_name,'paired_training_fingerprints':protocol['train'],
            'source_commit':'45cf011c3b3f0542cee3b44e76e22eb3638c8e7a',
            'upstream_source':protocol['upstream'],'workflow_sha256':protocol['workflow_sha256'],
            'decom_epochs':protocol['epochs_decom'],'relight_epochs':protocol['epochs_relight'],
            'batch_size':protocol['batch'],'patch_size':protocol['crop'],'seed':protocol['seed'],
            'learning_rate_schedule_per_phase':{'epochs_1_to_20':protocol['lr'],'epochs_21_onwards':protocol['lr']/10},
            'loss':protocol['loss'],'target':protocol['target']}
    if destination != model_arm:
        report['paired_test_fingerprints']=json.loads((destination/'complete.json').read_text())['test']
    mark=destination/'Hyperparameters.json'
    payload=json.dumps(report,ensure_ascii=False,indent=2)
    if mark.exists():
        if json.loads(mark.read_text())!=report:raise ValueError('Existing hyperparameters mismatch')
    else:
        temp=mark.with_suffix('.json.partial');temp.write_text(payload);temp.replace(mark)

def publish_pairs(pairs, backup_old, stamp):
    """All staging directories must be complete; rollback on promotion failure."""
    pairs=[(Path(s) if s is not None else None,Path(t)) for s,t in pairs]
    for src,target in pairs:
        if src is not None and not (src/'complete.json').is_file():
            raise RuntimeError('Staged result incomplete: '+str(src))
        if src is not None and src==target: raise ValueError('Stage equals destination')
        if target.is_symlink() or (src is not None and src.is_symlink()):
            raise ValueError('Symlink destinations are not supported')
        saved=target.with_name(target.name+('-backup-' if backup_old else '-rollback-')+stamp)
        if saved.exists(): raise FileExistsError(saved)
    journal=[]
    try:
        for src,target in pairs:
            saved=target.with_name(target.name+('-backup-' if backup_old else '-rollback-')+stamp)
            prior=False; promoted=False
            record=[src,target,saved,prior,promoted];journal.append(record)
            if target.exists():
                target.rename(saved);record[3]=True
                rebase_paths(saved,target,saved)
            if src is not None:
                src.rename(target);record[4]=True
                rebase_paths(target,src,target)
    except BaseException:
        for src,target,saved,prior,promoted in reversed(journal):
            if promoted:
                rebase_paths(target,target,src);target.rename(src)
            if prior:
                rebase_paths(saved,saved,target);saved.rename(target)
        raise
    for src,target,saved,prior,promoted in journal:
        if prior:
            if backup_old: print('Backup:',saved,flush=True)
            else: shutil.rmtree(saved)
        if src is not None and promoted and src.parent.name.startswith('.pending-'):
            try: src.parent.rmdir()
            except OSError: pass
# END — Changed by Murat Delen

# START — Changed by Murat Delen
# Direct checkpoint routing: interrupted training resumes in the same dataset folder.
def training_stage(model, stamp, resume, overwrite, backup, settings):
    if model.is_symlink():raise ValueError('Checkpoint directory cannot be a symlink.')
    if not model.exists():return model
    # GitHub may seed the standard directory with documentation and empty subfolders.
    allowed={'README.md','README-TR.md','.gitkeep','Decom','Relight','Resume',
             'Decom/.gitkeep','Relight/.gitkeep','Resume/.gitkeep'}
    if all(not p.is_symlink() and p.relative_to(model).as_posix() in allowed for p in model.rglob('*')):
        return model
    protocol=model/'protocol.json'
    if resume and protocol.is_file():
        p=json.loads(protocol.read_text())
        if any(p.get(k)!=v for k,v in settings.items()):
            raise ValueError('Checkpoint ayarları uyuşmuyor. Baştan başlamak için devam et seçimini kaldırın.')
        if (model/'complete.json').is_file():
            print('Eğitim zaten tamamlanmış.',flush=True);return None
        state=model/'Resume'/'state.json'
        if state.is_file():
            status=json.loads(state.read_text()); cp=model/'Resume'/status['checkpoint']
            if not cp.with_suffix(cp.suffix+'.index').is_file() or not list(cp.parent.glob(cp.name+'.data-*')):
                raise ValueError('Son checkpoint eksik; mevcut dosyalar korundu.')
            print(f'Eğitim kaldığı yerden devam edecek: {model}',flush=True)
            return model
        if not any(model.glob('Decom/*.index')) and not any(model.glob('Relight/*.index')):
            return model
        raise ValueError('Devam kaydı bulunamadı; mevcut ağırlıklar korundu.')
    if not overwrite:raise FileExistsError('Mevcut ağırlıklar korundu. Sıfırdan eğitim için üzerine yaz seçiniz.')
    if backup:
        saved=model.with_name(model.name+'-backup-'+stamp)
        model.rename(saved);rebase_paths(saved,model,saved)
    else:shutil.rmtree(model)
    return model
# END — Changed by Murat Delen

if RUN_TRAIN or RUN_TEST:
    root=Path('/content/Retinex-Tapetum-2026')
    drive_root=Path('/content/drive/MyDrive')
    parts=DATASET.split(' / ')
    if any(not x or x in ('.','..') or '/' in x or chr(92) in x for x in parts):
        raise ValueError('Invalid dataset')
    dataset=root.joinpath('datasets',*parts)
    for split in ('Train','Test'):
        for role in ('Low','Normal'):
            folder=dataset/split/role
            if not folder.is_dir() or not any(folder.iterdir()):
                raise FileNotFoundError(f'{folder} hazır değil. Önce 2. Dataset Manager ile veriyi Colab’a alın.')
    print('Hazır veri kümesi:',dataset,flush=True)
    if SAVE_TO_DRIVE and not drive_root.is_dir():
        drive.mount('/content/drive')
    source=root/'code'/'_runtime'/'Tests'/'6-RetinexNet-Full'/'workflow.py'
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
    # START — Changed by Murat Delen
    # Title: Canonical checkpoint directory without section or channel labels
    # Description: RetinexNet is the original 1C architecture; keep other models separate.
    # Previous: model=base.joinpath('models','5','RetinexNet',*parts,'checkpoints','latest')
    model=base.joinpath('models','RetinexNet',*parts,'checkpoints')
    # END — Changed by Murat Delen
    if globals().get('MODEL_OVERRIDE'):
        model=Path(MODEL_OVERRIDE)
    output=Path(OUTPUT_OVERRIDE) if globals().get('OUTPUT_OVERRIDE') else base.joinpath('results','RetinexNet',*parts)
    if not OVERWRITE and RUN_TRAIN and (model/'complete.json').is_file():
        print('Existing training preserved; exact protocol must match.',flush=True)
    if any(not x or x in ('.','..') or '/' in x or chr(92) in x for x in parts):
        raise ValueError('Invalid dataset')
    if RUN_TRAIN and subprocess.run(['nvidia-smi'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0:
        raise RuntimeError('GPU required; CPU training not started.')
    if importlib.util.find_spec('tf_keras') is None:
        tfversion=importlib.metadata.version('tensorflow').split('.')
        run_live([sys.executable,'-m','pip','install','tf-keras=='+'.'.join(tfversion[:2])+'.*'],'TensorFlow compatibility')
    stamp=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    settings={'channels':1,'dataset':dataset.name,'epochs_decom':EPOCHS_DECOM,'epochs_relight':EPOCHS_RELIGHT,'batch':BATCH_SIZE,'crop':CROP_SIZE,'lr':LEARNING_RATE,'seed':SEED,'workflow_sha256':expected}
    test_stage=output.parent/('.pending-'+stamp+'-test')
    def command(model_root,out_root):
        return run_native(source)+['--dataset',str(dataset),'--model-root',str(model_root),'--output',str(out_root),'--upstream-cache',str(upstream_cache),'--epochs-decom',str(EPOCHS_DECOM),'--epochs-relight',str(EPOCHS_RELIGHT),'--batch',str(BATCH_SIZE),'--crop',str(CROP_SIZE),'--lr',str(LEARNING_RATE),'--seed',str(SEED),'--channels','1','--resume']
    promotions=[]
    weights=model
    if RUN_TRAIN:
        # Validate graph before replacing existing weights.
        run_live(command(model,test_stage)+['--smoke'],'Network validation')
        train_stage=training_stage(model,stamp,RESUME_TRAIN,OVERWRITE,BACKUP_OLD,settings)
        if train_stage is not None:
            run_live(command(model,test_stage)+['--train'],'Training: DecomNet + RelightNet')
            hyperparameters(model,model,DATASET)
    if RUN_TEST:
        if not (weights/'complete.json').is_file(): raise FileNotFoundError('Complete matching training checkpoint required.')
        # START — Changed by Murat Delen
        # Title: Canonical original-model result path
        # Description: Publish directly under model/dataset; workflow staging still uses its native arm.
        # Previous: current=output/arm
        current=output
        # END — Changed by Murat Delen
        if current.exists() and not OVERWRITE:
            if not (current/'complete.json').is_file():
                raise FileExistsError('Incomplete previous test preserved; select OVERWRITE to replace.')
            print('Existing completed test preserved.',flush=True)
        else:
            run_live(command(weights,test_stage)+['--test'],'Test')
            hyperparameters(weights,test_stage,DATASET)
            output.parent.mkdir(parents=True,exist_ok=True)
            promotions.append((test_stage,current))
    # START — Changed by Murat Delen
    # Title: Independent training and test records
    # Description: A training-only run must not retire previous test results.
    # Previous: elif OVERWRITE and RUN_TRAIN and train_stage!=model and (output/arm).exists():
    #     promotions.append((None,output/arm))
    # END — Changed by Murat Delen
    if promotions:
        model.parent.mkdir(parents=True,exist_ok=True)
        publish_pairs(promotions,BACKUP_OLD,stamp)
    print('Canonical model:',model,'Canonical results:',output,flush=True)
else:
    print('Ready. Select Train and/or Test to execute; nothing was started.')
