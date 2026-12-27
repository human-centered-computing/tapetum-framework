"""Separate training and test controls for RetinexNet-3C 5.1.1."""
# START — Changed by Murat Delen
# Title: Independent training and reference-aware test controls
# Description: Keep native RetinexNet and training protocol intact while allowing
# explicit restart/resume, independent test dataset selection and selectable metrics.
from pathlib import Path
from datetime import datetime
import importlib.util, importlib.metadata, json, sys, subprocess, shutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from output_paths import Routing
import project_standards as standards
FULL=('psnr','ssim','lpips')
NAMES={'psnr':'PSNR','ssim':'SSIM','lpips':'LPIPS','niqe':'NIQE','brisque':'BRISQUE','pi':'PI','loe':'LOE','reflectance-noise':'Reflectance noise','illumination-noise':'Illumination noise','relit-noise':'Relit illumination noise','enhanced-noise':'Enhanced noise','performance':'Parameters / latency / FPS','visual':'Visual comparison'}
ROOT=Path('/content/Retinex-Tapetum-2026')
DRIVE=Path('/content/drive/MyDrive/Retinex-Tapetum-2026')
PAIRED=['RetinexNet-Dataset','LOL-v1','LOL-v2 / Real_captured','LOL-v2 / Synthetic','UHD-LL down4','UHD-LL 4K','LSRW / Huawei','LSRW / Nikon','LoLI-Street']
UNPAIRED=['LIME','DICM','MEF','NPE','VV']

def catalog_options(catalog):
    modes={k:True for k in PAIRED};modes.update({k:False for k in UNPAIRED})
    for key,row in catalog.items():
        mode=str(row.get('mode','')).lower()
        if mode=='paired':modes[key]=True
        elif mode in ('unpaired','no_reference','no-reference','unpaired_rgb','unpaired-rgb','reference-free'):modes[key]=False
    return modes

def metric_state(paired,requested):
    return {k:(bool(requested.get(k)) and (paired or k not in FULL),not paired and k in FULL) for k in NAMES}

# START — Changed by Murat Delen
# Title: Simplified RetinexNet-3C result layout
# Description: RetinexNet-3C has a distinct model directory; no redundant inner arm folder.
# Independent cross-dataset tests remain separate so their results cannot overwrite same-dataset results.
def result_path(base, test_dataset, train_dataset):
    root=Path(base)/'results'/'RetinexNet-3C'
    if test_dataset == train_dataset:
        return root.joinpath(*test_dataset.split(' / '))
    return root.joinpath('Cross-Dataset',*test_dataset.split(' / '),'trained-on-'+train_dataset.replace(' / ','-'))
# END — Changed by Murat Delen

def show(catalog=None):
    import ipywidgets as W
    from IPython.display import display, clear_output
    try:
        from google.colab import output
        output.enable_custom_widget_manager()
    except ImportError:pass
    here=Path(__file__).resolve().parent
    catalog=catalog or {};modes=catalog_options(catalog)
    train_set=W.Dropdown(description='Training dataset',options=[k for k,v in modes.items() if v],value='RetinexNet-Dataset',layout=W.Layout(width='95%'))
    test_set=W.Dropdown(description='Test dataset',options=list(modes),value='RetinexNet-Dataset',layout=W.Layout(width='95%'))
    epoch_d=W.IntText(value=100,description='Decom epochs');epoch_r=W.IntText(value=100,description='Relight epochs');batch=W.IntText(value=16,description='Batch size');crop=W.IntText(value=96,description='Crop size');lr=W.FloatText(value=.001,description='Initial LR');seed=W.IntText(value=42,description='Seed')
    resume=W.Checkbox(value=True,description='Eğitime devam et (uyumlu checkpoint varsa)');overwrite=W.Checkbox(value=False,description='Üzerine yaz');backup=W.Checkbox(value=True,description='Eskisini yedekle');save=W.Checkbox(value=True,description='Drive’a kaydet')
    test_overwrite=W.Checkbox(value=False,description='Test sonucunun üzerine yaz');test_backup=W.Checkbox(value=True,description='Eski test sonucunu yedekle');test_save=W.Checkbox(value=True,description='Testi Drive’a kaydet');after=W.Checkbox(value=False,description='Eğitim tamamlanınca seçili testi de çalıştır')
    routing=Routing(W,'RetinexNet-3C',train_set,test_set,save,test_save,ROOT,DRIVE)
    metric={k:W.Checkbox(value=k in ('psnr','ssim','lpips','performance','visual'),description=label,indent=False) for k,label in NAMES.items()}
    train_btn=W.Button(description='Eğitimi başlat',button_style='success');test_btn=W.Button(description='Testi başlat',button_style='info');train_log=W.Output();test_log=W.Output();kind=W.HTML();state={k:w.value for k,w in metric.items()}
    def update(change=None):
        paired=modes[test_set.value]
        for k,w in metric.items():
            if k in FULL:
                if not paired and not w.disabled:state[k]=w.value
                w.disabled=not paired
                w.value=state[k] if paired else False
        kind.value='<b>Referanslı:</b> Tüm metrikler seçilebilir.' if paired else '<b>Referanssız:</b> PSNR, SSIM ve LPIPS devre dışı.'
    test_set.observe(update,names='value');update()
    def apply_standards(d):
        if train_btn.disabled or test_btn.disabled:raise RuntimeError('Training or test running; defaults not changed')
        standards.bind(d,{'train_dataset':[train_set],'test_dataset':[test_set],'epochs':[epoch_d,epoch_r],'batch':[batch],'crop':[crop],'seed':[seed],'mode':[routing.mode],'save_to_drive':[save,test_save],'resume':[resume],'overwrite':[overwrite,test_overwrite],'backup':[backup,test_backup],'auto_test':[after]})
        if 'metrics' in d:
            for k,w in metric.items():
                if k in FULL:state[k]=k in d['metrics']
                w.value=k in d['metrics'] and not w.disabled
            update()
    standards.register('RetinexNet-3C',apply_standards)

    def data_path(k):
        return Path(catalog.get(k,{}).get('local_folder') or ROOT.joinpath('datasets',*k.split(' / ')))
    def mount():
        if not Path('/content/drive/MyDrive').is_dir():
            from google.colab import drive
            drive.mount('/content/drive')
    def train_namespace():
        return dict(DATASET=train_set.value,EPOCHS_DECOM=epoch_d.value,EPOCHS_RELIGHT=epoch_r.value,BATCH_SIZE=batch.value,CROP_SIZE=crop.value,LEARNING_RATE=lr.value,SEED=seed.value,RUN_TRAIN=True,RUN_TEST=False,SAVE_TO_DRIVE=save.value,OVERWRITE=overwrite.value,BACKUP_OLD=backup.value,RESUME_TRAIN=resume.value,MODEL_OVERRIDE=str(routing.weight_path()),OUTPUT_OVERRIDE=str(routing.result_path()))
    def run_train(_):
        with train_log:
            clear_output(wait=True);train_btn.disabled=test_btn.disabled=True
            try:
                if min(epoch_d.value,epoch_r.value,batch.value,crop.value)<=0 or lr.value<=0:raise ValueError('Positive training settings required')
                if save.value:mount()
                src=(here/'colab_train.py').read_text(); marker='CHANNELS=3\n';assert src.count(marker)==1
                exec(compile(marker+src.split(marker,1)[1],str(here/'colab_train.py'),'exec'),train_namespace())
                print('Eğitim tamamlandı.',flush=True)
                if after.value:run_test(None)
            except (Exception,KeyboardInterrupt) as exc:print('Eğitim durdu:',exc,flush=True)
            finally:train_btn.disabled=test_btn.disabled=False
    def run_test(_):
        with test_log:
            clear_output(wait=True);train_btn.disabled=test_btn.disabled=True
            try:
                if save.value or test_save.value:mount()
                src=(here/'colab_train.py').read_text();marker='CHANNELS=3\n';scope=dict(RUN_TRAIN=False,RUN_TEST=False);exec(compile(marker+src.split(marker,1)[1],str(here/'colab_train.py'),'exec'),scope)
                # START — Changed by Murat Delen
                # Title: Flat checkpoint lookup
                # Description: Model and dataset determine checkpoint location; no section number or 1C suffix.
                # Previous: base=DRIVE if save.value else ROOT;model=base.joinpath('models','5','RetinexNet',*train_set.value.split(' / '),'checkpoints','latest','RetinexNet-1C')
                base=DRIVE if save.value else ROOT;model=routing.evaluation_weights(base.joinpath('models','RetinexNet-3C',*train_set.value.split(' / '),'checkpoints'))
                # END — Changed by Murat Delen
                if not (model/'complete.json').is_file():raise FileNotFoundError(f'Complete training checkpoint required: {model}')
                selected=[k for k,w in metric.items() if w.value and not w.disabled]
                if not selected:raise ValueError('En az bir metrik/çıktı seçiniz.')
                # START — Changed by Murat Delen
                # Title: Canonical model and dataset result folder
                # Description: Avoid redundant 1C suffix in results; retain checkpoint paths.
                # Previous: dest=(DRIVE if test_save.value else ROOT).joinpath('results','RetinexNet',*test_set.value.split(' / '),'RetinexNet-1C'+('' if train_set.value==test_set.value else '-trained-on-'+train_set.value.replace(' / ','-')))
                dest=routing.result_path()
                # END — Changed by Murat Delen
                if dest.exists() and not test_overwrite.value:raise FileExistsError(f'Test sonucu korunuyor; üzerine yaz seçiniz: {dest}')
                for pkg,module in [('scikit-image','skimage'),('lpips','lpips'),('pyiqa','pyiqa'),('tf-keras','tf_keras')]:
                    need=module in ('tf_keras','skimage') or (module=='lpips' and 'lpips' in selected) or (module=='pyiqa' and set(selected)&{'niqe','brisque','pi'})
                    if need and importlib.util.find_spec(module) is None:
                        if module=='tf_keras':pkg+='=='+'.'.join(importlib.metadata.version('tensorflow').split('.')[:2])+'.*'
                        scope['run_live']([sys.executable,'-m','pip','install',pkg],f'Install {pkg}')
                stamp=datetime.now().strftime('%Y%m%d-%H%M%S-%f');stage=dest.parent/('.pending-'+stamp+'-test')/dest.name
                args=[sys.executable,'-u',str(here/'colab_test.py'),'--dataset',str(data_path(test_set.value)),'--weights',str(model),'--output',str(stage),'--metrics',*selected]
                if modes[test_set.value]:args+=['--paired']
                scope['run_live'](args,'RetinexNet-3C evaluation');dest.parent.mkdir(parents=True,exist_ok=True)
                scope['publish_pairs']([(stage,dest)],test_backup.value,stamp)
                print('Test tamamlandı:',dest,flush=True);print((dest/'complete.json').read_text(),flush=True)
            except (Exception,KeyboardInterrupt) as exc:print('Test durdu:',exc,flush=True)
            finally:train_btn.disabled=test_btn.disabled=False
    train_btn.on_click(run_train);test_btn.on_click(run_test)
    title=W.HTML('<h3>5.1.1. RetinexNet-3C — Eğitim ve Test</h3>')
    training=W.VBox([W.HTML('<h4>Eğitim</h4>'),train_set,W.HBox([epoch_d,epoch_r]),W.HBox([batch,crop]),W.HBox([lr,seed]),W.HTML('Author: first 20 epochs at initial LR, then LR/10. Seed 42: project reproducibility choice, not specified by authors.'),resume,W.HBox([overwrite,backup,save]),train_btn,train_log],layout=W.Layout(border='1px solid #888',padding='10px'))
    testing=W.VBox([W.HTML('<h4>Bağımsız Test ve Değerlendirme</h4>'),test_set,kind,W.HTML('<b>Referanslı metrikler</b>'),W.HBox([metric[k] for k in FULL]),W.HTML('<b>Referanssız metrikler</b>'),W.HBox([metric[k] for k in ('niqe','brisque','pi','loe')]),W.HTML('<b>Gürültü ve performans</b>'),W.VBox([metric[k] for k in ('reflectance-noise','illumination-noise','relit-noise','enhanced-noise','performance','visual')]),W.HBox([test_overwrite,test_backup,test_save]),after,test_btn,test_log],layout=W.Layout(border='1px solid #888',padding='10px'))
    display(W.VBox([title,routing.panel,training,testing]))
# END — Changed by Murat Delen
