"""Standalone Retinex-3C-Refinement experiment controls."""
# START — Changed by Murat Delen
# Title: Independent training and reference-aware testing controls
# Description: Match 4.1 model/dataset paths and separate buttons while retaining
# the Wiener refinement's own historical hyperparameters and frozen 3C baseline.
# Previous: 5.2.2 @param experiment, combined train/test controls and model run hash.
import importlib.util,importlib.metadata,sys,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
_runner_spec=importlib.util.spec_from_file_location('retinex_3c_refinement_runner',Path(__file__).resolve().parent/'colab_runner.py')
_default_runner=importlib.util.module_from_spec(_runner_spec);_runner_spec.loader.exec_module(_default_runner)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from output_paths import Routing
import project_standards as standards
PAIRED=['RetinexNet-Dataset','LOL-v1','LOL-v2 / Real_captured','LOL-v2 / Synthetic','UHD-LL down4','UHD-LL 4K','LSRW / Huawei','LSRW / Nikon','LoLI-Street']
UNPAIRED=['LIME','DICM','MEF','NPE','VV']
INPUTS=('low','reflectance','illumination','relit','clean-reflectance','clean-illumination','structure')
def catalog_options(catalog):
    modes={k:True for k in PAIRED};modes.update({k:False for k in UNPAIRED})
    for k,row in catalog.items():
        mode=str(row.get('mode','')).lower()
        if mode=='paired':modes[k]=True
        elif mode in ('unpaired','no_reference','no-reference','unpaired_rgb','unpaired-rgb','reference-free'):modes[k]=False
    return modes
def show(catalog=None,runner=None):
    runner=runner or _default_runner
    import ipywidgets as W
    from IPython.display import display,clear_output
    try:
        from google.colab import output
        output.enable_custom_widget_manager()
    except ImportError:pass
    catalog=catalog or {};modes=catalog_options(catalog)
    train=W.Dropdown(description='Training dataset',options=[k for k,v in modes.items() if v],value='RetinexNet-Dataset',layout=W.Layout(width='95%'))
    test=W.Dropdown(description='Test dataset',options=list(modes),value='RetinexNet-Dataset',layout=W.Layout(width='95%'))
    defaults={'epochs':100,'batch':16,'crop':96,'lr':.001,'seed':42,'width':32,'pool':15,'window':3,'strength':1.,'val-ratio':.1,'w-char':1.,'w-ssim':.35}
    knobs={k:(W.IntText if isinstance(v,int) else W.FloatText)(value=v,description=k) for k,v in defaults.items()}
    inputs={k:W.Checkbox(value=k in ('low','structure'),description=k) for k in INPUTS}
    resume=W.Checkbox(value=True,description='Eğitime devam et');overwrite=W.Checkbox(value=False,description='Üzerine yaz');backup=W.Checkbox(value=True,description='Eskisini yedekle');save=W.Checkbox(value=True,description='Drive’a kaydet')
    test_overwrite=W.Checkbox(value=False,description='Test sonucunun üzerine yaz');test_backup=W.Checkbox(value=True,description='Eski test sonucunu yedekle');test_save=W.Checkbox(value=True,description='Testi Drive’a kaydet');after=W.Checkbox(value=False,description='Eğitim ardından testi çalıştır')
    routing=Routing(W,runner.MODEL,train,test,save,test_save,runner.ROOT,runner.DRIVE)
    labels={'psnr':'PSNR','ssim':'SSIM','lpips':'LPIPS','niqe':'NIQE','brisque':'BRISQUE','pi':'PI','loe':'LOE','reflectance-noise':'Reflectance noise','illumination-noise':'Illumination noise','relit-noise':'Relit illumination noise','enhanced-noise':'Enhanced noise','performance':'Parameters / latency / FPS','visual':'Visual comparison'}
    metrics={k:W.Checkbox(value=k in ('psnr','ssim','lpips','performance','visual'),description=labels[k],indent=False) for k in runner.OPTIONS}
    frozen_drive=W.Checkbox(value=True,description=runner.BASE_MODEL+' sabit ağırlıkları Drive’dan')
    frozen_input=W.Text(description='Başlangıç checkpoint yolu',layout=W.Layout(width='98%'),style={'description_width':'initial'})
    def refresh_frozen(change=None):
        frozen_input.layout.display='' if routing.mode.value=='Test' else 'none'
        frozen_input.value=str(runner.frozen_path(runner.DRIVE if frozen_drive.value else runner.ROOT,train.value))
    for widget in (routing.mode,train,frozen_drive):widget.observe(refresh_frozen,names='value')
    refresh_frozen()
    run_train=W.Button(description='Eğitimi başlat',button_style='success');run_test=W.Button(description='Testi başlat',button_style='info');tl,Wl=W.Output(),W.Output();status=W.HTML();metric_state={}
    def update(change=None):
        paired=modes[test.value]
        for k in runner.FULL:
            w=metrics[k]
            if not paired and not w.disabled:metric_state[k]=w.value
            w.disabled=not paired
            w.value=metric_state.get(k,w.value) if paired else False
        status.value='Referanslı: tüm metrikler seçilebilir.' if paired else 'Referanssız: PSNR, SSIM ve LPIPS devre dışı.'
    test.observe(update,names='value');update()
    def apply_standards(d):
        if run_train.disabled or run_test.disabled:raise RuntimeError('Training or test running; defaults not changed')
        standards.bind(d,{'train_dataset':[train],'test_dataset':[test],'epochs':[knobs['epochs']],'batch':[knobs['batch']],'crop':[knobs['crop']],'seed':[knobs['seed']],'mode':[routing.mode],'save_to_drive':[save,test_save,frozen_drive],'resume':[resume],'overwrite':[overwrite,test_overwrite],'backup':[backup,test_backup],'auto_test':[after]})
        if 'metrics' in d:
            for k,w in metrics.items():
                if k in runner.FULL:metric_state[k]=k in d['metrics']
                w.value=k in d['metrics'] and not w.disabled
            update()
    standards.register(runner.MODEL,apply_standards)

    def ensure_drive(needed):
        if needed and not Path('/content/drive/MyDrive').is_dir():
            from google.colab import drive
            drive.mount('/content/drive')
    def ensure_deps(selected=()):
        for pkg,mod,need in [('tf-keras','tf_keras',True),('scikit-image','skimage',True),('lpips','lpips','lpips' in selected),('pyiqa','pyiqa',bool(set(selected)&{'niqe','brisque','pi'}))]:
            if need and importlib.util.find_spec(mod) is None:
                if mod=='tf_keras':pkg+='=='+'.'.join(importlib.metadata.version('tensorflow').split('.')[:2])+'.*'
                subprocess.run([sys.executable,'-m','pip','install',pkg],check=True)
    def data_path(k):return Path(catalog.get(k,{}).get('local_folder') or runner.ROOT.joinpath('datasets',*runner.parts(k)))
    def frozen():return runner.frozen_source(runner.DRIVE if frozen_drive.value else runner.ROOT,train.value,routing.mode.value,frozen_input.value)
    def model():return routing.weight_path()
    def on_train(_):
        with tl:
            clear_output(wait=True);run_train.disabled=run_test.disabled=True
            try:
                ensure_drive(save.value or frozen_drive.value);ensure_deps()
                if subprocess.run(['nvidia-smi'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0:raise RuntimeError('GPU required; CPU training not started')
                cfg={k:v.value for k,v in knobs.items()};cfg['inputs']=[k for k,w in inputs.items() if w.value]
                if not cfg['inputs']:raise ValueError('Refinement auxiliary input required')
                runner.train(data_path(train.value),frozen(),model(),cfg,resume.value,overwrite.value,backup.value)
                print('Eğitim tamamlandı.',flush=True)
                if after.value:on_test(None)
            except (Exception,KeyboardInterrupt) as e:print('Eğitim durdu:',e,flush=True)
            finally:run_train.disabled=run_test.disabled=False
    def on_test(_):
        with Wl:
            clear_output(wait=True);run_train.disabled=run_test.disabled=True
            try:
                ensure_drive(save.value or test_save.value or frozen_drive.value)
                selected=[k for k,w in metrics.items() if w.value and not w.disabled]
                if not selected:raise ValueError('At least one metric/output required')
                ensure_deps(selected)
                dest=routing.result_path()
                if dest.exists() and not test_overwrite.value:raise FileExistsError('Existing result preserved; select overwrite')
                stage=dest.parent/('.pending-'+runner.stamp()+'-test')
                args=[sys.executable,'-u',str(Path(runner.__file__)),'--dataset',str(data_path(test.value)),'--frozen',str(frozen()),'--weights',str(routing.evaluation_weights(runner.model_path(runner.DRIVE if save.value else runner.ROOT,train.value))),'--output',str(stage),'--metrics',*selected]
                if modes[test.value]:args.append('--paired')
                runner.run_live(args)
                runner.promote(stage,dest,test_backup.value);print('Test tamamlandı:',dest,flush=True)
            except (Exception,KeyboardInterrupt) as e:print('Test durdu:',e,flush=True)
            finally:run_train.disabled=run_test.disabled=False
    run_train.on_click(on_train);run_test.on_click(on_test)
    training=W.VBox([W.HTML('<h4>Eğitim</h4>'),train,frozen_drive,frozen_input,W.HTML('Frozen '+runner.BASE_MODEL+' checkpoint; only the residual branch is trained. Project defaults 100 epochs, crop 96, batch 16; historical model-specific constant Adam LR, Train/validation split.'),*[W.HBox([knobs[k] for k in list(defaults)[i:i+2]]) for i in range(0,len(defaults),2)],W.HTML('Auxiliary inputs'),W.VBox(list(inputs.values())),resume,W.HBox([overwrite,backup,save]),run_train,tl],layout=W.Layout(border='1px solid #888',padding='10px'))
    testing=W.VBox([W.HTML('<h4>Bağımsız Test ve Değerlendirme</h4>'),test,status,W.HTML('Referanslı metrikler'),W.HBox([metrics[k] for k in runner.FULL]),W.HTML('Referanssız metrikler'),W.HBox([metrics[k] for k in runner.BLIND]),W.VBox([metrics[k] for k in runner.NOISE+('performance','visual')]),W.HBox([test_overwrite,test_backup,test_save]),after,run_test,Wl],layout=W.Layout(border='1px solid #888',padding='10px'))
    display(W.VBox([W.HTML('<h3>'+runner.MODEL+' — Eğitim ve Test</h3>'),routing.panel,training,testing]))
# END — Changed by Murat Delen
