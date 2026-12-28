"""RetinexTapetum independent train / test panel. No training on import."""
import sys,subprocess,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import project_standards as standards
from output_paths import Routing
ROOT=Path('/content/Retinex-Tapetum-2026')
DRIVE=Path('/content/drive/MyDrive/Retinex-Tapetum-2026')
MODEL='RetinexTapetum'
FULL=('psnr','ssim','lpips')
METRICS=FULL+('niqe','brisque','pi','loe','reflectance-noise','illumination-noise','relit-noise','enhanced-noise','performance','visual')
def catalog_modes(catalog):
    out={x:True for x in ('RetinexNet-Dataset','LOL-v1','LOL-v2 / Real_captured','LOL-v2 / Synthetic','UHD-LL down4','UHD-LL 4K','LSRW / Huawei','LSRW / Nikon','LoLI-Street')}
    out.update({x:False for x in ('LIME','DICM','MEF','NPE','VV')})
    for k,row in catalog.items():
        mode=str(row.get('mode','')).lower()
        if mode=='paired':out[k]=True
        elif mode in ('unpaired','no_reference','no-reference','unpaired_rgb','unpaired-rgb','reference-free'):out[k]=False
    return out
def show(catalog=None):
    import ipywidgets as W
    from IPython.display import display,clear_output,Image
    try:
        from google.colab import output
        output.enable_custom_widget_manager()
    except ImportError:pass
    catalog=catalog or {};modes=catalog_modes(catalog)
    train=W.Dropdown(description='Eğitim verisi',options=[k for k,v in modes.items() if v],value='RetinexNet-Dataset',layout=W.Layout(width='95%'))
    test=W.Dropdown(description='Test verisi',options=list(modes),value='RetinexNet-Dataset',layout=W.Layout(width='95%'))
    nums={k:(W.IntText if type(v)==int else W.FloatText)(description=k,value=v) for k,v in
          dict(epochs=100,batch_size=16,crop=96,seed=42,base=64,lr=.0001).items()}
    save=W.Checkbox(description='Drive’a kaydet',value=True);test_save=W.Checkbox(description='Testi Drive’a kaydet',value=True)
    resume=W.Checkbox(description='Eğitime devam et',value=False);overwrite=W.Checkbox(description='Üzerine yaz',value=False)
    backup=W.Checkbox(description='Eskisini yedekle',value=True);test_over=W.Checkbox(description='Test üzerine yaz',value=False);test_backup=W.Checkbox(description='Eski testi yedekle',value=True)
    after=W.Checkbox(description='Eğitimden sonra test',value=True)
    train_png=W.Checkbox(description='Eğitimde ara katmanları PNG olarak kaydet ve göster',value=False,layout=W.Layout(width='95%'))
    test_png=W.Checkbox(description='Testte tüm ara katmanları PNG olarak kaydet',value=True,layout=W.Layout(width='95%'))
    m={k:W.Checkbox(description=k,value=True,indent=False) for k in METRICS};remember={k:True for k in FULL}
    route=Routing(W,MODEL,train,test,save,test_save,ROOT,DRIVE)
    trb=W.Button(description='Eğitimi başlat',button_style='success');teb=W.Button(description='Testi başlat',button_style='info');tl=W.Output();el=W.Output()
    def refresh(_=None):
        for k in FULL:
            if not modes[test.value] and not m[k].disabled:remember[k]=m[k].value
            m[k].disabled=not modes[test.value];m[k].value=remember[k] if modes[test.value] else False
    test.observe(refresh,names='value');refresh()
    def apply(d):
        if trb.disabled or teb.disabled:raise RuntimeError('Çalışan eğitim/test ayarları değiştirilmez')
        standards.bind(d,{'train_dataset':[train],'test_dataset':[test],'epochs':[nums['epochs']],'batch':[nums['batch_size']],
          'crop':[nums['crop']],'seed':[nums['seed']],'mode':[route.mode],'save_to_drive':[save,test_save],
          'resume':[resume],'overwrite':[overwrite,test_over],'backup':[backup,test_backup],'auto_test':[after]})
        if 'metrics' in d:
            for k,w in m.items():
                if k in FULL:remember[k]=k in d['metrics']
                w.value=k in d['metrics'] and not w.disabled
            refresh()
    route.mode.value = "Result"
    # Do not inherit an older experiment configuration implicitly.
    def folder(k):return Path(catalog.get(k,{}).get('local_folder') or ROOT.joinpath('datasets',*k.split(' / ')))
    def drive_mount(needed):
        if needed and not Path('/content/drive/MyDrive').exists():
            from google.colab import drive
            drive.mount('/content/drive')
    def deps(selected):
        for pkg,mod,needed in [('scikit-image','skimage','ssim' in selected),('scipy','scipy',any(k.endswith('-noise') for k in selected)),('lpips','lpips','lpips' in selected),('pyiqa','pyiqa',bool(set(selected)&{'niqe','brisque','pi'}))]:
            if needed and importlib.util.find_spec(mod) is None:subprocess.run([sys.executable,'-m','pip','install',pkg],check=True)
    def run(args):
        with subprocess.Popen([sys.executable,'-u',str(HERE/'workflow.py'),*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
            for line in p.stdout:
                if line.startswith('PNG_PREVIEW:'):
                    file=Path(line.split(':',1)[1].strip())
                    if file.is_file():
                        # Re-render the actual saved maps, without touching science code.
                        try:
                            from map_preview import make_preview
                            display(Image(filename=str(make_preview(file.parent)),width=1200))
                        except Exception as exc:
                            print('Formül önizlemesi oluşturulamadı:', exc, flush=True)
                            display(Image(filename=str(file),width=950))
                else:print(line,end='',flush=True)
            if p.wait():raise RuntimeError('İşlem başarısız; önceki tamamlanmış kayıt korundu.')
    def on_test(_=None):
        with el:
            clear_output(wait=True);trb.disabled=teb.disabled=True
            try:
                drive_mount(save.value or test_save.value)
                selected=[k for k,w in m.items() if w.value and not w.disabled]
                if not selected:raise ValueError('En az bir metrik seçin.')
                deps(selected)
                canonical=(DRIVE if save.value else ROOT).joinpath('models',MODEL,*train.value.split(' / '),'checkpoints')
                args=['test','--dataset',str(folder(test.value)),'--weights',str(route.evaluation_weights(canonical)),'--output',str(route.result_path()),'--metrics',*selected]
                for flag,val in [('paired',modes[test.value]),('png',test_png.value),('overwrite',test_over.value),('backup',test_backup.value)]:
                    if val:args.append('--'+flag)
                run(args)
                if test_png.value and m['visual'].value:
                    try:
                        from map_preview import make_preview
                        results=route.result_path()
                        for folder in sorted((results/'Images').glob('*')):
                            if (folder/'Input.png').is_file():
                                make_preview(folder,results/'Visuals'/f'{folder.name}-Formulas.png')
                    except Exception as exc:
                        print('Formül önizlemeleri oluşturulamadı:', exc, flush=True)
            except (Exception,KeyboardInterrupt) as e:print('Test durdu:',e,flush=True)
            finally:trb.disabled=teb.disabled=False
    def on_train(_=None):
        with tl:
            clear_output(wait=True);trb.disabled=teb.disabled=True
            try:
                drive_mount(save.value or (after.value and test_save.value))
                args=['train','--dataset',str(folder(train.value)),'--output',str(route.weight_path())]
                for k,w in nums.items():args+=['--'+k.replace('_','-'),str(w.value)]
                for flag,val in [('resume',resume.value),('overwrite',overwrite.value),('backup',backup.value),('png',train_png.value)]:
                    if val:args.append('--'+flag)
                run(args)
                if after.value:on_test()
            except (Exception,KeyboardInterrupt) as e:print('Eğitim durdu:',e,flush=True)
            finally:trb.disabled=teb.disabled=False
    trb.on_click(on_train);teb.on_click(on_test)
    display(W.VBox([W.HTML('<h3>RetinexTapetum — Ortak Eğitim ve Test: L_t = L + Λ × T</h3>'),route.panel,
      W.HTML('<h4>Uçtan uca eğitim</h4>'),train,W.VBox(list(nums.values())),W.HBox([resume,overwrite,backup,save]),
      train_png,after,trb,tl,W.HTML('<h4>Bağımsız test</h4>'),test,W.VBox(list(m.values())),test_png,W.HBox([test_over,test_backup,test_save]),teb,el]))
