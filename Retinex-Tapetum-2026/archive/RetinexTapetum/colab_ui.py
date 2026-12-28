"""RetinexTapetum independent train / test panel. No training on import."""
import sys,subprocess,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import project_standards as standards
from output_paths import Routing,output_path
from config import JOINT_DEFAULTS,HPO_DEFAULTS,load_profile,profile_files
ROOT=Path('/content/Retinex-Tapetum-2026')
DRIVE=Path('/content/drive/MyDrive/Retinex-Tapetum-2026')
MODEL='RetinexTapetum'
FULL=('psnr','ssim','lpips')
METRICS=FULL+('niqe','brisque','pi','loe','reflectance-noise','illumination-noise','relit-noise','enhanced-noise','performance','visual')
from dataset_registry import options, register
from inference_controls import switches,subset_name,ablation_result_path,MAP_NAMES,archived_checkpoint_names,archived_checkpoint,archive_result_path

def catalog_modes(catalog=None, datasets_root=None):
    return options(datasets_root if datasets_root is not None else ROOT/'datasets')[2]
def preview_bytes(file,args):
    file=Path(file)
    candidates=[file]
    if args and args[0]=='train' and '--output' in args:
        final=Path(args[args.index('--output')+1])
        for parent in file.parents:
            if parent.name.startswith('.pending-joint-') and parent.parent==final.parent:
                candidates.append(final/file.relative_to(parent));break
    for candidate in candidates:
        try:return candidate.read_bytes()
        except OSError:pass
    return None

def result_path_for(base,model,trained,test):
    if trained==test:return Path(base)/'results'/model/test.replace(' / ','-')
    name,sep,profile=model.partition('-config-')
    dest=Path(base)/'resultcross'/name/trained.replace(' / ','-')/test.replace(' / ','-')
    return dest/('config-'+profile) if sep else dest

def intermediate_map_checks(W):
    return {name:W.Checkbox(description=name,value=True,indent=False,layout=W.Layout(width='auto')) for name in MAP_NAMES}

def selected_intermediate_maps(checks):
    return tuple(name for name in MAP_NAMES if checks[name].value)

def show(catalog=None):
    import ipywidgets as W
    from IPython.display import display,clear_output,Image
    try:
        from google.colab import output
        output.enable_custom_widget_manager()
    except ImportError:pass
    global refresh_registered_datasets
    catalog={} if catalog is None else catalog
    train_names,test_names,modes=options(ROOT/'datasets');modes['']=False
    train=W.Dropdown(description='Eğitim verisi',options=train_names or [('Veri seti yok','')],value=train_names[0] if train_names else '',layout=W.Layout(width='95%'))
    test=W.Dropdown(description='Test verisi',options=test_names or [('Veri seti yok','')],value=test_names[0] if test_names else '',layout=W.Layout(width='95%'))
    nums={k:(W.IntText if type(v)==int else W.FloatText)(description=k,value=v) for k,v in
          ((k,JOINT_DEFAULTS[k]) for k in ('epochs','batch_size','crop','seed','base','lr'))}
    save=W.Checkbox(description='Drive’a kaydet',value=True);test_save=W.Checkbox(description='Testi Drive’a kaydet',value=True)
    resume=W.Checkbox(description='Eğitime devam et',value=False);overwrite=W.Checkbox(description='Üzerine yaz',value=False)
    backup=W.Checkbox(description='Eskisini yedekle',value=True);test_over=W.Checkbox(description='Test üzerine yaz',value=False);test_backup=W.Checkbox(description='Eski testi yedekle',value=True)
    after=W.Checkbox(description='Eğitimden sonra test',value=True)
    train_png=W.Checkbox(description='Eğitimde ara katmanları PNG olarak kaydet ve göster',value=False,layout=W.Layout(width='95%'))
    test_png=W.Checkbox(description='Testte tüm ara katmanları PNG olarak kaydet',value=True,layout=W.Layout(width='95%'))
    net_checks={k:W.Checkbox(description=label,value=True,indent=False,layout=W.Layout(width='auto')) for k,label in (
        ('rgb_attention','RGB Attention'),('spatial_amplification','Uzamsal güçlendirme'),('refinement','Residual Refinement'),('wiener_high_frequency','Wiener High Frequency'))}
    map_checks=intermediate_map_checks(W)
    def toggle_maps(c):
        for checkbox in map_checks.values():checkbox.disabled=not c['new']
    test_png.observe(toggle_maps,names='value')
    checkpoint_picker=W.Dropdown(description='Test ağırlığı',options=[('Güncel checkpoint','')],value='',layout=W.Layout(width='95%'))
    checkpoint_refresh=W.Button(description='Yedek checkpointleri yenile',icon='refresh')
    m={k:W.Checkbox(description=k,value=True,indent=False) for k in METRICS};remember={k:True for k in FULL}
    def profile_options():
        return [('Genel varsayılan (config.py)','default'),('Veri setine göre otomatik','auto')]+[(k,k) for k in sorted(profile_files())]
    train_config=W.Dropdown(description='Eğitim Config',options=profile_options(),value='default',layout=W.Layout(width='95%'))
    test_config=W.Dropdown(description='Eğitilen Config',options=profile_options(),value='default',layout=W.Layout(width='95%'))
    trained_test=W.Dropdown(description='Eğitilen veri seti',options=train.options,value=train.value,layout=W.Layout(width='95%'))
    profile_refresh=W.Button(description='Config ve eğitilmiş veri setlerini yenile',icon='refresh')
    profile_status=W.HTML('')
    route=Routing(W,MODEL,train,test,save,test_save,ROOT,DRIVE)
    staged=W.Checkbox(description='İki aşamalı eğitim (önce Base, sonra Refinement)',value=False,layout=W.Layout(width='95%'))
    refine_epochs=W.IntText(description='Refinement epoch',value=JOINT_DEFAULTS['refinement_epochs'],disabled=True)
    trb=W.Button(description='Eğitimi başlat',button_style='success');teb=W.Button(description='Testi başlat',button_style='info');tl=W.Output();el=W.Output()
    hpo_button=W.Button(description='Optuna aramasını başlat',button_style='warning');hpo_output=W.Output()
    hpo_phase=W.Dropdown(description='Ağ aşaması',options=[('Base (DecomNet + Tapetum)','base'),('Refinement (Base sabit)','refinement')],value='base')
    hpo_stage=W.Dropdown(description='Arama sırası',options=[('Yapısal → Algısal → PSNR','all'),('Yapısal (SSIM)','structure'),('Algısal (LPIPS)','perceptual'),('PSNR','psnr')],value='all',layout=W.Layout(width='95%'))
    hpo_trials=W.IntText(description='Deneme/adım',value=HPO_DEFAULTS['trials'])
    hpo_epochs=W.IntText(description='Epoch/deneme',value=HPO_DEFAULTS['epochs'])
    hpo_publish=W.Checkbox(description='Tüm aşamalar bitince veri seti Config profilini yaz (eski profil yedeklenir)',value=True,layout=W.Layout(width='95%'))
    def refresh(_=None):
        if test.value not in modes:return
        for k in FULL:
            if not modes[test.value] and not m[k].disabled:remember[k]=m[k].value
            m[k].disabled=not modes[test.value];m[k].value=remember[k] if modes[test.value] else False
    test.observe(refresh,names='value');refresh()
    dataset_refresh=W.Button(description='Veri setlerini yenile',icon='refresh')
    dataset_status=W.HTML('')
    def datasets_updated():
        refresh();refresh_profiles()
        dataset_status.value='Mevcut datasets klasörleri güncellendi.'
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
    def folder(k):
        if not k:raise ValueError('Önce datasets klasöründe geçerli bir veri seti hazırlayın.')
        return ROOT.joinpath('datasets',*k.split(' / '))
    def drive_mount(needed):
        if needed and not Path('/content/drive/MyDrive').exists():
            from google.colab import drive
            drive.mount('/content/drive')
    def model_name(profile_name,dataset):
        chosen=load_profile(profile_name,dataset)['name']
        return MODEL+('-Staged' if staged.value else '')+('' if chosen=='default' else '-'+chosen)
    def canonical_weights():
        return (DRIVE if save.value else ROOT).joinpath('models',model_name(test_config.value,trained_test.value),*trained_test.value.split(' / '),'checkpoints')
    def refresh_checkpoints(_=None):
        old=checkpoint_picker.value
        names=archived_checkpoint_names(canonical_weights())
        checkpoint_picker.options=[('Güncel checkpoint','')]+[(n,n) for n in names]
        checkpoint_picker.value=old if old in names else ''
    def train_profile_changed(_=None):
        chosen=load_profile(train_config.value,train.value)
        for key,w in nums.items():w.value=chosen['defaults'][key]
        refine_epochs.value=chosen['defaults']['refinement_epochs']
        route.model=model_name(train_config.value,train.value)
        route.new()
        profile_status.value='Eğitim profili: '+chosen['name']+' | '+chosen['status']
    def refresh_profiles(_=None):
        for widget in (train_config,test_config):
            old=widget.value;widget.options=profile_options()
            widget.value=old if old in [v for _,v in widget.options] else 'default'
        base=(DRIVE if save.value else ROOT)/'models'
        all_names={v[1] if isinstance(v,tuple) else v for v in train.options}
        # Completed models remain selectable without reloading their training data.
        for folder in base.glob(MODEL+'*'):
            if not folder.is_dir():continue
            for complete in folder.glob('**/checkpoints/complete.json'):
                all_names.add(' / '.join(complete.parent.parent.relative_to(folder).parts))
        old=trained_test.value;trained_test.options=sorted(all_names);trained_test.value=old if old in all_names else train.value
        refresh_checkpoints()
    for widget in (trained_test,test_config,save):widget.observe(refresh_checkpoints,names='value')
    train_config.observe(train_profile_changed,names='value');train.observe(train_profile_changed,names='value')
    def refresh_archives(_):
        try:drive_mount(save.value);refresh_profiles()
        except Exception as exc:
            with el:print('Yedek listesi yenilenemedi:',exc,flush=True)
    checkpoint_refresh.on_click(refresh_archives);profile_refresh.on_click(refresh_archives)
    def training_mode_changed(c):
        refine_epochs.disabled=not c['new'];train_profile_changed();refresh_checkpoints()
    staged.observe(training_mode_changed,names='value')
    train_profile_changed();refresh_profiles()
    refresh_datasets=register(MODEL,ROOT/'datasets',train,test,modes,datasets_updated,lambda:trb.disabled or teb.disabled)
    dataset_refresh.on_click(refresh_datasets)
    refresh_registered_datasets=refresh_datasets
    def deps(selected):
        for pkg,mod,needed in [('scikit-image','skimage','ssim' in selected),('scipy','scipy',any(k.endswith('-noise') for k in selected)),('lpips','lpips','lpips' in selected),('pyiqa','pyiqa',bool(set(selected)&{'niqe','brisque','pi'}))]:
            if needed and importlib.util.find_spec(mod) is None:subprocess.run([sys.executable,'-m','pip','install',pkg],check=True)
    def run(args,script='workflow.py'):
        with subprocess.Popen([sys.executable,'-u',str(HERE/script),*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
            for line in p.stdout:
                if line.startswith('PNG_PREVIEW:'):
                    file=Path(line.split(':',1)[1].strip())
                    # The subprocess may promote its pending folder while the UI reads it.
                    # Use pre-rendered bytes; do not write to a pending directory here.
                    data=preview_bytes(file,args)
                    if data is not None:
                        try:display(Image(data=data,width=1200))
                        except Exception as exc:print('Önizleme gösterilemedi; eğitim devam ediyor:',exc,flush=True)
                else:print(line,end='',flush=True)
            if p.wait():raise RuntimeError('İşlem başarısız; önceki tamamlanmış kayıt korundu.')
    def on_test(_=None,base_only=False):
        with el:
            clear_output(wait=True);trb.disabled=teb.disabled=hpo_button.disabled=True
            try:
                drive_mount(save.value or test_save.value)
                selected=[k for k,w in m.items() if w.value and not w.disabled]
                if not selected:raise ValueError('En az bir metrik seçin.')
                deps(selected)
                canonical=canonical_weights()
                archive=checkpoint_picker.value
                same=trained_test.value==train.value and model_name(test_config.value,trained_test.value)==route.model
                test_weights=archived_checkpoint(canonical,archive) if archive else route.evaluation_weights(canonical) if same else canonical
                nets=switches(**{k:v.value for k,v in net_checks.items()})
                if base_only:nets=switches(refinement=False)
                if route.mode.value=='Result':
                    output=result_path_for(route.base(test_save),model_name(test_config.value,trained_test.value),trained_test.value,test.value)
                elif same:output=route.result_path()
                else:output=route.run_root()/'evaluation'/model_name(test_config.value,trained_test.value)/('trained-on-'+trained_test.value.replace(' / ','-'))/Path(*test.value.split(' / '))
                dest=archive_result_path(output,archive)
                actual_result=ablation_result_path(dest,nets)
                print('Test ağları:',subset_name(nets),'| sonuç:',actual_result,flush=True)
                args=['test','--dataset',str(folder(test.value)),'--weights',str(test_weights),'--output',str(dest),'--metrics',*selected]
                for flag,key in [('--disable-rgb-attention','rgb_attention'),('--disable-spatial-amplification','spatial_amplification'),('--disable-refinement','refinement'),('--disable-wiener-high-frequency','wiener_high_frequency')]:
                    if not nets[key]:args.append(flag)
                maps=selected_intermediate_maps(map_checks)
                if test_png.value and maps!=MAP_NAMES:args+=['--maps',*maps]
                for flag,val in [('paired',modes[test.value]),('png',test_png.value),('overwrite',test_over.value),('backup',test_backup.value)]:
                    if val:args.append('--'+flag)
                run(args)
                if test_png.value and m['visual'].value:
                    try:
                        from map_preview import make_preview
                        results=actual_result
                        for image_folder in sorted((results/'Images').glob('*')):
                            if (image_folder/'Input.png').is_file():
                                make_preview(image_folder,results/'Visuals'/f'{image_folder.name}-Formulas.png')
                    except Exception as exc:
                        print('Formül önizlemeleri oluşturulamadı:', exc, flush=True)
            except (Exception,KeyboardInterrupt) as e:print('Test durdu:',e,flush=True)
            finally:trb.disabled=teb.disabled=hpo_button.disabled=False
    def on_train(_=None):
        with tl:
            clear_output(wait=True);trb.disabled=teb.disabled=hpo_button.disabled=True
            try:
                drive_mount(save.value or (after.value and test_save.value))
                args=['train','--dataset',str(folder(train.value)),'--output',str(route.weight_path())]
                args+=['--profile',load_profile(train_config.value,train.value)['name']]
                for k,w in nums.items():args+=['--'+k.replace('_','-'),str(w.value)]
                if staged.value:
                    if refine_epochs.value<1:raise ValueError('Refinement epoch pozitif olmalı.')
                    args+=['--refinement-epochs',str(refine_epochs.value)]
                for flag,val in [('resume',resume.value),('overwrite',overwrite.value),('backup',backup.value),('png',train_png.value)]:
                    if val:args.append('--'+flag)
                run(args)
                if after.value:
                    trained_test.value=train.value;test_config.value=train_config.value;checkpoint_picker.value=''
                    on_test()
                    if staged.value:on_test(base_only=True)
            except (Exception,KeyboardInterrupt) as e:print('Eğitim durdu:',e,flush=True)
            finally:trb.disabled=teb.disabled=hpo_button.disabled=False
    def on_hpo(_=None):
        with hpo_output:
            clear_output(wait=True)
            if trb.disabled or teb.disabled:print('Eğitim/test sürüyor; Optuna beklemeli.');return
            trb.disabled=teb.disabled=hpo_button.disabled=True
            try:
                drive_mount(save.value)
                if importlib.util.find_spec('optuna') is None:subprocess.run([sys.executable,'-m','pip','install','optuna>=3.5,<5'],check=True)
                deps(['ssim']+(['lpips'] if hpo_stage.value!='structure' else []))
                root=DRIVE if save.value else ROOT
                profile_dir=root/'config'/MODEL
                args=['--dataset',str(folder(train.value)),'--out',str(root/'optuna'/MODEL/Path(*train.value.split(' / '))),
                      '--profile',load_profile(train_config.value,train.value)['name'],'--profile-dir',str(profile_dir),
                      '--phase',hpo_phase.value,'--stage',hpo_stage.value,'--trials',str(hpo_trials.value),'--epochs',str(hpo_epochs.value),'--start']
                if hpo_phase.value=='refinement':
                    base_path=root/'models'/model_name(train_config.value,train.value)/Path(*train.value.split(' / '))/'checkpoints'/'base-best.pt'
                    if not staged.value or not base_path.is_file():raise ValueError('Önce iki aşamalı Base checkpoint seçin.')
                    args+=['--checkpoint',str(base_path)]
                if hpo_publish.value and hpo_stage.value in ('all','psnr'):args.append('--publish-profile')
                run(args,'hpo.py');refresh_profiles()
            except (Exception,KeyboardInterrupt) as e:print('Optuna durdu:',e,flush=True)
            finally:trb.disabled=teb.disabled=hpo_button.disabled=False
    trb.on_click(on_train);teb.on_click(on_test);hpo_button.on_click(on_hpo)
    display(W.VBox([W.HTML('<h3>RetinexTapetum — Ortak Eğitim ve Test: L_t = L + Λ × T</h3>'),route.panel,
      dataset_refresh,dataset_status,W.HTML('<h4>Eğitim</h4>'),train_config,profile_status,profile_refresh,staged,refine_epochs,W.HTML('İki aşamalı: ayrı kayıt; DecomNet/T/H önce öğrenir, ardından en iyi Base dondurulur ve Refinement öğrenir.'),train,W.VBox(list(nums.values())),W.HBox([resume,overwrite,backup,save]),
      train_png,after,trb,tl,W.HTML('<h4>Bağımsız test</h4>'),trained_test,test_config,test,checkpoint_picker,checkpoint_refresh,
      W.HTML('<b>Testte etkin ağlar (eğitim ağırlıkları değişmez)</b>'),W.VBox(list(net_checks.values())),
      W.HTML('RGB Attention kapalı: T=1. Uzamsal güçlendirme tek başına kapalı: H=1, headroom; ikisi kapalı: L_t=L. Refinement kapalı: artık=0. Wiener High Frequency kapalı: güncel T25 ve geçmiş v5 için yalnız Refinement girdisi sıfırlanır (tarihsel HF26: RGB Attention ve Refinement). Her alt küme ayrı sonuç klasörüne kaydedilir.'),
      W.VBox(list(m.values())),test_png,W.HTML('<b>Ara haritalar (varsayılan: hepsi seçili)</b>'),W.VBox(list(map_checks.values())),W.HBox([test_over,test_backup,test_save]),teb,el,
      W.HTML('<h4>Optuna — Yapısal, algısal, PSNR</h4>'),hpo_phase,hpo_stage,W.HBox([hpo_trials,hpo_epochs]),hpo_publish,hpo_button,hpo_output]))
