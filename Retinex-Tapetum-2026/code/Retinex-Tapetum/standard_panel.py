"""Independent model panel. Importing never trains or tests; no hidden model switches."""
from pathlib import Path
from datetime import datetime
import ast, json, math, os, re, runpy, shutil, subprocess, sys, time, importlib.util
HERE=Path(__file__).resolve().parent
MODEL=HERE.name
ROOT=Path('/content/Retinex-Tapetum-2026')
DRIVE=Path(os.environ.get('RETINEX_DRIVE_BASE','/content/drive/MyDrive/Retinex-Tapetum-2026'))
MODERN=MODEL.startswith('Retinex-Tapetum')
REFINE=MODEL in ('RetinexNet-Refinement','RetinexNet-3C','Retinex-Tapetum','Retinex-Tapetum-Sequence')
SEQUENCE='-Sequence' in MODEL
FULL=('psnr','ssim','lpips')
METRICS=FULL+('niqe','brisque','pi','loe','reflectance-noise','illumination-noise','enhanced-noise','performance','visual')
EXT={'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}

def dataset_key(name):return '-'.join(re.sub('[^a-z0-9]','',p.casefold()) for p in re.split(r'\s*/\s*',name))
def label(name):return name.replace(' / ','-')
def valid_name(name):
    n=name.casefold()
    return not (n.startswith('.') or '.__invalid_' in n or '-backup-' in n or '-rollback-' in n or '.partial' in n or '-run-' in n)
def discover(root):
    out={}
    def pictures(p):return p.is_dir() and any(f.is_file() and f.suffix.lower() in EXT for f in p.iterdir())
    def check(p):
        train=pictures(p/'Train'/'Low') and pictures(p/'Train'/'Normal');test=pictures(p/'Test'/'Low')
        if train or test:out[' / '.join(p.relative_to(root).parts)]=(p,train,test,pictures(p/'Test'/'Normal'))
        return train or test
    if not root.is_dir():return out
    for p in sorted(root.iterdir()):
        if not p.is_dir() or not valid_name(p.name):continue
        if not check(p):
            for q in sorted(p.iterdir()):
                if q.is_dir() and valid_name(q.name):check(q)
    return out

def read_literal(path):
    node=ast.parse(path.read_text()).body
    if len(node)!=1 or not isinstance(node[0],ast.Assign) or len(node[0].targets)!=1 or not isinstance(node[0].targets[0],ast.Name) or node[0].targets[0].id!='PROFILE':raise ValueError('Config must be a single literal PROFILE assignment')
    return ast.literal_eval(node[0].value)
def profile_choices():
    found={}
    for root in (HERE/'config',ROOT/'config'/MODEL,DRIVE/'config'/MODEL,ROOT/'code'/MODEL/'config',DRIVE/'code'/MODEL/'config'):
        for p in sorted(root.glob('config-*.py')):
            if not p.is_symlink() and re.fullmatch(r'config-[a-z0-9-]+\.py',p.name):found[p.stem]=p
    return found

def load_config(name,dataset):
    if MODERN:return runpy.run_path(str(HERE/'config/config.py'))['load_profile'](name,dataset)
    defaults=read_literal(HERE/'config/config.py')['defaults'];files=profile_choices()
    if name=='auto':name='config-'+dataset_key(dataset)
    if name=='default' or name not in files and name=='config-'+dataset_key(dataset):return {'name':'default','status':'default','defaults':defaults}
    if name not in files:raise ValueError('Unknown profile')
    p=files[name];cfg=read_literal(p)
    if set(cfg)-{'defaults','status'}:raise ValueError('Unsupported legacy profile fields')
    for k,v in cfg.get('defaults',{}).items():
        if k not in defaults or type(v) not in (float,int) or not math.isfinite(v) or (v<=0 and not (k=='val_ratio' and v==0)) or (type(defaults[k])==int and type(v)!=int):raise ValueError('Invalid setting '+k)
        defaults[k]=v
    return {'name':name,'status':cfg.get('status','dataset-config'),'defaults':defaults}

def stamp():return datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+str(time.time_ns()%1000000)
def checkpoint_root(dataset,base=False):return DRIVE/'models'/MODEL/label(dataset)/('base-checkpoints' if base and REFINE else 'checkpoints')
def result_root(root,trained,test,target):
    p=root/'results'/MODEL/label(test) if trained==test else root/'resultcross'/MODEL/label(trained)/label(test)
    return p/target if REFINE else p

def safe_promote(src,dst):
    if not (src/'complete.json').is_file():raise ValueError('Incomplete result; previous data preserved')
    dst.parent.mkdir(parents=True,exist_ok=True)
    old=None
    if dst.exists():old=dst.with_name(dst.name+'-backup-'+stamp());dst.rename(old)
    try:src.rename(dst)
    except BaseException:
        if old is not None:old.rename(dst)
        raise

def backup_before_reset(weights):
    if weights.exists():
        if not weights.is_dir():raise ValueError('Checkpoint klasörü geçersiz')
        dst=weights.with_name(weights.name+'-backup-before-reset-'+stamp())
        tmp=dst.with_name('.partial-'+dst.name)
        shutil.copytree(weights,tmp)
        def sizes(p):return {str(f.relative_to(p)):f.stat().st_size for f in p.rglob('*') if f.is_file()}
        if sizes(weights)!=sizes(tmp):raise IOError('Yedekleme doğrulanamadı; eğitim başlatılmadı')
        tmp.rename(dst)
        print('Reset öncesi tarihli yedek:',dst,flush=True)
        return dst

def run(argv,environment=None):
    command=[sys.executable,'-u',*map(str,argv)]
    env=os.environ.copy();env['RETINEX_DRIVE_BASE']=str(DRIVE);env.update(environment or {})
    with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=env) as p:
        for line in p.stdout:
            if not line.startswith('PNG_PREVIEW:'):print(line,end='',flush=True)
        if p.wait():raise RuntimeError('İşlem başarısız; kayıtları kontrol edin.')

def args_for(settings,names):
    return [str(v) for k in names for v in ('--'+k.replace('_','-'),settings[k])]
def deps(metrics=()):
    for pkg,mod,need in [('scikit-image','skimage',True),('scipy','scipy',True),('lpips','lpips','lpips' in metrics),('pyiqa','pyiqa',bool(set(metrics)&{'niqe','brisque','pi'})),('tf-keras','tf_keras',not MODERN)]:
        if need and importlib.util.find_spec(mod) is None:
            if mod=='tf_keras':
                import importlib.metadata as md
                pkg+='=='+'.'.join(md.version('tensorflow').split('.')[:2])+'.*'
            subprocess.run([sys.executable,'-m','pip','install',pkg],check=True)
def mount():
    if not DRIVE.parent.is_dir():
        from google.colab import drive
        drive.mount('/content/drive')

def choose_frozen(dataset):
    if MODERN:
        candidates=[checkpoint_root(dataset,True)/'base-best.pt',checkpoint_root(dataset)/'base-best.pt',
                    DRIVE/'models'/('Retinex-Tapetum-Basic-Sequence' if SEQUENCE else 'Retinex-Tapetum-Basic')/label(dataset)/'checkpoints'/'base-best.pt']
        if not SEQUENCE:candidates.append(DRIVE/'models'/'RetinexTapetum-Staged'/Path(*dataset.split(' / '))/'checkpoints'/'base-best.pt')
        return next((p for p in candidates if p.is_file()),candidates[0])
    base='RetinexNet' if MODEL=='RetinexNet-Refinement' else 'RetinexNet-3C-Basic'
    candidates=[checkpoint_root(dataset,True),DRIVE/'models'/base/label(dataset)/'checkpoints',DRIVE/'models'/base/Path(*dataset.split(' / '))/'checkpoints']
    return next((p for p in candidates if (p/'complete.json').is_file()),candidates[0])

def modern_train_command(data,weights,settings,profile,mode,visual=None,frozen=None,resume=True,overwrite=False):
    if mode=='refinement':
        cmd=[HERE/'refinement_experiment.py','--dataset',data,'--checkpoint',frozen,'--out',weights,'--epochs',str(settings['refinement_epochs']),'--head','shared64','--mode','linear','--alpha',str(settings['refinement_alpha']),'--ssim-weight',str(settings['refinement_ssim']),'--edge-noise-weight',str(settings['refinement_edge_noise']),'--profile-name',profile]
    else:
        cmd=[HERE/'workflow.py','train','--dataset',data,'--output',weights,'--profile',profile,*args_for(settings,('epochs','batch_size','crop','seed','lr','base')),'--backup']
        if SEQUENCE:cmd+=['--decomposition-epochs',str(settings['decomposition_epochs'])]
        if not REFINE or mode=='base':cmd+=['--base-only','--refinement-epochs','0']
        else:cmd+=['--refinement-epochs',str(settings['refinement_epochs']),'--refinement-head','shared64','--residual-mode','linear','--ssim-weight',str(settings['refinement_ssim']),'--edge-noise-weight',str(settings['refinement_edge_noise'])]
    if overwrite:cmd+=['--overwrite']
    elif resume:cmd+=['--resume']
    if visual is not None:cmd+=['--png','--visual-root',visual]
    return list(map(str,cmd))

def legacy_base_train(data,weights,s,visual=None,resume=True,overwrite=False):
    src=HERE/'base_source' if REFINE else HERE
    if weights.exists() and not overwrite:raise FileExistsError('Mevcut Base korunuyor; yeniden eğitim için Üzerine yaz seçin.')
    stage=weights.parent/('.pending-base-'+weights.name+'-'+stamp())
    if resume and not overwrite:
        pending=sorted(weights.parent.glob('.pending-base-'+weights.name+'-*'),reverse=True)
        if pending:stage=pending[0]
    stage.parent.mkdir(parents=True,exist_ok=True)
    one=MODEL in ('RetinexNet','RetinexNet-Refinement'); dest=stage if one else stage/'RetinexNet-3C'
    if not (dest/'complete.json').is_file():
        cmd=[src/'standalone_train.py','--dataset',data,'--model-root',stage,*args_for(s,('epochs_decom','epochs_relight','batch','crop','lr','seed'))]
        if resume and not overwrite:cmd+=['--resume']
        run(cmd,{'RETINEX_TRAIN_VISUAL_ROOT':str(visual or '')})
    safe_promote(dest,weights)
    if not one and stage.is_dir() and not any(stage.iterdir()):stage.rmdir()

def legacy_train(data,weights,s,mode,visual,frozen,resume=True,overwrite=False):
    if weights.exists() and (weights/'complete.json').is_file() and not overwrite:
        raise FileExistsError('Tamamlanmış ağırlık korunuyor; yeniden eğitim için Üzerine yaz seçin.')
    if not REFINE or mode in ('all','base'):
        baseweights=weights if not REFINE or mode=='base' else checkpoint_root_from(weights)
        if not (REFINE and mode=='all' and resume and not overwrite and (baseweights/'complete.json').is_file()):
            legacy_base_train(data,baseweights,s,visual,resume,overwrite)
        frozen=baseweights
    if REFINE and mode in ('all','refinement'):
        if not (frozen/'complete.json').is_file():raise FileNotFoundError('Önce uygun Base eğitilmeli: '+str(frozen))
        cmd=[HERE/'standalone.py','train','--dataset',data,'--frozen',frozen,'--output',weights,'--inputs','low','structure',*args_for(s,('epochs','batch','crop','lr','seed','width','pool','window','strength','val_ratio','w_char','w_ssim'))]
        if not resume or overwrite:cmd+=['--restart']
        if overwrite:cmd+=['--overwrite']
        run(cmd,{'RETINEX_TRAIN_VISUAL_ROOT':str(visual or '')})
def checkpoint_root_from(weights):return weights.with_name('base-checkpoints')

def test_command(data,weights,dest,paired,target,metrics,png,frozen=None):
    if MODERN:
        cmd=[HERE/'workflow.py','test','--dataset',data,'--weights',weights,'--output',dest,'--metrics',*metrics]
        if target=='Base' or not REFINE:cmd+=['--canonical-base']
        if png:cmd+=['--png']
    elif REFINE and target=='Enhanced':cmd=[HERE/'standalone.py','test','--dataset',data,'--frozen',frozen,'--weights',weights,'--output',dest,'--metrics',*metrics]
    else:
        src=HERE/'base_source' if REFINE else HERE
        cmd=[src/'standalone_test.py','--dataset',data,'--weights',weights,'--output',dest,'--device','cuda','--metrics',*metrics]
    if paired:cmd+=['--paired']
    return list(map(str,cmd))

def transfer(local,remote):
    if not local.is_dir():raise FileNotFoundError('Önce yerel çıktı oluşmalı: '+str(local))
    remote.parent.mkdir(parents=True,exist_ok=True)
    staging=remote.with_name('.pending-transfer-'+stamp())
    shutil.copytree(local,staging)
    def manifest(root):
        return {str(p.relative_to(root)):p.stat().st_size for p in root.rglob('*') if p.is_file()}
    if manifest(local)!=manifest(staging):raise IOError('Aktarım eksik; önceki Drive kaydı korundu.')
    backup=None
    if remote.exists():
        backup=remote.with_name(remote.name+'-backup-'+stamp());remote.rename(backup)
    try:staging.rename(remote)
    except BaseException:
        if backup is not None:backup.rename(remote)
        raise
    if backup is not None:print('Tarihli yedek:',backup,flush=True)
    print('Drive kaydı:',remote,flush=True)
    return remote

def show(catalog=None):
    import ipywidgets as W
    from IPython.display import display,clear_output
    try:
        from google.colab import output
        output.enable_custom_widget_manager()
    except ImportError:pass
    data=discover(ROOT/'datasets')
    def options(train):return [k for k,v in data.items() if v[1 if train else 2]] or [('Dataset yok','')]
    def trained_options():
        known={label(k):k for k in data}
        known.update({'LOL-v2-Real_captured':'LOL-v2 / Real_captured','LOL-v2-Synthetic':'LOL-v2 / Synthetic'})
        found={}
        for folder in (DRIVE/'models'/MODEL).glob('*'):
            if not folder.is_dir() or not valid_name(folder.name):continue
            for w in (folder/'checkpoints',folder/'base-checkpoints'):
                if not (w/'complete.json').is_file():continue
                name=known.get(folder.name,folder.name)
                receipt=w/'selected-config.json'
                if receipt.is_file():
                    try:
                        candidate=json.loads(receipt.read_text()).get('dataset','')
                        if candidate and label(candidate)==folder.name:name=candidate
                    except (ValueError,OSError):pass
                found[folder.name]=name
        return sorted(found.values()) or [('Eğitilmiş dataset yok','')]
    style={'description_width':'initial'}
    def dropdown(desc,options,value=None):return W.Dropdown(description=desc,options=options,value=value if value is not None else (options[0][1] if isinstance(options[0],tuple) else options[0]),style=style,layout=W.Layout(width='95%'))
    train=dropdown('Eğitim dataset',options(True));test=dropdown('Test dataset',options(False));trained=dropdown('Eğitilen dataset',trained_options())
    profile=dropdown('Config',[('Otomatik (dataset → default)','auto'),('Default','default')]+[(k,k) for k in sorted(profile_choices())]);profile_info=W.HTML()
    fields={};base_cfg=load_config('default',train.value)['defaults']
    keys=('epochs','refinement_epochs','decomposition_epochs','batch_size','crop','lr','seed','base') if MODERN else ('epochs_decom','epochs_relight','epochs','batch','crop','lr','seed')
    labels={'epochs':'Base epoch' if MODERN else 'Refinement epoch','decomposition_epochs':'DecomNet epoch','refinement_epochs':'Refinement epoch','epochs_decom':'DecomNet epoch','epochs_relight':'RelightNet epoch','batch_size':'Batch','batch':'Batch','crop':'Crop','lr':'Learning rate','seed':'Seed','base':'Base kanalı'}
    for k in keys:
        if k=='decomposition_epochs' and not SEQUENCE or k=='refinement_epochs' and not REFINE or k=='epochs' and not MODERN and not REFINE:continue
        value=base_cfg.get(k,100);fields[k]=(W.IntText if type(value)==int else W.FloatText)(description=labels[k],value=value,style=style,layout=W.Layout(width='49%'))
    mode=dropdown('Eğitim seçimi',[('Tümünü yeniden eğit','all'),('Yalnız Base’i eğit','base'),('Yalnız Refinement’ı eğit','refinement')] if REFINE else [('Base’i eğit','base')])
    test_target=dropdown('Test edilecek çıktı',[('Base','Base'),('Enhanced','Enhanced'),('Her ikisi','Both')] if REFINE else [('Base','Base')], 'Enhanced' if REFINE else 'Base')
    frozen=W.Text(description='Hazır Base checkpoint',style=style,layout=W.Layout(width='98%'));test_override=W.Text(description='Test checkpoint (isteğe bağlı)',style=style,layout=W.Layout(width='98%'));test_base_override=W.Text(description='Test Base yolu (isteğe bağlı)',style=style,layout=W.Layout(width='98%'));saved=W.HTML();busy=False
    train_maps=W.Checkbox(value=False,description='Eğitim ara haritalarını Colab’a kaydet');test_maps=W.Checkbox(value=True,description='Test ara haritalarını Colab’a kaydet')
    after=W.Checkbox(value=True,description='Eğitim tamamlanınca test et')
    resume=W.Checkbox(value=True,description='Eğitime devam et')
    overwrite=W.Checkbox(value=False,description='Üzerine yaz (tarihli yedek otomatik)')
    autosave=W.Checkbox(value=True,description='Sonuçları otomatik Drive’a kaydet',layout=W.Layout(width='98%'))
    resume.observe(lambda c: setattr(overwrite,'value',False) if c['new'] else None,names='value')
    overwrite.observe(lambda c: setattr(resume,'value',False) if c['new'] else None,names='value')
    metrics={k:W.Checkbox(value=True,description=k,indent=False) for k in METRICS};oldfull={k:True for k in FULL}
    train_button=W.Button(description='Eğitimi başlat / devam et',button_style='success',layout=W.Layout(width='49%'));reset_button=W.Button(description='Eğitimi resetle (yedekli)',button_style='warning',layout=W.Layout(width='49%'));test_button=W.Button(description='Testi başlat',button_style='info');save_button=W.Button(description='Colab sonuçlarını Drive’a aktar',button_style='warning',layout=W.Layout(width='98%'));refresh=W.Button(description='Dataset / config yenile',icon='refresh')
    tl=W.Output();el=W.Output();sl=W.Output();latest=[]
    def settings():
        p=load_config(profile.value,train.value);d=dict(p['defaults']);d.update({k:w.value for k,w in fields.items()})
        if MODERN:d.update(refinement_ssim=p['weights']['Refinement']['ssim'],refinement_edge_noise=p['weights']['Refinement']['edge_aware_noise'])
        if any(not math.isfinite(v) or (v<=0 and not (k=='val_ratio' and v==0)) for k,v in d.items()):raise ValueError('Eğitim ayarları geçersiz')
        return d,p
    def change(*_):
        try:
            p=load_config(profile.value,train.value)
            for k,w in fields.items():w.value=p['defaults'].get(k,100)
            profile_info.value=f"<b>Profil:</b> {p['name']} ({p['status']})"
        except Exception as exc:profile_info.value=str(exc)
    def frozen_change(*_):
        if REFINE and train.value:frozen.value=str(choose_frozen(train.value))
        frozen.disabled=mode.value!='refinement'
        for k in ('epochs','decomposition_epochs','epochs_decom','epochs_relight'):
            if k in fields and (MODERN or k!='epochs'):fields[k].disabled=mode.value=='refinement'
        if 'refinement_epochs' in fields:fields['refinement_epochs'].disabled=mode.value=='base'
        if not MODERN and REFINE:fields['epochs'].disabled=mode.value=='base'
    def test_change(*_):
        paired=data.get(test.value,(None,False,False,False))[3]
        for k in FULL:
            if not paired and not metrics[k].disabled:oldfull[k]=metrics[k].value
            metrics[k].disabled=not paired;metrics[k].value=oldfull[k] if paired else False
        if not trained.value:saved.value='<b>Tamamlanmış checkpoint bulunamadı.</b>'
        if trained.value:
            w=checkpoint_root(trained.value);b=choose_frozen(trained.value) if REFINE else w
            info=w/'selected-config.json';name='checkpoint kaydından'
            if info.is_file():
                try:name=json.loads(info.read_text())['profile']['name']
                except (ValueError,KeyError):pass
            saved.value=(f'<b>Checkpoint:</b> {w}<br>Base: {b}' if REFINE else f'<b>Checkpoint:</b> {w}')+f'<br><b>Eğitilen Config:</b> {name}'
    def refresh_all(*_):
        if busy:return
        data.clear();data.update(discover(ROOT/'datasets'))
        for w,kind in ((train,True),(trained,True),(test,False)):
            prev=w.value;op=trained_options() if w is trained else options(kind);w.options=op;w.value=prev if prev in op else op[0][1] if isinstance(op[0],tuple) else op[0]
        prev=profile.value;op=[('Otomatik (dataset → default)','auto'),('Default','default')]+[(k,k) for k in sorted(profile_choices())];profile.options=op;profile.value=prev if prev in [v for _,v in op] else 'auto';change();test_change();frozen_change()
    def set_busy(v):
        nonlocal busy
        busy=v
        for w in (train_button,reset_button,test_button,save_button,refresh):w.disabled=v
    def save_pending(entries):
        for local,remote in sorted(list(entries),key=lambda pair:'Train' in pair[0].parts):
            transfer(local,remote)
            if (local,remote) in latest:latest.remove((local,remote))
    def do_test():
        first=len(latest)
        if test.value not in data or not data[test.value][2] or not trained.value:raise ValueError('Geçerli test ve eğitilen dataset seçin')
        selected=[k for k,w in metrics.items() if w.value and not w.disabled];deps(selected)
        if not selected:raise ValueError('Metrik seçin')
        targets=['Base','Enhanced'] if test_target.value=='Both' else [test_target.value]
        for target in targets:
            w=checkpoint_root(trained.value);f=None
            if REFINE:
                f=choose_frozen(trained.value)
                if target=='Base':
                    basepath=checkpoint_root(trained.value,True)
                    if MODERN:
                        w=basepath if (basepath/'complete.json').is_file() else w if (w/'complete.json').is_file() else f.parent
                    else:w=f
                elif not MODERN and not (f/'complete.json').is_file() and not test_base_override.value:raise FileNotFoundError('Refinement için Base checkpoint eksik')
                if test_base_override.value:
                    override=Path(test_base_override.value);f=override
                    if target=='Base':w=override.parent if MODERN and override.is_file() else override
            if test_override.value and (not REFINE or target=='Enhanced'):w=Path(test_override.value)
            if not (w/'complete.json').is_file():raise FileNotFoundError('Tamamlanmış checkpoint bulunamadı: '+str(w))
            dest=result_root(ROOT,trained.value,test.value,target)
            if dest.exists():dest=dest.with_name(dest.name+'-run-'+stamp())
            run(test_command(data[test.value][0],w,dest,data[test.value][3],target,selected,test_maps.value,f),{'RETINEX_TEST_INTERMEDIATE':'1' if test_maps.value else '0'})
            if not (dest/'complete.json').is_file():raise RuntimeError('Test tamamlanma kaydı yok')
            latest.append((dest,result_root(DRIVE,trained.value,test.value,target)));print('Test sonucu:',dest,flush=True)
            print((dest/'summary.csv').read_text() if (dest/'summary.csv').is_file() else (dest/'complete.json').read_text(),flush=True)
        if autosave.value:save_pending(latest[first:])
    def on_train(_, reset=False):
        with tl:
            clear_output(wait=True);set_busy(True)
            try:
                mount();deps();s,p=settings();first=len(latest)
                if train.value not in data or not data[train.value][1]:raise ValueError('Geçerli eğitim dataset seçin')
                import torch
                if not torch.cuda.is_available():raise RuntimeError('GPU bulunamadı; eğitim başlatılmadı')
                base=not REFINE or mode.value=='base';w=checkpoint_root(train.value,base and REFINE)
                visual=ROOT/'Train'/MODEL/label(train.value)/stamp() if train_maps.value else None
                selected=Path(frozen.value) if REFINE and mode.value=='refinement' else None
                if selected is not None and not (selected.is_file() if MODERN else (selected/'complete.json').is_file()):raise FileNotFoundError('Geçerli Base checkpoint seçin')
                if reset:
                    backup_before_reset(w)
                    if not MODERN and REFINE and mode.value=='all':backup_before_reset(checkpoint_root(train.value,True))
                print(MODEL,'|',mode.label,'| Config:',p['name'],'|',train.value,flush=True)
                if MODERN:run(modern_train_command(data[train.value][0],w,s,profile.value,mode.value,visual,selected,not reset,reset))
                else:legacy_train(data[train.value][0],w,s,mode.value,visual,selected,not reset,reset)
                if visual is not None and visual.is_dir():latest.append((visual,DRIVE/'results'/MODEL/label(train.value)/'Train'/visual.name))
                (w/'selected-config.json').write_text(json.dumps({'dataset':train.value,'profile':p,'effective_settings':s},indent=2,ensure_ascii=False))
                receipt=json.loads((w/'complete.json').read_text());hist=receipt.get('history',[])
                if not hist and (w/'history.json').is_file():hist=json.loads((w/'history.json').read_text())
                phases=sorted({r.get('phase','refinement' if REFINE and not base else 'base') for r in hist})
                for phase in phases:
                    rows=[r for r in hist if r.get('phase','refinement' if REFINE and not base else 'base')==phase and ('validation' in r or 'validation_loss' in r)]
                    if rows:
                        best=min(rows,key=lambda r:r.get('validation',r.get('validation_loss',float('inf'))));print('Best',phase,'epoch:',best.get('phase_epoch',best.get('epoch')),flush=True)
                print('Checkpoint Drive:',w,flush=True)
                if after.value:
                    trained.options=trained_options();trained.value=train.value
                    test.options=options(False)
                    if train.value not in test.options:raise ValueError('Eğitilen datasetin Test bölümü hazır değil.')
                    test.value=train.value;test_target.value='Base' if base else 'Both' if REFINE else 'Base';do_test()
                else:trained.options=trained_options()
                if autosave.value:save_pending(latest[first:])
            except (Exception,KeyboardInterrupt) as exc:print('Durduruldu:',exc,flush=True)
            finally:set_busy(False)
    def on_test(_):
        with el:
            clear_output(wait=True);set_busy(True)
            try:mount();do_test()
            except (Exception,KeyboardInterrupt) as exc:print('Test durdu:',exc,flush=True)
            finally:set_busy(False)
    def on_save(_):
        with sl:
            clear_output(wait=True);set_busy(True)
            try:
                mount()
                if not latest:raise ValueError('Bu panelde henüz aktarılacak sonuç yok.')
                save_pending(latest)
            except Exception as exc:print('Aktarım durdu:',exc,flush=True)
            finally:set_busy(False)
    train.observe(change,names='value');profile.observe(change,names='value');train.observe(frozen_change,names='value');mode.observe(frozen_change,names='value');test.observe(test_change,names='value');trained.observe(test_change,names='value');refresh.on_click(refresh_all)
    train_button.on_click(on_train);reset_button.on_click(lambda b:on_train(b,True));test_button.on_click(on_test);save_button.on_click(on_save);change();frozen_change();test_change()
    import builtins
    if not hasattr(builtins,'_retinex_dataset_refresh_callbacks'):builtins._retinex_dataset_refresh_callbacks={}
    builtins._retinex_dataset_refresh_callbacks[MODEL]=refresh_all
    training=[train,profile,profile_info,mode]+([frozen] if REFINE else [])+[W.HBox([w for w in list(fields.values())[i:i+2]]) for i in range(0,len(fields),2)]+[train_maps,after,W.HBox([train_button,reset_button]),tl]
    testing=[trained,test,test_target,saved,test_override]+([test_base_override] if REFINE else [])+[W.VBox([W.HBox(list(metrics.values())[i:i+3]) for i in range(0,len(metrics),3)]),test_maps,test_button,el]
    hpo_phase=dropdown('Optuna aşaması',[('Base + Refinement (Train içi)','all'),('Base','base'),('Refinement (aramaya özel Base)','refinement')]);hpo_trials=W.IntText(description='Her hedef için deneme',value=12);hpo_epochs=W.IntText(description='Deneme epoch',value=100);hpo_start=W.Button(description='Optuna aramasını başlat',button_style='warning');hpo_log=W.Output()
    def search(_):
        with hpo_log:
            clear_output(wait=True);set_busy(True);hpo_start.disabled=True
            try:
                mount();deps(('ssim','psnr','lpips'))
                if not train.value or train.value not in data:raise ValueError('Eğitim dataset seçin')
                if hpo_trials.value<1 or hpo_epochs.value<1:raise ValueError('Pozitif arama bütçesi gerekli')
                if importlib.util.find_spec('optuna') is None:subprocess.run([sys.executable,'-m','pip','install','optuna'],check=True)
                cfg=DRIVE/'code'/MODEL/'config';out=DRIVE/'optuna'/MODEL/label(train.value)
                cmd=[HERE/'optimization.py','--dataset',data[train.value][0],'--out',out,'--phase',hpo_phase.value,'--profile',profile.value,'--trials',str(hpo_trials.value),'--epochs',str(hpo_epochs.value),'--start','--publish-profile','--profile-dir',cfg]
                # HPO fits a separate inner-Train Base; never use full-Train benchmark weights.
                run(cmd)
                selected=cfg/('config-'+dataset_key(train.value)+'.py')
                local=ROOT/'code'/MODEL/'config'/selected.name;local.parent.mkdir(parents=True,exist_ok=True)
                tmp=local.with_suffix('.partial');shutil.copyfile(selected,tmp);tmp.replace(local)
                print('Sadece seçili config kod klasörüne kaydedildi:',selected,flush=True)
            except (Exception,KeyboardInterrupt) as exc:print('Arama durdu:',exc,flush=True)
            finally:set_busy(False);hpo_start.disabled=False;refresh_all()
    hpo_start.on_click(search)
    display(W.VBox([refresh,W.HTML('<h4>Eğitim</h4>'),W.VBox(training,layout=W.Layout(border='1px solid #bbb',padding='10px')),W.HTML('<h4>Test</h4>'),W.VBox(testing,layout=W.Layout(border='1px solid #bbb',padding='10px')),W.HTML('Checkpoint her zaman Drive’a gider. Görseller önce Colab’a yazılır, kayıt açıkken işlem sonunda Drive’a aktarılır. Mevcut hedef otomatik tarihli yedeklenir.'),autosave,save_button,sl,W.HTML("<h4>Optuna (yalnız Train içinde; Test kullanılmaz)</h4>"),hpo_phase,hpo_trials,hpo_epochs,hpo_start,hpo_log]))
