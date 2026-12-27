"""One shared source of session defaults; model panels bind only supported keys."""
from pathlib import Path
import copy,hashlib,json,urllib.request

URL='https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/main/Retinex-Tapetum-2026/application/standards.json'
PATH=Path(__file__).resolve().parents[1]/'application'/'standards.json'
FULL={'psnr','ssim','lpips'}
PAIRED=['RetinexNet-Dataset','LOL-v1','LOL-v2 / Real_captured','LOL-v2 / Synthetic','UHD-LL down4','UHD-LL 4K','LSRW / Huawei','LSRW / Nikon','LoLI-Street']
UNPAIRED=['LIME','DICM','MEF','NPE','VV']
METRICS=('psnr','ssim','lpips','niqe','brisque','pi','loe','reflectance-noise','illumination-noise','relit-noise','enhanced-noise','performance','visual')
_state=None
_callbacks={}

def validate(doc):
    if not isinstance(doc,dict) or doc.get('schema_version')!=1 or not isinstance(doc.get('defaults'),dict):raise ValueError('Unsupported standards schema')
    d=copy.deepcopy(doc['defaults'])
    for key in ('epochs','batch','crop'):
        if key in d and (type(d[key]) is not int or d[key]<1):raise ValueError('Invalid '+key)
    if 'seed' in d and (type(d['seed']) is not int or not 0<=d['seed']<2**32):raise ValueError('Invalid seed')
    for key in ('save_to_drive','resume','overwrite','backup','auto_test'):
        if key in d and type(d[key]) is not bool:raise ValueError('Invalid '+key)
    for key in ('train_dataset','test_dataset'):
        if key in d and (not isinstance(d[key],str) or not d[key].strip()):raise ValueError('Invalid '+key)
    if 'mode' in d and d['mode'] not in ('Test','Result'):raise ValueError('Invalid mode')
    if 'metrics' in d and (not isinstance(d['metrics'],list) or any(type(k) is not str for k in d['metrics']) or len(set(d['metrics']))!=len(d['metrics'])):raise ValueError('Invalid metrics')
    return d

def read_github():
    with urllib.request.urlopen(URL,timeout=30) as response:raw=response.read(65537)
    if len(raw)>65536:raise ValueError('Standards file exceeds 64 KiB')
    values=validate(json.loads(raw))
    PATH.parent.mkdir(parents=True,exist_ok=True)
    tmp=PATH.with_suffix('.json.partial');tmp.write_bytes(raw);tmp.replace(PATH)
    return values,hashlib.sha256(raw).hexdigest()

def current():
    # The local application file is the session's source of truth.
    if PATH.is_file():
        return validate(json.loads(PATH.read_text()))
    values,_=read_github()
    return values

def save_local(values):
    validated=validate({'schema_version':1,'defaults':values})
    PATH.parent.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps({'schema_version':1,'defaults':validated},ensure_ascii=False,indent=2)+'\n').encode()
    tmp=PATH.with_suffix('.json.partial');tmp.write_bytes(raw);tmp.replace(PATH)
    return hashlib.sha256(raw).hexdigest()

def bind(values,mapping):
    """Missing/unsupported model fields are intentionally ignored."""
    for key,widgets in mapping.items():
        if key not in values:continue
        v=values[key]
        for widget in widgets:
            if hasattr(widget,'options') and v not in widget.options:continue
            widget.value=v

def register(model,callback):
    callback(current());_callbacks[model]=callback

def apply(values):
    global _state
    d=validate({'schema_version':1,'defaults':values})
    # Apply only panel-supported fields; new panels read the same snapshot.
    save_local(d)
    _state=copy.deepcopy(d)
    errors={}
    for model,callback in list(_callbacks.items()):
        try:callback(copy.deepcopy(d))
        except Exception as exc:errors[model]=str(exc)
    return errors

def show(catalog=None):
    import ipywidgets as W
    from IPython.display import display,clear_output
    try:
        from google.colab import output
        output.enable_custom_widget_manager()
    except ImportError:pass
    downloaded, digest=read_github()
    modes={k:True for k in PAIRED};modes.update({k:False for k in UNPAIRED})
    for key,row in (catalog or {}).items():
        mode=str(row.get('mode','')).lower()
        if mode=='paired':modes[key]=True
        elif mode in ('unpaired','no_reference','no-reference','unpaired_rgb','unpaired-rgb','reference-free'):modes[key]=False
    layout=W.Layout(width='95%');style={'description_width':'initial'}
    widgets={}
    for key in ('train_dataset','test_dataset'):
        opts=[k for k in modes if key=='test_dataset' or modes[k]]
        if key in downloaded:
            val=downloaded[key]
            if val not in opts:raise ValueError('Standard dataset unavailable: '+val)
            widgets[key]=W.Dropdown(options=opts,value=val,description=key,layout=layout,style=style)
    for key in ('epochs','batch','crop','seed'):
        if key in downloaded:widgets[key]=W.IntText(value=downloaded[key],description=key,style=style)
    if 'mode' in downloaded:widgets['mode']=W.Dropdown(value=downloaded['mode'],options=['Test','Result'],description='Çalışma türü',style=style)
    for key,title in [('save_to_drive','Drive’a kaydet'),('resume','Eğitime devam et'),('overwrite','Üzerine yaz'),('backup','Eskisini yedekle'),('auto_test','Eğitimden sonra test')]:
        if key in downloaded:widgets[key]=W.Checkbox(value=downloaded[key],description=title,indent=False)
    # Future scalar standards render by value type; only models explicitly
    # binding the corresponding key consume it.
    for key,v in downloaded.items():
        if key in widgets or key=='metrics':continue
        if type(v) is bool:widgets[key]=W.Checkbox(value=v,description=key,indent=False)
        elif type(v) is int:widgets[key]=W.IntText(value=v,description=key,style=style)
        elif type(v) is float:widgets[key]=W.FloatText(value=v,description=key,style=style)
        elif type(v) is str:widgets[key]=W.Text(value=v,description=key,style=style,layout=layout)
    metric_checks={};metric_panel=[]
    if 'metrics' in downloaded:
        labels={'psnr':'PSNR','ssim':'SSIM','lpips':'LPIPS','niqe':'NIQE','brisque':'BRISQUE','pi':'PI','loe':'LOE','reflectance-noise':'Yansıma gürültüsü','illumination-noise':'Aydınlatma gürültüsü','relit-noise':'İyileştirilmiş aydınlatma gürültüsü','enhanced-noise':'Son görüntü gürültüsü','performance':'Performans (parametre, süre, FPS)','visual':'Görsel karşılaştırma'}
        metric_checks={k:W.Checkbox(value=k in downloaded['metrics'],description=labels[k],indent=False,layout=W.Layout(width='95%')) for k in METRICS}
        remembered={k:metric_checks[k].value for k in FULL}
        def reference_state(_=None):
            paired=modes.get(widgets['test_dataset'].value,False) if 'test_dataset' in widgets else True
            for k in FULL:
                w=metric_checks[k]
                if not paired and not w.disabled:remembered[k]=w.value
                if paired and w.disabled:w.value=remembered[k]
                w.disabled=not paired
                if not paired:w.value=False
        if 'test_dataset' in widgets:widgets['test_dataset'].observe(reference_state,names='value')
        reference_state()
        all_btn=W.Button(description='Tüm uygun metrikler')
        none_btn=W.Button(description='Seçimleri temizle')
        def set_metrics(value):
            for k,w in metric_checks.items():
                if not w.disabled:w.value=value
                if k in FULL:remembered[k]=value
        all_btn.on_click(lambda _:set_metrics(True));none_btn.on_click(lambda _:set_metrics(False))
        metric_panel=[W.HTML('<h4>Metrikler</h4>'),W.HBox([all_btn,none_btn]),W.HTML('<b>Referanslı</b>'),W.VBox([metric_checks[k] for k in ('psnr','ssim','lpips')]),W.HTML('<b>Referanssız</b>'),W.VBox([metric_checks[k] for k in ('niqe','brisque','pi','loe')]),W.HTML('<b>Gürültü ve performans</b>'),W.VBox([metric_checks[k] for k in METRICS[7:]])]
    started=W.Button(description='Tümüne uygula',button_style='success',layout=W.Layout(width='300px'));log=W.Output()
    def start(_):
        with log:
            clear_output(wait=True);started.disabled=True
            try:
                fresh=copy.deepcopy(downloaded)
                for k,w in widgets.items():fresh[k]=w.value
                if metric_checks:fresh['metrics']=[k for k,w in metric_checks.items() if w.value and not w.disabled]+[k for k in downloaded['metrics'] if k not in METRICS]
                errors=apply(fresh)
                sha=hashlib.sha256(PATH.read_bytes()).hexdigest()
                print('Uygulanan standartlar:',json.dumps(fresh,ensure_ascii=False,indent=2))
                print('Colab application/standards.json SHA-256:',sha)
                print('Hazır modeller:',', '.join(_callbacks) or 'Modeller açıldığında bu değerleri alacak.')
                if errors:print('Uygulanamayan modeller:',errors)
                print('Eğitim veya test başlatılmadı.')
            except Exception as e:print('Standartlar uygulanamadı:',e)
            finally:started.disabled=False
    started.on_click(start)
    display(W.VBox([W.HTML('<h3>Ortak standartlar — application/standards.json</h3>'),W.HTML('GitHub standartları; değiştirip Tümüne uygula seçtiğinde Colab application/standards.json güncellenir. Her model yalnız desteklediği alanları alır.'),*widgets.values(),*metric_panel,started,log]))
