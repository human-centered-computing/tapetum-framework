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
    fields=doc.get('fields',{})
    if not isinstance(fields,dict):raise ValueError('Invalid field definitions')
    for key,field in fields.items():
        if not isinstance(field,dict) or field.get('control') not in ('textbox','combobox','checkbox','checkbox_group'):raise ValueError('Invalid control: '+key)
    d=copy.deepcopy(doc['defaults'])
    if isinstance(d.get('metrics'),dict):
        if any(type(k) is not str or type(v) is not bool for k,v in d['metrics'].items()):raise ValueError('Invalid metric flags')
        d['metrics']=[k for k,v in d['metrics'].items() if v]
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
    prior=json.loads(PATH.read_text()) if PATH.is_file() else {'schema_version':1}
    fields=prior.get('fields',{})
    validated=validate({'schema_version':1,'fields':fields,'defaults':values})
    if 'metrics' in validated:
        choices=fields.get('metrics',{}).get('options',[])
        previous=prior.get('defaults',{}).get('metrics',{})
        keys=list(dict.fromkeys([*METRICS,*[x['key'] for x in choices if isinstance(x,dict) and 'key' in x],*list(previous),*validated['metrics']]))
        selected=set(validated['metrics'])
        validated['metrics']={k:k in selected for k in keys}
    PATH.parent.mkdir(parents=True,exist_ok=True)
    doc={'schema_version':1,'fields':fields,'defaults':validated}
    raw=(json.dumps(doc,ensure_ascii=False,indent=2)+'\n').encode()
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
    fields=json.loads(PATH.read_text()).get('fields',{})
    widgets={};groups={};group_panels=[]
    for key,v in downloaded.items():
        spec=fields.get(key,{})
        control=spec.get('control') or ('checkbox' if type(v) is bool else 'textbox')
        label=spec.get('label',key)
        if control=='combobox':
            src=spec.get('options_from')
            opts=[k for k in modes if modes[k]] if src=='paired_datasets' else list(modes) if src=='all_datasets' else spec.get('options',[])
            if v not in opts:raise ValueError('Current standard not in choices: '+key)
            widgets[key]=W.Dropdown(options=opts,value=v,description=label,layout=layout,style=style)
        elif control=='checkbox':
            if type(v) is not bool:raise ValueError('Checkbox requires boolean: '+key)
            widgets[key]=W.Checkbox(value=v,description=label,indent=False)
        elif control=='textbox':
            cls=W.IntText if type(v) is int else W.FloatText if type(v) is float else W.Text if type(v) is str else None
            if cls is None:raise ValueError('Textbox requires scalar: '+key)
            widgets[key]=cls(value=v,description=label,style=style,layout=layout)
        elif control=='checkbox_group':
            options=spec.get('options',[])
            selected=set(v if isinstance(v,list) else [k for k,x in v.items() if x])
            checks={item['key']:W.Checkbox(value=item['key'] in selected,description=item.get('label',item['key']),indent=False,layout=layout) for item in options}
            if len(checks)!=len(options):raise ValueError('Duplicate choice: '+key)
            groups[key]=(checks,options)
            reference_keys={item['key'] for item in options if item.get('requires_reference')}
            remembered={k:checks[k].value for k in reference_keys}
            def reference_state(_=None,checks=checks,reference_keys=reference_keys,remembered=remembered):
                paired=modes.get(widgets['test_dataset'].value,False) if 'test_dataset' in widgets else True
                for k in reference_keys:
                    w=checks[k]
                    if not paired and not w.disabled:remembered[k]=w.value
                    if paired and w.disabled:w.value=remembered[k]
                    w.disabled=not paired
                    if not paired:w.value=False
            if 'test_dataset' in widgets:widgets['test_dataset'].observe(reference_state,names='value')
            reference_state()
            all_btn=W.Button(description='Tüm uygun seçenekler');none_btn=W.Button(description='Seçimleri temizle')
            def set_choices(value,checks=checks,reference_keys=reference_keys,remembered=remembered):
                for k,w in checks.items():
                    if not w.disabled:w.value=value
                    if k in reference_keys:remembered[k]=value
            all_btn.on_click(lambda _, fn=set_choices:fn(True));none_btn.on_click(lambda _,fn=set_choices:fn(False))
            group_panels.extend([W.HTML('<h4>'+label+'</h4>'),W.HBox([all_btn,none_btn])])
            sections=list(dict.fromkeys(i.get('group','Seçenekler') for i in options))
            for section in sections:
                group_panels.extend([W.HTML('<b>'+section+'</b>'),W.VBox([checks[i['key']] for i in options if i.get('group','Seçenekler')==section])])
    started=W.Button(description='Tümüne uygula',button_style='success',layout=W.Layout(width='300px'));bottom=W.Button(description='Tümüne uygula',button_style='success',layout=W.Layout(width='300px'));log=W.Output();status=W.HTML()
    def start(_):
        with log:
            clear_output(wait=True);started.disabled=bottom.disabled=True;status.value="<b>Uygulanıyor…</b>"
            try:
                fresh=copy.deepcopy(downloaded)
                for k,w in widgets.items():fresh[k]=w.value
                for key,(checks,options) in groups.items():
                    if key=='metrics':fresh[key]=[k for k,w in checks.items() if w.value and not w.disabled]+[k for k in downloaded[key] if k not in checks]
                    else:fresh[key]={k:w.value and not w.disabled for k,w in checks.items()}
                errors=apply(fresh)
                sha=hashlib.sha256(PATH.read_bytes()).hexdigest()
                print('Uygulanan standartlar (kaydedilen JSON):',PATH.read_text())
                print('Colab application/standards.json SHA-256:',sha)
                print('Hazır modeller:',', '.join(_callbacks) or 'Modeller açıldığında bu değerleri alacak.')
                status.value=('<b>Standartlar kaydedildi; bazı modeller güncellenemedi.</b>' if errors else '<b>Standartlar kaydedildi ve uygulandı.</b>')
                if errors:print('Uygulanamayan modeller:',errors)
                print('Eğitim veya test başlatılmadı.')
            except Exception as e:
                status.value='<b>Standartlar uygulanamadı; aşağıdaki çıktıyı kontrol edin.</b>'
                print('Standartlar uygulanamadı:',e)
            finally:started.disabled=bottom.disabled=False
    started.on_click(start);bottom.on_click(start)
    from html import escape
    fixed=PATH.with_name('comparison_standard.json')
    fixed_view=W.HTML('<h4>Code Development Standard — salt okunur</h4><details><summary>JSON standardını göster</summary><pre>'+escape(fixed.read_text())+'</pre></details>' if fixed.is_file() else '')
    display(W.VBox([W.HTML('<h3>Ortak standartlar — application/standards.json</h3>'),W.HTML('GitHub standartları; değiştirip Tümüne uygula seçtiğinde Colab application/standards.json güncellenir. Her model yalnız desteklediği alanları alır.'),started,status,*widgets.values(),*group_panels,bottom,log,fixed_view]))
