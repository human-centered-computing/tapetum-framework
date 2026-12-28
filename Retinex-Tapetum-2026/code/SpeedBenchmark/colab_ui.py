"""Separate read-only Colab speed and parameter comparison."""
import importlib.util
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path('/content/Retinex-Tapetum-2026')
DRIVE=Path('/content/drive/MyDrive/Retinex-Tapetum-2026')
DATASET='RetinexNet-Dataset'
BASE=('RetinexNet','RetinexNet-3C','RetinexNet-Refinement','RetinexNet-3C-Refinement','RetinexTapetum')
def completed(path):return (path/'complete.json').is_file()
def discover(models):
    config={};missing=[]
    def add(name,**values):
        if all(completed(p) for p in values.values()):config[name]={k:str(v) for k,v in values.items()}
        else:missing.append(name)
    native=models/'RetinexNet'/DATASET/'checkpoints'
    native3=models/'RetinexNet-3C'/DATASET/'checkpoints'
    for name in BASE:
        paths={'weights':models/('RetinexTapetum-Additive-v2' if name=='RetinexTapetum' else name)/DATASET/'checkpoints'}
        if name.endswith('-Refinement'):paths['frozen']=native3 if '-3C-' in name else native
        add(name,**paths)
    stage=models/'RetinexNet-3C-Refinement-Tapetum'/DATASET/'Staged-Additive-Headroom-Fresh-Refinement-v2'
    for mode in ('rgb','spatial','both'):
        prefix='RetinexNet-3C-Tapetum-'+(mode.upper() if mode=='rgb' else mode.title())
        candidates=[p for p in stage.glob(mode+'-tapetum__*') if completed(p)]
        refs=[p for p in stage.glob(mode+'-refinement__*') if completed(p)]
        if len(candidates)==1:
            tap=candidates[0];add(prefix,tapetum=tap,frozen=native3)
            sha=json.loads((tap/'complete.json').read_text())['best_sha']
            refs=[p for p in refs if json.loads((p/'complete.json').read_text())['protocol'].get('tapetum_sha')==sha]
            if len(refs)==1:add(prefix+'-Refinement',tapetum=tap,frozen=native3,refinement=refs[0])
            else:missing.append(prefix+'-Refinement'+' (eksik veya birden çok uyumlu kayıt)')
        else:missing.append(prefix+' (eksik veya birden çok tamamlanmış kayıt)')
    spec=importlib.util.spec_from_file_location('speed_benchmark_registry',Path(__file__).with_name('benchmark.py'))
    registry=importlib.util.module_from_spec(spec);spec.loader.exec_module(registry)
    for path in sorted((models/'JointAblation'/DATASET).glob('*/checkpoints')):
        key='JointAblation/'+path.parent.name
        if completed(path) and key in registry.JOINT:config[key]={'weights':str(path)}
    return config,missing

def show(catalog=None):
    import ipywidgets as W
    from IPython.display import display,clear_output
    from google.colab import output
    output.enable_custom_widget_manager()
    dataset=Path((catalog or {}).get(DATASET,{}).get('local_folder') or ROOT/'datasets'/DATASET)
    scan=W.Button(description='Tamamlanan modelleri bul')
    run=W.Button(description='Hız testini başlat',button_style='success',disabled=True)
    size=W.Dropdown(options=[('256 × 256',256),('512 × 512',512),('1024 × 1024',1024)],value=256,description='Çözünürlük')
    models=W.VBox();status=W.HTML();log=W.Output();checks={};config={}
    def refresh(_):
        nonlocal config
        with log:
            clear_output(wait=True)
            try:
                if not Path('/content/drive/MyDrive').is_dir():
                    from google.colab import drive
                    drive.mount('/content/drive')
                config,missing=discover(DRIVE/'models')
                checks.clear()
                for name in config:checks[name]=W.Checkbox(description=name,value=True,indent=False,layout=W.Layout(width='auto'))
                models.children=tuple(checks.values());run.disabled=not bool(config)
                print('Hazır modeller:',len(config),'\nHenüz hazır olmayan / belirsiz:',', '.join(missing) or 'Yok')
                print('Tamamlanan 6.3 deneyleri ayrıca otomatik listelenir.')
            except Exception as e:print(str(e))
    def start(_):
        run.disabled=True;scan.disabled=True;size.disabled=True
        for box in checks.values():box.disabled=True
        status.value='<b>Ölçüm sürüyor…</b>'
        with log:
            clear_output(wait=True)
            try:
                chosen={k:config[k] for k,v in checks.items() if v.value}
                if not chosen:raise ValueError('En az bir model seçin.')
                if not (dataset/'Test'/'Low').is_dir():raise FileNotFoundError('Test/Low hazır değil: '+str(dataset))
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
                if len(gpu.splitlines())!=1 or 'A100' not in gpu:raise RuntimeError('Tek A100 GPU gerekli: '+gpu)
                if importlib.util.find_spec('tf_keras') is None:
                    import importlib.metadata as md
                    subprocess.run([sys.executable,'-m','pip','install','tf-keras=='+'.'.join(md.version('tensorflow').split('.')[:2])+'.*'],check=True)
                out=DRIVE/'benchmarks'/DATASET/(datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')+'-'+str(size.value))
                with tempfile.TemporaryDirectory() as tmp:
                    settings=Path(tmp)/'config.json';settings.write_text(json.dumps(chosen))
                    cmd=[sys.executable,'-u',str(Path(__file__).with_name('benchmark.py')),'--config',str(settings),'--images',str(dataset),'--output',str(out),'--width',str(size.value),'--height',str(size.value),'--warmup','10','--repeats','10','--device','cuda']
                    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
                        for line in proc.stdout: print(line,end='',flush=True)
                        if proc.wait():raise RuntimeError('Hız ölçümü başarısız; önceki sonuçlar korunuyor.')
                import pandas as pd
                display(pd.read_csv(out/'speed_summary.csv'))
                print('Dosyalar:',out)
                status.value='<b>Ölçüm tamamlandı.</b>'
            except (Exception,KeyboardInterrupt) as e:
                print(str(e),flush=True);status.value='<b>Ölçüm durdu.</b>'
            finally:
                run.disabled=not bool(config);scan.disabled=False;size.disabled=False
                for box in checks.values():box.disabled=False
    scan.on_click(refresh);run.on_click(start)
    display(W.VBox([W.HTML('<h2>7. Hız ve model karmaşıklığı karşılaştırması</h2>Önce GPU eğitimlerinin bitmesini bekleyin. Aynı A100, aynı görüntüler, batch 1, 10 ısınma ve 10 tekrar; eğitim, dosya okuma ve kalite metrikleri süreye dahil değil. FPS, gecikme ve parametre karşılaştırması ayrı kaydedilir.'),scan,models,size,run,status,log]))
