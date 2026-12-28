"""One joint-training panel; no training until the user clicks Start."""
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT=Path('/content/Retinex-Tapetum-2026')
DRIVE=Path('/content/drive/MyDrive/Retinex-Tapetum-2026')
DATASET='RetinexNet-Dataset'
METRICS='psnr ssim lpips niqe brisque pi loe reflectance-noise illumination-noise relit-noise enhanced-noise visual'.split()
def selection(rgb,spatial,refinement,gate,hf,relight=False):
    if relight and (rgb or spatial or not refinement):
        raise ValueError('RelightNet kontrolü yalnız Refinement açıkken seçilebilir.')
    variant='relight-refinement' if relight else '-'.join(n for n,b in [('rgb',rgb),('spatial',spatial),('refinement',refinement)] if b) or 'decom'
    # Inactive sub-switches are canonicalized, not treated as different experiments.
    gate=bool(gate) if spatial else True
    hf=bool(hf) if refinement else True
    tag=variant+'--darkgate-'+(('on' if gate else 'off') if spatial else 'na')+'--hf-'+(('on' if hf else 'off') if refinement else 'na')
    return variant,gate,hf,tag

def commands(dataset,weights,result,variant,gate,hf,preview=False):
    common=['--variant',variant,'--dataset',str(dataset),'--device','cuda','--darkness-gate' if gate else '--no-darkness-gate','--high-frequency' if hf else '--no-high-frequency']
    exe=[sys.executable,'-u',str(Path(__file__).with_name('workflow.py'))]
    train=exe+['train',*common,'--output',str(weights),'--epochs','100','--batch-size','16','--crop','96','--seed','42','--base','64','--lr','0.0001','--lambda-max','1.35','--resume']+(['--png'] if preview else [])
    test=exe+['test',*common,'--weights',str(weights),'--output',str(result),'--paired','--metrics',*METRICS,'--png']
    return train,test

def show(catalog=None):
    import ipywidgets as W
    from IPython.display import display,clear_output
    from google.colab import output
    output.enable_custom_widget_manager()
    catalog=catalog or {}
    dataset=Path(catalog.get(DATASET,{}).get('local_folder') or ROOT/'datasets'/DATASET)
    def cb(label,value=True):return W.Checkbox(description=label,value=value,indent=False,layout=W.Layout(width='auto'))
    decom=cb('DecomNet (her zaman açık)');decom.disabled=True
    rgb=cb('Tapetum RGB dikkat')
    spatial=cb('Tapetum uzamsal güçlendirme')
    gate=cb('↳ Karanlık kapısı')
    ref=cb('Refinement (artık iyileştirme)')
    hf=cb('↳ Yüksek frekans girdisi')
    relight=cb('RetinexNet RelightNet (Tapetum kapalı kontrolü)',False)
    preview=cb('Eğitim görsellerini de kaydet',False)
    operation=W.Dropdown(description='Çalışma',options=['Result','Test'],value='Result')
    run=W.Button(description='Başlat',button_style='success')
    status=W.HTML(); destination=W.HTML(); log=W.Output()
    controls=[rgb,spatial,ref,gate,hf,relight,preview,operation]
    busy=False
    def refresh(*_):
        gate.disabled=busy or not spatial.value
        hf.disabled=busy or not ref.value
        enabled=not rgb.value and not spatial.value and ref.value
        if not enabled and relight.value:relight.value=False
        relight.disabled=busy or not enabled
        v,g,h,tag=selection(rgb.value,spatial.value,ref.value,gate.value,hf.value,relight.value)
        destination.value=f'<b>Deney:</b> {tag}<br>100 epoch · Crop 96 · Batch 16 · 64 kanal · Seed 42'
    for widget in [rgb,spatial,ref,gate,hf,relight]:widget.observe(refresh,names='value')
    def invoke(cmd):
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
            for line in proc.stdout:print(line,end='',flush=True)
            if proc.wait():raise RuntimeError('İşlem tamamlanamadı; önceki sonuçlar korunuyor.')
    def start(_):
        nonlocal busy
        busy=True;run.disabled=True
        for w in controls:w.disabled=True
        status.value='<b>İşlem sürüyor…</b>'
        with log:
            clear_output(wait=True)
            try:
                v,g,h,tag=selection(rgb.value,spatial.value,ref.value,gate.value,hf.value,relight.value)
                weights=DRIVE/'models'/'JointAblation'/DATASET/tag/'checkpoints'
                result=DRIVE/'results'/'JointAblation'/DATASET/tag
                if not Path('/content/drive/MyDrive').is_dir():
                    from google.colab import drive
                    drive.mount('/content/drive')
                if not all((dataset/x).is_dir() for x in ('Train/Low','Train/Normal','Test/Low','Test/Normal')):
                    raise FileNotFoundError(f'Önce veri setini hazırlayın: {dataset}')
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
                if 'A100' not in gpu:raise RuntimeError(f'Karşılaştırma için A100 gerekli: {gpu}')
                for package,mod in [('lpips','lpips'),('pyiqa','pyiqa'),('scikit-image','skimage')]:
                    if importlib.util.find_spec(mod) is None:subprocess.run([sys.executable,'-m','pip','install',package],check=True)
                train,test=commands(dataset,weights,result,v,g,h,preview.value)
                print('GPU:',gpu,'\nDeney:',tag,'\nAğırlık:',weights,'\nSonuç:',result,flush=True)
                if operation.value=='Result' and not (weights/'complete.json').is_file():invoke(train)
                elif operation.value=='Result':print('Tamamlanmış eğitim korunuyor; test aşamasına geçiliyor.')
                if not (weights/'complete.json').is_file():raise FileNotFoundError('Bu seçim için tamamlanmış eğitim bulunamadı.')
                if (result/'complete.json').is_file():
                    print('Tamamlanmış sonuç korunuyor:',result)
                else:invoke(test)
                status.value='<b>İşlem tamamlandı.</b>'
                print((result/'summary.csv').read_text(),flush=True)
            except (Exception,KeyboardInterrupt) as e:
                status.value='<b>İşlem durdu.</b>';print(str(e),flush=True)
            finally:
                busy=False;run.disabled=False
                for w in controls:w.disabled=False
                refresh()
    run.on_click(start);refresh()
    display(W.VBox([W.HTML('<h3>6.3 — RetinexTapetum: seçilebilir uçtan uca ablasyon</h3>Her seçili ağ sıfırdan birlikte eğitilir. Karanlık kapısı Spatial, yüksek frekans Refinement alt seçeneğidir.'),decom,rgb,spatial,gate,ref,hf,relight,preview,operation,destination,run,status,log]))
