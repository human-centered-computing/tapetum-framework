"""Colab controls for the current staged 5.3 experiment; no automatic training."""
import importlib.metadata
import importlib.util
from pathlib import Path
import subprocess
import sys

ROOT = Path('/content/Retinex-Tapetum-2026')
DRIVE = Path('/content/drive/MyDrive/Retinex-Tapetum-2026')
DATASET = 'RetinexNet-Dataset'
FAMILY = 'RetinexNet-3C-Refinement-Tapetum'
PROTOCOL = 'Staged-Additive-RGB-Direct-Fresh-Refinement-v3'
METRICS = ['psnr','ssim','lpips','niqe','brisque','pi','loe','reflectance-noise','illumination-noise','relit-noise','enhanced-noise','visual']
LABELS = {'rgb':'RGB dikkat','spatial':'Karanlığa duyarlı uzamsal güçlendirme','both':'RGB dikkat + uzamsal güçlendirme','refinement':'Birleşik Tapetum + yeni Refinement','compare':'Dört deneyin sonuç karşılaştırması'}

def paths(catalog=None):
    catalog = catalog or {}
    dataset = Path(catalog.get(DATASET, {}).get('local_folder') or ROOT / 'datasets' / DATASET)
    frozen = DRIVE / 'models' / 'RetinexNet-3C' / DATASET / 'checkpoints'
    cache = ROOT / '_work' / FAMILY / PROTOCOL / 'cache'
    models = DRIVE / 'models' / FAMILY / DATASET / PROTOCOL
    result = DRIVE / 'results' / FAMILY / DATASET / PROTOCOL
    return dataset, frozen, cache, models, result

def command(mode, stage, operation, catalog=None):
    dataset, frozen, cache, models, result = paths(catalog)
    cmd = [sys.executable, '-u', str(Path(__file__).with_name('current.py'))]
    if mode == 'compare':
        return [sys.executable,'-u',str(Path(__file__).with_name('compare_primary.py')),'--output',str(result)]
    mode, stage = ('both','refinement') if mode == 'refinement' else (mode,'tapetum')
    cmd += ['--mode', mode, '--stage', stage, '--test',
            '--dataset', str(dataset), '--frozen', str(frozen), '--cache', str(cache),
            '--models', str(models), '--output', str(result),
            '--tapetum-epochs','100','--refinement-epochs','100','--batch','16','--crop','96',
            '--seed','42','--width','64','--residual-width','32','--lr','0.0001',
            '--refinement-lr','0.001','--metrics',*METRICS]
    if operation == 'Result':
        cmd += ['--train']
    return cmd

def dependencies():
    for package, module in [('tf-keras','tf_keras'),('scikit-image','skimage'),('lpips','lpips'),('pyiqa','pyiqa')]:
        if importlib.util.find_spec(module) is None:
            if package == 'tf-keras':
                package += '==' + '.'.join(importlib.metadata.version('tensorflow').split('.')[:2]) + '.*'
            print('Gerekli kütüphane kuruluyor:', package, flush=True)
            subprocess.run([sys.executable,'-m','pip','install',package],check=True)

def show(mode, catalog=None):
    if mode not in LABELS:
        raise ValueError('Bilinmeyen 5.3 deneyi')
    import ipywidgets as W
    from IPython.display import display, clear_output
    from google.colab import output
    output.enable_custom_widget_manager()
    d,f,c,m,r = paths(catalog)
    stage = 'refinement' if mode == 'refinement' else 'tapetum'
    operation = W.Dropdown(description='Çalışma',options=['Result','Test'],value='Result')
    run = W.Button(description='Karşılaştır' if mode=='compare' else 'Başlat',button_style='success')
    log = W.Output()
    status = W.HTML()
    def start(_):
        run.disabled = True
        operation.disabled = True
        status.value = '<b>İşlem sürüyor…</b>'
        with log:
            clear_output(wait=True)
            try:
                if not Path('/content/drive/MyDrive').is_dir():
                    from google.colab import drive
                    drive.mount('/content/drive')
                if mode != 'compare':
                    if not all((d / x).is_dir() for x in ('Train/Low','Train/Normal','Test/Low','Test/Normal')):
                        raise FileNotFoundError(f'Veri seti hazır değil: {d}. Önce Dataset Manager ile yükleyin.')
                    if not (f/'complete.json').is_file():
                        raise FileNotFoundError(f'RetinexNet-3C eğitimi tamamlanmamış: {f}')
                    if not Path('/usr/bin/nvidia-smi').exists() and subprocess.run(['which','nvidia-smi'],capture_output=True).returncode:
                        raise RuntimeError('GPU bulunamadı. A100 çalışma ortamına bağlanın.')
                    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
                    if 'A100' not in gpu:
                        raise RuntimeError(f'Karşılaştırma için A100 seçin. Mevcut GPU: {gpu}')
                    dependencies()
                    print('GPU:', gpu, '\nVeri:', d, '\nSabit DecomNet:', f, '\nAğırlıklar:', m, '\nSonuçlar:', r, flush=True)
                    print('Aşama:',LABELS[mode],'| Epoch: 100 | Crop: 96 | Batch: 16',flush=True)
                cmd = command(mode,stage,operation.value,catalog)
                with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
                    for line in p.stdout: print(line,end='',flush=True)
                    if p.wait(): raise RuntimeError('İşlem tamamlanamadı. Yukarıdaki hata açıklamasını inceleyin; mevcut sonuçlar korunuyor.')
                status.value = '<b>İşlem tamamlandı.</b>'
                print('Sonuç klasörü:',r,flush=True)
            except (Exception, KeyboardInterrupt) as e:
                status.value = '<b>İşlem durdu.</b>'
                print(str(e),flush=True)
            finally:
                run.disabled=False
                operation.disabled=False
    run.on_click(start)
    description = 'DecomNet ve 5.3.3 birleşik Tapetum sabit. Yeni Wiener Refinement sıfırdan eğitilir; yalnızca bu aşama çalışır.' if mode=='refinement' else 'DecomNet sabit; yalnız seçili Tapetum mekanizması sıfırdan eğitilir ve test edilir. Refinement kullanılmaz.'
    controls = [] if mode=='compare' else [W.HTML(description),operation]
    display(W.VBox([W.HTML(f'<h3>5.3 v3 — {LABELS[mode]} (Toplamsal)</h3>'),*controls,W.HTML(f'Veri: {DATASET}<br>Sonuç: {r}'),run,status,log]))
