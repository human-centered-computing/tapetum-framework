# @title RetinexNet-3C seçilebilir artık iyileştirme
# @markdown Sabit temel: eğitilmiş RetinexNet-3C nihai RGB sonucu. Ek girdiler ve kayıplar seçilebilir; her kombinasyon ayrı eğitim ağırlığına sahiptir.
DATASET = "UHD-LL down4" # @param ["LOL-v1","LOL-v2 / Real_captured","LOL-v2 / Synthetic","UHD-LL down4","UHD-LL 4K","LSRW / Huawei","LSRW / Nikon","LoLI-Street"]
FULL_EXPERIMENT = "full-20261226-v1" # @param {type:"string"}
EXPERIMENT = "wiener-residual-v1" # @param {type:"string"}
EPOCHS = 120 # @param {type:"integer"}
BATCH = 16 # @param {type:"integer"}
CROP = 48 # @param {type:"integer"}
LR = 0.001 # @param {type:"number"}
SEED = 42 # @param {type:"integer"}
WIDTH = 32 # @param {type:"integer"}
WIENER_WINDOW = 3 # @param {type:"integer"}
WIENER_STRENGTH = 1.0 # @param {type:"number"}
HF_POOL = 15 # @param {type:"integer"}
# @markdown **Ek girdiler: temel RGB sabit. Seçilmeyen bilgiler sıfırlanır, ağ kapasitesi değişmez.**
INPUT_LOW = True # @param {type:"boolean"}
# @markdown Orijinal düşük ışık RGB; renk ve ayrıntı ipuçları.
INPUT_REFLECTANCE = False # @param {type:"boolean"}
# @markdown Yansıma RGB.
INPUT_ILLUMINATION = False # @param {type:"boolean"}
# @markdown İlk aydınlatma RGB.
INPUT_RELIT = False # @param {type:"boolean"}
# @markdown RelightNet iyileştirilmiş aydınlatma RGB.
INPUT_CLEAN_REFLECTANCE = False # @param {type:"boolean"}
# @markdown Kanal bazlı Wiener temizlenmiş yansıma.
INPUT_CLEAN_ILLUMINATION = False # @param {type:"boolean"}
# @markdown Kanal bazlı Wiener temizlenmiş aydınlatma.
INPUT_STRUCTURE = False # @param {type:"boolean"}
# @markdown Temiz R × temiz L; parlaklık, 15x15 yerel ortalama çıkarımı; tek kanallı yüksek frekans.
# @markdown **Kayıp fonksiyonları: normal referans hedefi.**
CHARBONNIER = True # @param {type:"boolean"}
CHAR_WEIGHT = 1.0 # @param {type:"number"}
# @markdown Charbonnier: piksel ve renk hatası.
SSIM = True # @param {type:"boolean"}
SSIM_WEIGHT = 0.35 # @param {type:"number"}
# @markdown SSIM: yapısal benzerlik hatası.
# @markdown **Test ölçümleri, aynı normal referans ve görüntüler.**
PSNR = True # @param {type:"boolean"}
# @markdown PSNR: dB, yüksek daha iyi.
SSIM_METRIC = True # @param {type:"boolean"}
# @markdown SSIM: yüksek daha iyi.
LPIPS = True # @param {type:"boolean"}
# @markdown LPIPS: düşük daha iyi.
NOISE = True # @param {type:"boolean"}
# @markdown Düz bölgelerde göreceli RMS gürültü; düşük daha iyi.
VISUAL = True # @param {type:"boolean"}
PERFORMANCE = True # @param {type:"boolean"}
# @markdown Hız: aynı görüntüde temel ve artık ağın toplam çıkarım süresi, FPS, ek parametre.
SAVE_TO_DRIVE = True # @param {type:"boolean"}
RUN_PAIR = True # @param {type:"boolean"}
# @markdown Açıkken önce Low, sonra Low+Wiener eğitimleri; ardından iki test ve ortak karşılaştırma. Kapalıysa yalnız elle seçilen girdiler.
RUN_TRAIN = True # @param {type:"boolean"}
RUN_TEST = True # @param {type:"boolean"}
RUN_COMPARISON = True # @param {type:"boolean"}
from pathlib import Path
import subprocess,sys,json,hashlib,urllib.request,os
# Sadece 6.2 kaynakları ayrı alana; 6.1 kaynak ve ağırlıkları değişmez.
base=Path('/content/Retinex-Tapetum-2026')
root=base/'6.2-source'/'source'
source=root/'Tests'/'5-RetinexNet-3C-Detail'
full_code=root/'Tests'/'6-RetinexNet-Full'
drive=Path('/content/drive/MyDrive/Retinex-Tapetum-2026')
parts=DATASET.split(' / ')
dataset=base/'datasets'/Path(*parts)
frozen=drive/'models'/'RetinexNet-Full'/Path(*parts)/FULL_EXPERIMENT/'RetinexNet-3C'
storage=drive if SAVE_TO_DRIVE else base
inputs=[k for k,v in [('low',INPUT_LOW),('reflectance',INPUT_REFLECTANCE),('illumination',INPUT_ILLUMINATION),('relit',INPUT_RELIT),('clean-reflectance',INPUT_CLEAN_REFLECTANCE),('clean-illumination',INPUT_CLEAN_ILLUMINATION),('structure',INPUT_STRUCTURE)] if v]
identity=dict(inputs=inputs,epochs=EPOCHS,batch=BATCH,crop=CROP,lr=LR,seed=SEED,width=WIDTH,window=WIENER_WINDOW,strength=WIENER_STRENGTH,pool=HF_POOL,char=CHAR_WEIGHT if CHARBONNIER else 0,ssim=SSIM_WEIGHT if SSIM else 0,full=FULL_EXPERIMENT)
run_id=EXPERIMENT+'__'+('-'.join(inputs) or 'base-only')+'__'+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
model_root=storage/'models'/'RetinexNet-3C-Wiener-Residual'/Path(*parts)/run_id
metrics=[k for k,v in [('psnr',PSNR),('ssim',SSIM_METRIC),('lpips',LPIPS),('noise',NOISE),('performance',PERFORMANCE),('visual',VISUAL)] if v]
out=storage/'tests'/'2-Wiener-Residual'/Path(*parts)/run_id/('test-'+'-'.join(metrics))
print('Seçili deney:',run_id,'\nAğırlıklar:',model_root,'\nTest:',out,flush=True)
if RUN_TRAIN or RUN_TEST or RUN_COMPARISON:
    for name in (FULL_EXPERIMENT,EXPERIMENT):
        if not name or name in ('.','..') or '/' in name or chr(92) in name:raise ValueError('Geçerli deney adı girin.')
    if (RUN_TEST or RUN_COMPARISON) and not metrics:raise ValueError('En az bir test ölçütü seçin.')
    if not CHARBONNIER and not SSIM:raise ValueError('En az bir kayıp seçin.')
    from google.colab import drive as colab_drive
    if not drive.is_dir():colab_drive.mount('/content/drive')
    if not (frozen/'complete.json').is_file():raise FileNotFoundError('Önce tam RetinexNet-3C eğitimi bitmeli.')
    # Sabit, doğrulanmış GitHub kaynak revizyonu.
    rev='45cf011c3b3f0542cee3b44e76e22eb3638c8e7a'
    raw='https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/'+rev+'/Retinex-Tapetum-2026/source/'
    files={'Tests/5-RetinexNet-3C-Detail/wiener_workflow.py':'218cb52bc2105d1bd88059689414f2f34ae48207f2f2e01d7f657a72e66014a9','Tests/5-RetinexNet-3C-Detail/wiener_residual.py':'9365cbd6fe72919b06a8a0b4b1922452742fc6257ee84dbd44423c8448d9090d','Tests/6-RetinexNet-Full/workflow.py':'d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890','losses.py':'50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6','config.py':'d9dfabf0be599ba647637e33d54672aeb0a128a7ceb6c09780121d43f4447fc2'}
    remote_paths = {'Tests/5-RetinexNet-3C-Detail/wiener_workflow.py':'Retinex-3C-Refinement/wiener_workflow.py',
                    'Tests/5-RetinexNet-3C-Detail/wiener_residual.py':'Retinex-3C-Refinement/wiener_residual.py',
                    'Tests/6-RetinexNet-Full/workflow.py':'Retinex-3C/workflow.py',
                    'Tests/6-RetinexNet-Full/upstream/model.py':'Retinex-3C/upstream_model.py'}
    files['Tests/6-RetinexNet-Full/upstream/model.py']='a53c8aea6e7129ff5ec076e7391fc33120c05554b826fad1881f844bfe4dac31'
    for rel,expected in files.items():
        dest=root/rel
        if not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest()!=expected:
            with urllib.request.urlopen(raw+remote_paths.get(rel,rel),timeout=60) as response:b=response.read()
            if hashlib.sha256(b).hexdigest()!=expected:raise ValueError('Kaynak SHA uyuşmuyor: '+rel)
            dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
    print('6.2 kaynakları doğrulandı; sabit 3C ağırlıkları:',frozen,flush=True)
    env=dict(os.environ,TF_USE_LEGACY_KERAS='1',TF_FORCE_GPU_ALLOW_GROWTH='true')
    def run_one(selected,stage):
        spec=dict(identity,inputs=selected)
        rid=EXPERIMENT+'__'+('-'.join(selected) or 'base-only')+'__'+hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
        mdir=storage/'models'/'RetinexNet-3C-Wiener-Residual'/Path(*parts)/rid
        odir=storage/'tests'/'2-Wiener-Residual'/Path(*parts)/rid/('test-'+'-'.join(metrics))
        print('Aşama:',stage,'Girdiler:',selected,'Ağırlıklar:',mdir,'Test:',odir,flush=True)
        cmd=[sys.executable,'-u',str(source/'wiener_workflow.py'),'--dataset',str(dataset),'--frozen-model',str(frozen),'--upstream-cache',str(full_code/'upstream'/'model.py'),'--model-dir',str(mdir),'--output',str(odir),'--modes','wiener-hf','--inputs',*selected,'--epochs',str(EPOCHS),'--batch',str(BATCH),'--crop',str(CROP),'--lr',str(LR),'--seed',str(SEED),'--width',str(WIDTH),'--pool',str(HF_POOL),'--window',str(WIENER_WINDOW),'--strength',str(WIENER_STRENGTH),'--w-char',str(CHAR_WEIGHT if CHARBONNIER else 0),'--w-ssim',str(SSIM_WEIGHT if SSIM else 0),'--metrics',*metrics]
        if stage=='train':cmd.extend(['--smoke','--train'])
        elif stage=='test':cmd.append('--test')
        else:cmd.append('--compare')
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=env) as proc:
            for line in proc.stdout:print(line,end='',flush=True)
            if proc.wait():raise RuntimeError('6.2 işlemi başarısız; logları kontrol edin.')
        return odir
    selections=[['low'],['low','structure']] if RUN_PAIR else [inputs]
    if RUN_TRAIN:
        for selected in selections:run_one(selected,'train')
    if RUN_TEST:
        for selected in selections:run_one(selected,'test')
    if RUN_COMPARISON:
        outputs=[run_one(selected,'compare') for selected in selections]
        if RUN_PAIR:
            import csv
            a,b=[json.loads((p/'wiener-hf'/'complete.json').read_text()) for p in outputs]
            if a['test']!=b['test'] or {k:v for k,v in a['protocol'].items() if k!='selected_inputs'}!={k:v for k,v in b['protocol'].items() if k!='selected_inputs'}:raise ValueError('Karşılaştırma protokolü uyuşmuyor.')
            aa,bb=a['means'][1],b['means'][1]
            rows=[]
            for k in aa:
                if k in ('mode','output','images') or aa[k] is None or bb[k] is None:continue
                sign=1 if k in ('psnr_db','ssim') else -1
                diff=sign*(bb[k]-aa[k]);rows.append(dict(metric=k,RGB=aa[k],RGB_Wiener=bb[k],improvement=diff,improvement_pct=100*diff/aa[k] if aa[k] else None,n=aa['images']))
            if 'pipeline_ms' in aa and aa['pipeline_ms'] and bb['pipeline_ms']:
                x,y=1000/aa['pipeline_ms'],1000/bb['pipeline_ms'];rows.append(dict(metric='FPS',RGB=x,RGB_Wiener=y,improvement=y-x,improvement_pct=100*(y-x)/x,n=aa['images']))
            target=storage/'tests'/'2-Wiener-Residual'/Path(*parts)/('Comparison-'+outputs[0].parent.name+'--'+outputs[1].parent.name)/('test-'+'-'.join(metrics));target.mkdir(parents=True,exist_ok=True)
            if rows:
                with (target/'RGB_vs_RGB_Wiener.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            print('İKİ DENEY KARŞILAŞTIRMASI:',target,flush=True)
            print(json.dumps(rows,indent=2),flush=True)
else:print('6.2 hazır. Eğitim/Test/Comparison kutularını seçin.')
