"""Opt-in CPU-only staged benchmark: disposable synthetic fresh-stage checkpoints."""
import csv,json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
CODE=Path(__file__).resolve().parents[1]

def main():
    with tempfile.TemporaryDirectory(prefix='speed-staged-smoke-') as tmp:
        root=Path(tmp);data=root/'data';rng=np.random.default_rng(42)
        for split,n in [('Train',4),('Test',2)]:
            for role in ('Low','Normal'):(data/split/role).mkdir(parents=True)
            for i in range(n):
                normal=rng.integers(30,240,(32,32,3),dtype=np.uint8)
                for role,image in [('Low',np.uint8(normal.astype(float)*.3)),('Normal',normal)]:
                    Image.fromarray(image).save(data/split/role/f'{i}.png')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
                 TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1')
        def run(path,*args):
            subprocess.run([sys.executable,str(CODE/path),*map(str,args)],env=env,check=True)
        base=root/'native';frozen=base/'RetinexNet-3C'
        run('RetinexNet-3C-Refinement/standalone.py','train-base','--dataset',data,'--output',base,
            '--epochs-decom',1,'--epochs-relight',1,'--batch',1,'--crop',16)
        weights=root/'weights';config={}
        for mode in ('rgb','spatial','both'):
            run('RetinexNet-3C-Refinement-Tapetum/current.py','--mode',mode,'--dataset',data,
                '--frozen',frozen,'--cache',root/'cache','--models',weights,'--output',root/'unused',
                '--epochs',1,'--batch',1,'--crop',16,'--width',8,'--residual-width',8,'--train')
            label='RetinexNet-3C-Tapetum-'+(mode.upper() if mode=='rgb' else mode.title())
            tp=list(weights.glob(mode+'-tapetum__*'));rf=list(weights.glob(mode+'-refinement__*'))
            assert len(tp)==len(rf)==1
            config[label]={'tapetum':str(tp[0]),'frozen':str(frozen)}
            config[label+'-Refinement']={**config[label],'refinement':str(rf[0])}
        cfg=root/'models.json';cfg.write_text(json.dumps(config))
        output=root/'speed'
        run('SpeedBenchmark/benchmark.py','--config',cfg,'--images',data,'--output',output,
            '--device','cpu','--width',24,'--height',24,'--warmup',2,'--repeats',2)
        with (output/'speed_summary.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==6 and all(int(r['samples'])==4 and float(r['mean_ms'])>0 for r in rows)
        assert all(0<int(r['trainable_parameters'])<=int(r['total_parameters']) and
                   float(r['weight_parameters_mb'])==4*int(r['total_parameters'])/1e6 for r in rows)
        with (output/'speed_per_image.csv').open() as f:assert len(list(csv.DictReader(f)))==24
        print('PASS: six fresh-stage real checkpoint restorations and inference; CPU smoke only')
if __name__=='__main__':main()
