"""Opt-in CPU-only test on disposable synthetic data/checkpoints (never project weights)."""
import csv,json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
CODE=Path(__file__).resolve().parents[1]

def main():
    with tempfile.TemporaryDirectory(prefix='speed-smoke-') as tmp:
        root=Path(tmp);data=root/'data';rng=np.random.default_rng(42)
        for split,n in [('Train',4),('Test',2)]:
            for role in ('Low','Normal'):(data/split/role).mkdir(parents=True)
            for i in range(n):
                x=rng.integers(15,100,size=(24,24,3),dtype=np.uint8)
                y=np.clip(x.astype(np.float32)*2.1+15,0,255).astype(np.uint8)
                Image.fromarray(x).save(data/split/'Low'/f'{i}.png')
                Image.fromarray(y).save(data/split/'Normal'/f'{i}.png')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
                 TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1')
        def run(path,*args):
            subprocess.run([sys.executable,str(CODE/path),*map(str,args)],env=env,check=True)
        config={}
        for name,n in [('RetinexNet',1),('RetinexNet-3C',3)]:
            refine=name+'-Refinement'
            base_root=root/f'base{n}';base=base_root/f'RetinexNet-{n}C'
            run(f'{refine}/standalone.py','train-base','--dataset',data,'--output',base_root,
                '--epochs-decom',1,'--epochs-relight',1,'--batch',1,'--crop',16)
            weights=root/f'refine{n}'
            run(f'{refine}/standalone.py','train','--dataset',data,'--frozen',base,'--output',weights,
                '--epochs',1,'--batch',1,'--crop',16,'--width',4,'--pool',3,'--window',3,'--device','cpu')
            config[name]={'weights':str(base)}
            config[refine]={'weights':str(weights),'frozen':str(base)}
        joint=root/'joint'
        run('RetinexTapetum/standalone.py','train','--dataset',data,'--output',joint,
            '--epochs',1,'--batch-size',1,'--crop',16,'--device','cpu','--base',8)
        config['RetinexTapetum']={'weights':str(joint)}
        config_path=root/'models.json';config_path.write_text(json.dumps(config))
        result=root/'speed'
        run('SpeedBenchmark/benchmark.py','--config',config_path,'--images',data,'--output',result,
            '--device','cpu','--width',24,'--height',24,'--warmup',2,'--repeats',2)
        with (result/'speed_summary.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==5 and all(int(r['samples'])==4 and float(r['mean_ms'])>0 for r in rows)
        assert all(0<int(r['trainable_parameters'])<=int(r['total_parameters']) and
                   float(r['weight_parameters_mb'])==4*int(r['total_parameters'])/1e6 for r in rows)
        with (result/'speed_per_image.csv').open() as f:assert len(list(csv.DictReader(f)))==20
        print('PASS: CPU checkpoint restoration and actual inference of all five models, synthetic smoke only')
if __name__=='__main__':main()
