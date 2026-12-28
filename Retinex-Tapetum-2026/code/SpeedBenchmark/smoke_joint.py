"""Opt-in CPU smoke: every canonical joint branch/nested switch with fresh tiny checkpoints."""
import csv,json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from benchmark import JOINT
CODE=Path(__file__).resolve().parents[1]

def main():
    with tempfile.TemporaryDirectory(prefix='speed-joint-smoke-') as tmp:
        root=Path(tmp);data=root/'data';rng=np.random.default_rng(42)
        for split,n in [('Train',2),('Test',1)]:
            for role in ('Low','Normal'):(data/split/role).mkdir(parents=True)
            for i in range(n):
                normal=rng.integers(30,240,(24,24,3),dtype=np.uint8)
                for role,image in [('Low',np.uint8(normal.astype(float)*.3)),('Normal',normal)]:
                    Image.fromarray(image).save(data/split/role/f'{i}.png')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
                 TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1')
        def run(path,*args):
            subprocess.run([sys.executable,str(CODE/path),*map(str,args)],env=env,check=True)
        config={}
        for name,(variant,gate,hf) in JOINT.items():
            weights=root/'weights'/name.split('/',1)[1]
            run('JointAblation/workflow.py','train','--dataset',data,'--output',weights,'--variant',variant,
                '--epochs',1,'--batch-size',1,'--crop',16,'--device','cpu',
                '--darkness-gate' if gate else '--no-darkness-gate','--high-frequency' if hf else '--no-high-frequency')
            config[name]={'weights':str(weights)}
        cfg=root/'models.json';cfg.write_text(json.dumps(config))
        out=root/'speed'
        run('SpeedBenchmark/benchmark.py','--config',cfg,'--images',data,'--output',out,
            '--device','cpu','--width',24,'--height',24,'--warmup',2,'--repeats',2)
        with (out/'speed_summary.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==len(JOINT)==20 and all(int(r['samples'])==2 and float(r['mean_ms'])>0
              and int(r['total_parameters'])==int(r['trainable_parameters'])>0
              and float(r['weight_parameters_mb'])==4*int(r['total_parameters'])/1e6 for r in rows)
        # Full canonical architecture has the same width and params as RetinexTapetum.
        full=next(r for r in rows if r['model']=='JointAblation/rgb-spatial-refinement--darkgate-on--hf-on')
        assert int(full['total_parameters'])==312503
        with (out/'speed_per_image.csv').open() as f:assert len(list(csv.DictReader(f)))==40
        bad=root/'wrong.json';name='JointAblation/rgb--darkgate-na--hf-na';bad.write_text(json.dumps({name:config['JointAblation/decom--darkgate-na--hf-na']}))
        wrong=root/'wrong'
        result=subprocess.run([sys.executable,str(CODE/'SpeedBenchmark/benchmark.py'),'--config',str(bad),
            '--images',str(data),'--output',str(wrong),'--device','cpu','--width','24','--height','24',
            '--warmup','2','--repeats','2'],env=env)
        assert result.returncode!=0 and not wrong.exists()
        print('PASS: all 20 joint checkpoints and parameters; mismatched variant refused; CPU smoke only')
if __name__=='__main__':main()
