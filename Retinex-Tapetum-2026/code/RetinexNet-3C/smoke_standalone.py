"""Opt-in reproducible isolated one-epoch end-to-end smoke (synthetic images only)."""
# START — Changed by Murat Delen
# Title: Portable end-to-end acceptance smoke
# Description: Test native baseline, residual training, paired/unpaired evaluation
# and verified frozen checkpoint relocation without changing project weights.
import csv,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from standalone import FROZEN_CHANNELS
HERE=Path(__file__).resolve().parent

def main():
    with tempfile.TemporaryDirectory(prefix='refinement-smoke-') as d:
        root=Path(d);model=root/'model';shutil.copytree(HERE,model,ignore=shutil.ignore_patterns('__pycache__'))
        data=root/'data';rng=np.random.default_rng(42)
        for split,n in [('Train',4),('Test',2)]:
            for role in ('Low','Normal'):(data/split/role).mkdir(parents=True)
            for i in range(n):
                x=rng.integers(15,100,size=(24,24,3),dtype=np.uint8);y=np.clip(x.astype(np.float32)*2.1+15,0,255).astype(np.uint8)
                name=f'{split}-{i}.png'
                Image.fromarray(x).save(data/split/'Low'/name);Image.fromarray(y).save(data/split/'Normal'/name)
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',CUDA_VISIBLE_DEVICES='')
        def run(*args):
            subprocess.run([sys.executable,str(model/'standalone.py'),*map(str,args)],cwd=model,env=env,check=True)
        run('verify-source')
        run('train-base','--dataset',data,'--output',root/'base','--epochs-decom',1,'--epochs-relight',1,'--batch',1,'--crop',16)
        frozen=root/'base'/f'RetinexNet-{FROZEN_CHANNELS}C';weights=root/'refinement'
        run('train','--dataset',data,'--frozen',frozen,'--output',weights,'--epochs',1,'--batch',1,'--crop',16,'--width',64,'--pool',15,'--window',3,'--device','cpu')
        paired=root/'paired';blind=root/'unpaired-result'
        run('test','--dataset',data,'--frozen',frozen,'--weights',weights,'--output',paired,'--paired','--metrics','psnr','ssim','loe','reflectance-noise','illumination-noise','relit-noise','enhanced-noise','performance','visual')
        relocated=root/'relocated-frozen';shutil.copytree(frozen,relocated)
        unpaired=root/'unpaired';shutil.copytree(data/'Test'/'Low',unpaired)
        run('test','--dataset',unpaired,'--frozen',relocated,'--weights',weights,'--output',blind,'--metrics','psnr','ssim','loe','visual')
        p=json.loads((paired/'protocol.json').read_text());u=json.loads((blind/'protocol.json').read_text())
        assert p['paired'] and not u['paired']
        assert p['metric_convention']==u['metric_convention'] and p['checkpoint_hashes']==u['checkpoint_hashes']
        assert len(p['test'])==len(u['test'])==2
        assert all(r['normal_sha256'] and r['enhanced_sha256'] for r in p['test'])
        assert all(r['normal_sha256'] is None and r['enhanced_sha256'] for r in u['test'])
        assert u['metrics']==['loe','visual']
        with (paired/'per_image.csv').open() as f:assert len(list(csv.DictReader(f)))==2
        for k in ('Hyperparameters.json','summary.csv','complete.json','protocol.json'):assert (paired/k).is_file()
        print('PASS: isolated real CPU baseline + residual train, both test modes, relocated frozen hashes and receipts (synthetic dataset only)')
if __name__=='__main__':main()
# END — Changed by Murat Delen
