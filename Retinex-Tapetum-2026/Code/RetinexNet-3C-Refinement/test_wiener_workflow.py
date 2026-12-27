"""CPU integration test of the residual workflow with synthetic frozen outputs."""
import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import wiener_workflow as w

def frozen(x):
    return np.full_like(x,.8),x/.8,np.clip(3*x,0,1),3*x/.8

class Workflow(unittest.TestCase):
    def test_selectable_input_slots(self):
        a=SimpleNamespace(device='cpu',pool=15,window=3,strength=1.)
        x=np.random.default_rng(4).random((1,16,16,3),dtype=np.float32)*.2
        for opts in ([],*[[v] for v in w.INPUT_OPTIONS],list(w.INPUT_OPTIONS)):
            a.inputs=opts
            aux,base,hf,*_=w.make_inputs(x,frozen,a,'wiener-hf')
            self.assertEqual(aux.shape[1],18)
            self.assertEqual(hf.shape[1],1)
            for i,key in enumerate(w.INPUT_OPTIONS[:6]):
                self.assertEqual(bool(aux[:,i*3:(i+1)*3].abs().sum()),key in opts)
            self.assertEqual(bool(hf.abs().sum()),'structure' in opts)
            model=w.ResidualRefiner(4,18);refined,_=model(aux,base,hf)
            self.assertTrue(w.torch.equal(refined,base))
    def test_train_test_compare(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);rng=np.random.default_rng(2)
            items=[]
            for k in range(5):
                x=rng.integers(5,80,(20,20,3),dtype=np.uint8)
                a=p/f'low{k}.png';b=p/f'normal{k}.png'
                Image.fromarray(x).save(a);Image.fromarray((x.astype(float)*2.8).clip(0,255).astype(np.uint8)).save(b)
                items.append((str(k),a,b))
            a=SimpleNamespace(model_dir=p/'models',output=p/'test',seed=42,crop=16,batch=2,epochs=1,lr=.001,w_char=1.,w_ssim=.35,width=4,pool=15,window=3,strength=1.,device='cpu',metrics=['psnr','performance','visual'],modes=['wiener-hf'],inputs=['low','structure'])
            protocol=w.cfg(a,{'synthetic':True},items[:3],items[3:4])
            for mode in a.modes:
                w.train(a,mode,frozen,protocol,items[:3],items[3:4])
                w.train(a,mode,frozen,protocol,items[:3],items[3:4])
                w.evaluate(a,mode,frozen,protocol,items[4:])
                self.assertTrue((a.output/mode/'4'/'selected_hf.npy').is_file())
            w.compare(a)
            self.assertTrue((a.output/'mean_metrics.csv').is_file())
            self.assertTrue((a.output/'mean_improvement.csv').is_file())
            self.assertTrue((a.output/'Visuals'/'wiener-hf'/'4.png').is_file())
if __name__=='__main__':unittest.main()
