import tempfile,unittest
from pathlib import Path
import torch,numpy as np
from PIL import Image
import workflow as w
from refinement_experiment import run
class TestRefinementExperiment(unittest.TestCase):
    def test_frozen_alpha(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);data=p/'LOL-v1';base=p/'staged';out=p/'refinement-alpha1'
            for split,n in [('Train',5),('Test',2)]:
                for kind in ('Low','Normal'):(data/split/kind).mkdir(parents=True)
                for i in range(n):
                    a=np.random.default_rng(i).integers(10,100,(24,24,3),dtype=np.uint8)
                    Image.fromarray(a).save(data/split/'Low'/f'{i}.png')
                    Image.fromarray((2*a.astype(float)).clip(0,255).astype(np.uint8)).save(data/split/'Normal'/f'{i}.png')
            w.train(data,base,epochs=1,refinement_epochs=1,batch_size=2,crop=16,base=8,device='cpu')
            run(data,base/'base-best.pt',out,epochs=2,head='shared64',alpha=1.,ssim_weight=1.,edge_noise_weight=1.,device='cpu')
            b=torch.load(base/'base-best.pt',weights_only=True,map_location='cpu')
            f=torch.load(out/'best.pt',weights_only=True,map_location='cpu')
            for k,v in b['model'].items():
                if not k.startswith('refine_net.'):torch.testing.assert_close(v,f['model'][k],atol=0,rtol=0)
            self.assertEqual(f['protocol']['profile']['defaults']['refinement_alpha'],1.)
            self.assertEqual(f['protocol']['refinement_objective'],{'alpha':1.,'mode':'linear','head':'shared64','multiscale_gradient':0.,'color':0.,'ssim_weight':1.,'edge_noise_weight':1.})
            self.assertTrue(any(v.abs().sum()>0 for k,v in f['model'].items() if k.startswith('refine_net.net.4.')))
            from shared_refinement import SharedRefinement
            head=SharedRefinement()
            self.assertEqual(sum(p.numel() for p in head.parameters()),44675)
            self.assertEqual(float(head(torch.rand(1,13,16,16)).abs().max()),0.)
            w.test(data,out,p/'results',True,['psnr','ssim'],png=True,device='cpu')
            self.assertTrue((p/'results'/'summary.csv').exists())
            self.assertTrue((p/'results'/'Images'/'0'/'Residual.npy').exists())
            self.assertTrue((p/'results'/'Images'/'0'/'EnhancedRaw.npy').exists())
if __name__=='__main__':unittest.main()
