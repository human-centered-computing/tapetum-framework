"""Synthetic CPU checks only; never reads or writes real project models."""
import tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import workflow as w
from model import RetinexTapetum
class Joint(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_model(self):
        m=RetinexTapetum(base=8)
        self.assertEqual(tuple(m.decom_net.head.weight.shape),(64,3,9,9))
        self.assertEqual(len(m.decom_net.body),5)
        self.assertEqual(m.decom_net.out.out_channels,6)
        x=torch.rand(2,3,17,19);y=torch.rand_like(x);o=m(x,y)
        self.assertTrue(torch.all(o['illumination_t']>=o['illumination_low']))
        self.assertTrue(torch.all(o['illumination_t']<=1.0+1e-7))
        torch.testing.assert_close(o['illumination_t'],o['illumination_low']+(1-o['illumination_low'])*o['spatial_strength']*o['tapetum_attention'])
        self.assertTrue(torch.all((o['tapetum_attention']>=0)&(o['tapetum_attention']<=1)))
        self.assertEqual(o['enhanced'].shape,x.shape)
        loss,terms=w.joint_objective(o,x,y);loss.backward()
        for name in ('decom_net','tapetum_net','lambda_map_net','refine_net'):
            ps=list(getattr(m,name).parameters())
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in ps),name)
            self.assertTrue(any(p.grad.abs().sum()>0 for p in ps),name)
    def test_train_test_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);d=p/'dataset'
            for split,n in [('Train',5),('Test',2)]:
                for typ in ('Low','Normal'):(d/split/typ).mkdir(parents=True)
                for k in range(n):
                    x=np.random.default_rng(k).integers(10,80,(24,24,3),dtype=np.uint8)
                    Image.fromarray(x).save(d/split/'Low'/f'{k}.png')
                    Image.fromarray((x.astype(float)*2.6).clip(0,255).astype(np.uint8)).save(d/split/'Normal'/f'{k}.png')
            weights=p/'models'/'checkpoints';results=p/'results'
            w.train(d,weights,epochs=1,batch_size=2,crop=16,base=8,png=True,device='cpu')
            self.assertTrue((weights/'complete.json').is_file());self.assertTrue(list(weights.rglob('Preview.png')))
            w.test(d,weights,results,True,('psnr','ssim','visual','performance'),png=True,device='cpu')
            self.assertTrue((results/'Images'/'0'/'RGBAttentionMap.png').is_file())
            self.assertTrue((results/'summary.csv').is_file())
            w.test(d,weights,p/'no_intermediates',True,('psnr',),png=False,device='cpu')
            self.assertFalse((p/'no_intermediates'/'Images'/'0'/'RGBAttentionMap.png').exists())
            self.assertTrue((p/'no_intermediates'/'Images'/'0'/'Enhanced.png').is_file())
            with self.assertRaises(FileExistsError):w.train(d,weights,epochs=1,batch_size=2,crop=16,base=8,device='cpu')
if __name__=='__main__':unittest.main()
