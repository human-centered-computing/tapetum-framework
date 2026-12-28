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
        self.assertTrue(torch.all(o['illumination_t']>=-1e-7))
        self.assertTrue(torch.all(o['illumination_t']<=1.0+1e-7))
        l,h,t=o['illumination_low'],o['spatial_strength'],o['tapetum_attention']
        self.assertEqual(tuple(h.shape),(2,1,17,19))
        self.assertEqual(tuple(o['lambda_map'].shape),(2,1,17,19))
        self.assertTrue(torch.all((h>=-1)&(h<=1)))
        l_rgb=l+t*(1-l)
        torch.testing.assert_close(o["rgb_darkness"],1-l)
        self.assertTrue(torch.all((l_rgb>=0)&(l_rgb<=1+1e-7)))
        self.assertTrue(torch.all(l_rgb>=l))
        torch.testing.assert_close(o['rgb_illumination'],l_rgb)
        torch.testing.assert_close(o['illumination_t'],l_rgb+h*torch.where(h<0,l_rgb.amin(1,keepdim=True),1-l_rgb.amax(1,keepdim=True)))
        torch.testing.assert_close(o['rgb_base'],o['reflectance_low']*l_rgb)
        torch.testing.assert_close(o['tapetum_increment'],o['illumination_t']-l)
        self.assertTrue(torch.all((o['tapetum_attention']>=0)&(o['tapetum_attention']<=1)))
        self.assertEqual(o['enhanced'].shape,x.shape)
        loss,terms=w.joint_objective(o,x,y);loss.backward()
        for name in ('decom_net','tapetum_net','lambda_map_net','refine_net'):
            ps=list(getattr(m,name).parameters())
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in ps),name)
            self.assertTrue(any(p.grad.abs().sum()>0 for p in ps),name)
    def test_rgb_darkness_endpoints(self):
        l=torch.tensor([0., .2, .5, .8, 1.]).view(1,1,1,-1).expand(1,3,1,-1)
        for t in (0., .5, 1.):
            lt=l+t*(1-l)
            self.assertTrue(torch.all((lt>=l)&(lt<=1)))
            if t==0:torch.testing.assert_close(lt,l)
            if t==1:torch.testing.assert_close(lt,torch.ones_like(l))
    def test_signed_spatial_endpoints(self):
        from model import LambdaMap
        class Constant(torch.nn.Module):
            def __init__(self, h):
                super().__init__()
                self.h = h
            def forward(self, x):
                return torch.full_like(x[:, :1], self.h)
        l=torch.tensor([0., .114, .486, .996, 1.]).view(1,1,1,-1).expand(1,3,1,-1)
        d=(1-l[:, :1])
        layer=LambdaMap()
        for h in (-1., -.5, 0., .5, 1.):
            layer.net=Constant(h)
            spatial,strength,budget=layer(l,d,return_maps=True)
            expected=h*l.amin(1,keepdim=True) if h<0 else h*(1-l.amax(1,keepdim=True))
            torch.testing.assert_close(spatial,expected)
            for t in (0., .5, 1.):
                lt=l+spatial*t
                self.assertTrue(torch.all((lt>=-1e-7)&(lt<=1+1e-7)))
                if t==1 and h==-1:torch.testing.assert_close(lt,torch.zeros_like(l))
                if t==1 and h==1:torch.testing.assert_close(lt,torch.ones_like(l))
    def test_neutral_spatial_preserves_rgb(self):
        m=RetinexTapetum(base=8)
        class Zero(torch.nn.Module):
            def forward(self,x):return torch.zeros_like(x[:, :1])
        m.lambda_map_net.net=Zero()
        o=m(torch.rand(2,3,17,19))
        torch.testing.assert_close(o['illumination_t'],o['rgb_illumination'])
        torch.testing.assert_close(o['base_enhanced'],o['rgb_base'])
    def test_shared_budget_unequal_rgb(self):
        from model import LambdaMap
        class Signed(torch.nn.Module):
            def forward(self,x):
                return x[:, :1]*0 + torch.tensor([-1.,1.]).view(1,1,1,2)
        L=torch.tensor([.1,.8,.4,.6,.7,.2]).view(1,3,1,2)
        layer=LambdaMap();layer.net=Signed()
        lam,h,headroom=layer(L,1-L.mean(1,keepdim=True),True)
        torch.testing.assert_close(lam,torch.tensor([-.1,.2]).view(1,1,1,2))
        self.assertTrue(torch.all((L+lam>=-1e-7)&(L+lam<=1+1e-7)))
        self.assertEqual(lam.shape,(1,1,1,2))

    def test_preview_after_promotion(self):
        from colab_ui import preview_bytes
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);stage=root/'.pending-joint-example';final=root/'checkpoints'
            p=stage/'TrainingVisuals'/'epoch-0100'/'688'/'Preview-Formulas.png'
            p.parent.mkdir(parents=True);p.write_bytes(b'valid image bytes')
            args=['train','--output',str(final)]
            self.assertEqual(preview_bytes(p,args),b'valid image bytes')
            stage.rename(final)
            self.assertEqual(preview_bytes(p,args),b'valid image bytes')
            self.assertIsNone(preview_bytes(p.with_name('missing.png'),args))
    def test_all_eight_module_combinations(self):
        import itertools
        from joint_losses import joint_objective
        from colab_ui import variant_name
        x=torch.rand(1,3,17,19);y=torch.rand_like(x);names=[]
        for a,b,c in itertools.product((False,True),repeat=3):
            m=RetinexTapetum(base=8,rgb_attention=a,spatial=b,refinement=c)
            o=m(x,y);l=o['illumination_low'];r=o['reflectance_low']
            if not a:torch.testing.assert_close(o['rgb_illumination'],l)
            if not b:torch.testing.assert_close(o['illumination_t'],o['rgb_illumination'])
            if not c:torch.testing.assert_close(o['enhanced'],o['base_enhanced'])
            if not any((a,b,c)):torch.testing.assert_close(o['enhanced'],r*l)
            loss,terms=joint_objective(o,x,y);loss.backward()
            for flag,attr,label in [(a,'tapetum_net','RGB'),(b,'lambda_map_net','Spatial'),(c,'refine_net','Refinement')]:
                net=getattr(m,attr)
                self.assertEqual(net is not None,flag)
                if not flag:self.assertEqual(terms[label],0.)
                else:self.assertTrue(any(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum()>0 for p in net.parameters()))
            names.append(variant_name(a,b,c))
        self.assertEqual(len(set(names)),8)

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
            self.assertTrue((weights/'complete.json').is_file());self.assertTrue(list(weights.rglob('Preview.png')));self.assertTrue(list(weights.rglob('Preview-Formulas.png')))
            w.test(d,weights,results,True,('psnr','ssim','visual','performance'),png=True,device='cpu')
            self.assertTrue((results/'Images'/'0'/'RGBAttentionMap.png').is_file())
            self.assertTrue((results/'summary.csv').is_file())
            self.assertEqual(np.load(results/'Images'/'0'/'SpatialStrength.npy').shape,(24,24,1))
            self.assertEqual(np.load(results/'Images'/'0'/'RGBRelitIllumination.npy').shape,(24,24,3))
            self.assertEqual(np.load(results/'Images'/'0'/'DarknessGatedSpatialAmplificationMap.npy').shape,(24,24,1))
            w.test(d,weights,p/'no_intermediates',True,('psnr',),png=False,device='cpu')
            self.assertFalse((p/'no_intermediates'/'Images'/'0'/'RGBAttentionMap.png').exists())
            self.assertTrue((p/'no_intermediates'/'Images'/'0'/'Enhanced.png').is_file())
            with self.assertRaises(FileExistsError):w.train(d,weights,epochs=1,batch_size=2,crop=16,base=8,device='cpu')
            disabled=p/'decom_only';w.train(d,disabled,epochs=1,batch_size=2,crop=16,base=8,device='cpu',rgb_attention=False,spatial=False,refinement=False)
            w.test(d,disabled,p/'decom_result',True,('psnr','ssim'),png=True,device='cpu',rgb_attention=False,spatial=False,refinement=False)
            with self.assertRaises(ValueError):w.test(d,disabled,p/'wrong',True,('psnr',),device='cpu',rgb_attention=True)
if __name__=='__main__':unittest.main()
