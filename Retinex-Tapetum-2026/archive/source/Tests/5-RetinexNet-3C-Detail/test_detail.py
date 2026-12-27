import unittest
import torch
from detail import MODES,DetailRefinement,input_detail,high_frequency,luminance

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42); self.x=torch.rand(2,3,12,13); self.r=torch.rand_like(self.x);self.l=torch.rand_like(self.x)
    def test_flat_rgb(self):
        x=torch.tensor([.1,.4,.8]).view(1,3,1,1).expand(1,3,10,11)
        self.assertLess(high_frequency(luminance(x)).abs().max().item(),1e-6)
    def test_luminance_single_channel(self):
        x=torch.zeros(1,3,12,12);x[:,0,4:8,4:8]=1
        h=high_frequency(luminance(x),5);self.assertGreater(h.abs().max().item(),.05);self.assertEqual(h.shape[1],1)
    def test_exact_residual_partition(self):
        a,b,c,g=input_detail(self.x,5)
        self.assertTrue(torch.allclose(a,b+c,atol=1e-7));self.assertTrue((g>=0).all() and (g<=1).all())
    def test_shrink_zero_identity(self):
        a,b,c,g=input_detail(self.x,5,0)
        self.assertTrue(torch.equal(a,b));self.assertEqual(c.abs().max().item(),0)
    def test_modes_and_same_capacity(self):
        sizes=[]
        for mode in MODES:
            m=DetailRefinement(mode,8,5);o=m(self.x,self.r,self.l)
            sizes.append(sum(p.numel() for p in m.parameters()))
            for key,on in [('used_input',mode in ('input-only','input-and-illumination')),('used_illumination',mode in ('illumination-only','input-and-illumination'))]:
                if not on:self.assertEqual(o[key].abs().max().item(),0)
                else:self.assertGreater(o[key].abs().max().item(),0)
            self.assertTrue(torch.allclose(o['base'],self.r*self.l));self.assertTrue((o['refined']>=0).all() and (o['refined']<=1).all())
        self.assertEqual(len(set(sizes)),1)
    def test_flat_noise_reduction_and_edge_preservation(self):
        torch.manual_seed(42)
        x=torch.zeros(1,3,64,64)+.2;x[:,:,:,32:]=.65
        noisy=(x+torch.randn_like(x)*.025).clamp(0,1)
        raw,detail,_,_=input_detail(noisy,9,1)
        flat=(slice(None),slice(None),slice(8,56),slice(8,24))
        boundary=(slice(None),slice(None),slice(8,56),slice(30,34))
        self.assertLess(detail[flat].square().mean(),raw[flat].square().mean())
        self.assertGreater(detail[boundary].abs().mean(),.75*raw[boundary].abs().mean())
    def test_backward(self):
        m=DetailRefinement('input-and-illumination',8,5);loss=m(self.x,self.r,self.l)['refined'].sub(self.x).abs().mean();loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
    def test_reject(self):
        with self.assertRaises(ValueError):DetailRefinement('bad')
        with self.assertRaises(ValueError):high_frequency(luminance(self.x),4)
        with self.assertRaises(ValueError):DetailRefinement()(self.x,self.r,self.l[:,:1])
if __name__=='__main__':unittest.main()
