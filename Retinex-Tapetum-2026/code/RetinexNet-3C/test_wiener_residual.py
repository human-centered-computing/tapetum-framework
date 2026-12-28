import unittest
import numpy as np
import torch
from wiener_residual import *

class Tests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.r=rng.uniform(.2,.7,(32,32,3));self.l=rng.uniform(.08,.2,(32,32,3));self.x=self.r*self.l
    def test_constant(self):
        x=np.ones((24,24,3))*.3
        g=guide(x,x,x)
        self.assertLess(np.max(abs(g['wiener_hf'])),1e-7)
    def test_identity_zero(self):
        g=guide(self.x,self.r,self.l,strength=0)
        np.testing.assert_allclose(g['wiener_hf'],g['raw_hf'],atol=1e-7)
    def test_channel_isolation(self):
        mask=flat_mask(self.x);changed=self.r.copy();changed[...,0]*=.2
        np.testing.assert_allclose(wiener_rgb(changed,mask)[...,1:],wiener_rgb(self.r,mask)[...,1:])
    def test_modes(self):
        a=guide(self.x,self.r,self.l,'no-hf');b=guide(self.x,self.r,self.l,'raw-hf');c=guide(self.x,self.r,self.l)
        self.assertFalse(a['selected_hf'].any())
        np.testing.assert_equal(b['selected_hf'],b['raw_hf'])
        np.testing.assert_equal(c['selected_hf'],c['wiener_hf'])
        self.assertEqual(c['selected_hf'].shape,(32,32,1))
    def test_noise(self):
        rng=np.random.default_rng(9);x=np.ones((64,64,3))*.4+ rng.normal(0,.025,(64,64,3))
        mask=np.ones((64,64),bool)
        self.assertLess(np.mean((wiener_rgb(x,mask)-.4)**2),np.mean((x-.4)**2))
    def test_backward(self):
        model=ResidualRefiner(8);base=torch.rand(2,3,16,16);signal=torch.rand(2,1,16,16)
        out,res=model(base,base,signal);self.assertTrue(torch.equal(out,base));self.assertEqual(res.shape,base.shape)
        out.mean().backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
if __name__=='__main__':unittest.main()
