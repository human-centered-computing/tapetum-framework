import unittest
import torch
from model import LambdaMap, RetinexTapetum
from joint_losses import spatial_target_loss
import workflow

class SpatialRange(unittest.TestCase):
    def test_activation_bounds_and_initial_gain(self):
        m=LambdaMap()
        z=torch.tensor([-100.,0.,100.])
        torch.testing.assert_close(m.net[-1](z),torch.tensor([0.,.5,1.]))
        x=torch.rand(1,3,16,16)
        inc,h,b=m(x,1-x[:,:1],x,True)
        torch.testing.assert_close(h,torch.full_like(h,float(torch.tanh(torch.tensor(1.)))))
        self.assertTrue(bool((inc>=0).all()))
        self.assertTrue(bool((x+inc<=1+1e-6).all()))
    def test_target_cannot_darken(self):
        r=torch.full((1,3,2,3),.8)
        l=torch.full_like(r,.4);t=torch.full_like(r,.75)
        h=torch.zeros((1,1,2,3),requires_grad=True)
        out=dict(reflectance_low=r,illumination_low=l,tapetum_attention=t,spatial_strength=h)
        self.assertEqual(float(spatial_target_loss(out,r*l*.5)),0.)
        normal=r*(l+.5*(1-l.amax(1,keepdim=True))*t)
        self.assertGreater(float(spatial_target_loss(out,normal)),0.)
        out['spatial_strength']=torch.full_like(h,.5)
        self.assertLess(float(spatial_target_loss(out,normal)),1e-9)
    def test_checkpoint_isolation(self):
        with self.assertRaises(ValueError):
            workflow.checkpoint_attention_hf(dict(architecture=RetinexTapetum.LEGACY_ARCHITECTURE))
        self.assertFalse(workflow.checkpoint_attention_hf(dict(architecture=RetinexTapetum.ARCHITECTURE,loss_protocol=workflow.BASE_ONLY_PROTOCOL,base_only=True,spatial_range=[0,1],sources=workflow.sources())))

if __name__=='__main__': unittest.main()
