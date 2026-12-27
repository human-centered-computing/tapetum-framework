"""Synthetic validation only; no dataset, checkpoint, or real training."""
import sys
import tempfile
import unittest
from pathlib import Path
import torch
from launcher import prepare

class StableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = tempfile.TemporaryDirectory()
        script = prepare(Path(cls.runtime.name) / 'source')
        sys.path.insert(0, str(script.parent))
        import swap_stable
        cls.engine = swap_stable
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.runtime.cleanup()

    def test_independent_modes_and_frozen_refiner(self):
        s = self.engine
        cfg = dict(width=32,selected_inputs=['low','structure'],pool=15,window=3,strength=1)
        for mode in s.CASES:
            with self.subTest(mode=mode):
                m = s.make_model(cfg,mode,'cpu')
                params = s.configure(m,mode,True)
                frozen = {k:v.detach().clone() for k,v in m.refine.state_dict().items()}
                x,r,l = [torch.rand(1,3,16,16)*.5+.1 for _ in range(3)]
                o = s.predict(m,mode,x,r,l)
                self.assertTrue(torch.equal(o['enhanced'],o['raw'].clamp(0,1)))
                o['raw'].mean().backward()
                self.assertTrue(any(p.grad is not None and torch.any(p.grad!=0) for p in params))
                torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
                torch.optim.Adam(params,lr=.0001).step()
                self.assertTrue(all(p.grad is None and not p.requires_grad for p in m.refine.parameters()))
                self.assertTrue(all(torch.equal(v,frozen[k]) for k,v in m.refine.state_dict().items()))

    def test_final_clamp_preserves_training_gradient(self):
        class Fake(torch.nn.Module):
            def __init__(self):
                super().__init__();self.v=torch.nn.Parameter(torch.tensor(.95))
            def forward(self,x,r,l,switches):
                return {'base':self.v.expand_as(x),'L_t':l,'T':torch.zeros_like(x)}
            def fixed_aux(self,*a): return a[0],torch.zeros_like(a[0][:,:1])
            def refine(self,aux,base,hf):
                delta=torch.full_like(base,.08)
                return (base+delta).clamp(0,1),delta
        fake=Fake();x=torch.ones(1,3,4,4)
        out=self.engine.predict(fake,'rgb',x,x,x)
        out['raw'].mean().backward()
        self.assertGreater(fake.v.grad.item(),0)
        self.assertEqual(out['enhanced'].max().item(),1)

if __name__ == '__main__':
    unittest.main()
