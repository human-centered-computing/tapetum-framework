"""Synthetic positive branch and all-seven-input refiner tests; no TF required."""
import unittest
import torch

import current_fixed as current


class CurrentProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.s, cls.w, _ = current.runtime()

    def test_positive_and_frozen(self):
        s, w = self.s, self.w
        proto = dict(width=8, selected_inputs=list(w.INPUT_OPTIONS), pool=15, window=3, strength=1.)
        x = torch.rand(1,3,16,16) * .2
        r = torch.rand_like(x) * .5
        l = torch.rand_like(x) * .4
        for mode in current.MODES:
            m = current.make_positive(s,w,proto,mode,"cpu",42,8,1.35)
            old = {k:v.clone() for k,v in m.refine.state_dict().items()}
            params = s.configure(m,mode,True)
            opt = torch.optim.Adam(params, lr=.0001)
            out = s.predict(m,mode,x,r,l)
            self.assertTrue(torch.all((out["T"]>=0)&(out["T"]<=1)))
            self.assertTrue(torch.all(out["L_t"]>=l))
            aux,hf = m.fixed_aux(x,r,l,out["L_t"],out["base"])
            self.assertEqual(aux.shape[1],18)
            self.assertEqual(hf.shape[1],1)
            torch.testing.assert_close(aux[:,9:12],out["L_t"])
            loss = (out["raw"] - .8).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            self.assertTrue(any(p.grad is not None and torch.any(p.grad!=0) for p in params))
            for k,v in m.refine.state_dict().items():
                torch.testing.assert_close(v,old[k],rtol=0,atol=0)
            if mode=="spatial":
                self.assertTrue(torch.all(out["T"]==1))


if __name__ == "__main__":
    unittest.main()
