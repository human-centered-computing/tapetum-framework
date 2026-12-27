"""Fresh staged model: positive gain, stage isolation and all-seven input order."""
import unittest
import unittest.mock
import torch
import current
import current_fixed as fixed


class StagedProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.s, cls.w, _ = fixed.runtime()

    def test_stage_parameter_isolation(self):
        s,w=self.s,self.w
        proto=dict(width=8,selected_inputs=list(w.INPUT_OPTIONS),pool=15,window=3,strength=1.)
        x=torch.rand(1,3,16,16)*.2;r=torch.rand_like(x)*.5;l=torch.rand_like(x)*.4
        for mode in current.MODES:
            m=fixed.make_positive(s,w,proto,mode,"cpu",42,8,1.,headroom=True)
            def state(name):return {k:v.detach().clone() for k,v in getattr(m,name).state_dict().items()}
            def unchanged(name,old):
                for k,v in getattr(m,name).state_dict().items():torch.testing.assert_close(v,old[k],rtol=0,atol=0)
            initial_ref=state("refine")
            params=current.stage_config(m,s,mode,"tapetum",True)
            with unittest.mock.patch.object(m.refine,"forward",side_effect=AssertionError("Refinement must not run")):
                out=current.predict(m,s,mode,"tapetum",x,r,l)
            self.assertTrue(torch.all((out["T"]>=0)&(out["T"]<=1)))
            self.assertTrue(torch.all(out["L_t"]>=l))
            self.assertTrue(torch.all(out["L_t"]<=1.+1e-7))
            expected=(l+out["T"]).clamp(0,1) if mode=="rgb" else l+(1-l)*out["T"]*out["strength"]
            torch.testing.assert_close(out["L_t"],expected)
            if mode=="rgb":
                torch.testing.assert_close(out["increment"],out["T"])
                torch.testing.assert_close(out["gated"],torch.ones_like(l))
            if mode=="rgb": torch.testing.assert_close(out["strength"],torch.ones_like(l))
            if mode=="spatial": torch.testing.assert_close(out["T"],torch.ones_like(l))
            opt=torch.optim.Adam(params,lr=.0001)
            opt.zero_grad();(out["raw"]-.8).square().mean().backward();opt.step()
            unchanged("refine",initial_ref)
            rgb_old,spatial_old=state("rgb"),state("spatial")
            params=current.stage_config(m,s,mode,"refinement",True)
            out=current.predict(m,s,mode,"refinement",x,r,l)
            aux,hf=m.fixed_aux(x,r,l,out["L_t"],out["base"])
            self.assertEqual(aux.shape[1],18);self.assertEqual(hf.shape[1],1)
            torch.testing.assert_close(aux[:,9:12],out["L_t"])
            opt=torch.optim.Adam(params,lr=.001)
            opt.zero_grad();(out["enhanced"]-.8).square().mean().backward();opt.step()
            self.assertTrue(any(p.grad is not None and torch.any(p.grad!=0) for p in params))
            unchanged("rgb",rgb_old);unchanged("spatial",spatial_old)
            self.assertTrue(any(not torch.equal(v,initial_ref[k]) for k,v in m.refine.state_dict().items()))


if __name__=="__main__":
    unittest.main()
