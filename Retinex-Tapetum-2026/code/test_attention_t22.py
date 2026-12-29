import importlib.util, inspect, unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
MODELS=("Retinex-Tapetum","Retinex-Tapetum-Basic","Retinex-Tapetum-Basic-0-1","Retinex-Tapetum-Basic-Attention","Retinex-Tapetum-Basic-Sequence","Retinex-Tapetum-Sequence")
class T22Contract(unittest.TestCase):
    def test_all_attention_inputs(self):
        for name in MODELS:
            with self.subTest(model=name):
                spec=importlib.util.spec_from_file_location(name,ROOT/name/"model.py")
                m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
                net=m.TapetumAttention();self.assertNotIn("R",inspect.signature(net.forward).parameters)
                self.assertEqual(net.net[0].in_channels,22)
                self.assertEqual(sum(p.numel() for p in net.parameters()),49859)
                x=torch.rand(2,3,18,20);l=torch.rand_like(x);d=torch.rand(2,1,18,20)
                seen=[];hook=net.net[0].register_forward_pre_hook(lambda _,a:seen.append(a[0].detach()))
                y=net(x,l,d);hook.remove()
                self.assertEqual(y.shape,x.shape);self.assertTrue(torch.all((y>=0)&(y<=1)))
                self.assertEqual(seen[0].shape[1],22)
                torch.testing.assert_close(seen[0][:,:3],x);torch.testing.assert_close(seen[0][:,3:6],l);torch.testing.assert_close(seen[0][:,6:7],d)
                for p in net.parameters():self.assertTrue(p.isfinite().all())
                self.assertEqual(m.TapetumAttention(high_frequency=True).net[0].in_channels,23)
if __name__=="__main__":unittest.main()
