"""Isolated-source checks and actual small CPU forward/backward; no real data."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import standalone


class StandaloneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine_path = standalone.verify_sources()
        sys.path.insert(0, str(cls.engine_path.parent))
        import swap_stable
        cls.engine = swap_stable

    def test_isolated_package(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "export"
            shutil.copytree(standalone.HERE, root, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
            res = subprocess.run([sys.executable, str(root / "standalone.py"), "--verify-only"],
                                 cwd=d, capture_output=True, text=True, check=True)
            self.assertIn("12 bundled source files verified", res.stdout)
            # A separate process imports the exact local runtime, not project siblings.
            code = """import sys
from pathlib import Path
root=Path(sys.argv[1]).resolve();sys.path.insert(0,str(root/'Standalone/Tests/8-Tapetum-Swap'))
import swap_stable
assert Path(swap_stable.__file__).resolve().is_relative_to(root)
assert Path(swap_stable.full.__file__).resolve().is_relative_to(root)
assert set(swap_stable.CASES)=={'rgb','spatial','both'}
"""
            subprocess.run([sys.executable, "-c", code, str(root)], cwd=d, check=True)
            (root / "Standalone/model.py").write_text("modified")
            res = subprocess.run([sys.executable, str(root / "standalone.py"), "--verify-only"],
                                 cwd=d, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Missing or modified bundled source",res.stderr)

    def test_bundled_upstream_without_network(self):
        # The historical workflow's generic method accepts a cache path.
        # The standalone launcher only passes the verified bundled path.
        s = self.engine
        with mock.patch.object(s.full.urllib.request,"urlopen",side_effect=AssertionError("network")):
            source=s.full.upstream(standalone.BUNDLE/standalone.UPSTREAM)
            self.assertEqual(source, standalone.BUNDLE/standalone.UPSTREAM)
            self.assertIsNotNone(s.full.build_source(source.read_bytes(),3))

    def test_independent_mode_gradients_and_frozen_refiner(self):
        import torch
        torch.set_num_threads(1)
        s = self.engine
        p = dict(width=32, selected_inputs=['low','structure'], pool=15, window=3, strength=1.)
        for mode, active in s.CASES.items():
            with self.subTest(mode=mode):
                m=s.make_model(p,mode,'cpu')
                params=s.configure(m,mode,True)
                snapshot={k:v.detach().clone() for k,v in m.refine.state_dict().items()}
                x,r,l=[torch.rand(1,3,16,16)*.5+.1 for _ in range(3)]
                out=s.predict(m,mode,x,r,l)
                self.assertTrue(torch.equal(out['enhanced'],out['raw'].clamp(0,1)))
                out['raw'].mean().backward()
                self.assertTrue(any(q.grad is not None and torch.any(q.grad!=0) for q in params))
                torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
                torch.optim.Adam(params,lr=.0001).step()
                for name,on in zip(('rgb','spatial'),active):
                    self.assertTrue(all(q.requires_grad==on for q in getattr(m,name).parameters()))
                self.assertTrue(all(q.grad is None and not q.requires_grad for q in m.refine.parameters()))
                self.assertTrue(all(torch.equal(v,snapshot[k]) for k,v in m.refine.state_dict().items()))


if __name__=="__main__":
    unittest.main()
