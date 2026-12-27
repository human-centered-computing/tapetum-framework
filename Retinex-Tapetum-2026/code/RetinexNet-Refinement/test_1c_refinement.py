"""Synthetic checkpoint/protocol and independent entrypoint tests (no GPU/weights)."""
import importlib.util,json,tempfile,unittest,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
CODE=HERE.parent
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
one=load('test_1c_adapter',HERE/'colab_runner.py')
three=load('test_3c_adapter',CODE/'RetinexNet-3C-Refinement'/'colab_runner.py')
class RefinementTests(unittest.TestCase):
    def test_separate_model_paths(self):
        self.assertEqual(one.FROZEN_CHANNELS,1)
        self.assertEqual(three.FROZEN_CHANNELS,3)
        self.assertEqual(one.frozen_path('/tmp','LOL-v1'),Path('/tmp/models/RetinexNet/LOL-v1/checkpoints'))
        self.assertEqual(three.frozen_path('/tmp','LOL-v1'),Path('/tmp/models/RetinexNet-3C/LOL-v1/checkpoints'))
        self.assertEqual(one.model_path('/tmp','LOL-v1'),Path('/tmp/models/RetinexNet-Refinement/LOL-v1/checkpoints'))
    def test_native_workflow_uses_correct_graph(self):
        path=CODE/'RetinexNet-3C-Refinement'/'wiener_workflow.py'
        raw=path.read_text()
        derived=one.adapt_workflow_1c(raw)
        self.assertIn("proto['channels']!=1",derived)
        self.assertIn("full.graph_model(full.upstream(upstream).read_bytes(),1,seed,tf)",derived)
        self.assertIn("full.graph_model(full.upstream(upstream).read_bytes(),3,seed,tf)",raw)
        self.assertIn("def train(a,mode,frozen,protocol,tr,va):",derived)
        with self.assertRaises(ValueError):one.adapt_workflow_1c(derived)
    def test_manifest_and_metric_semantics(self):
        standard=json.loads((CODE.parent/'application'/'comparison_standard.json').read_text())
        self.assertEqual(standard['models']['RetinexNet-Refinement'],standard['models']['RetinexNet-3C-Refinement'])
        comp=load('test_comp_1c',CODE/'compare_retinex.py')
        self.assertEqual(comp.EXPORTS['RetinexNet-Refinement']['Enhanced'],'Base')
        self.assertEqual(comp.EXPORTS['RetinexNet-Refinement']['Refined'],'Enhanced')
        self.assertEqual(one.selected_metrics(['psnr','ssim','niqe'],False),('niqe',))
if __name__=='__main__':unittest.main()
