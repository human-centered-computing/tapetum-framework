import importlib.util,unittest,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('runner',HERE/'colab_runner.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
class Canonical(unittest.TestCase):
    def test_prepare_uses_current_sources(self):
        workflow,model=runner.prepare(HERE.parents[1])
        self.assertEqual(workflow,HERE/'wiener_workflow.py')
        self.assertEqual(model,HERE.parent/'RetinexNet'/'model.py')
    def test_frozen_source(self):
        with tempfile.TemporaryDirectory() as p:
            base=Path(p);ds='RetinexNet-Dataset'
            canonical=base/'models'/'RetinexNet-3C'/ds/'checkpoints'
            selected=base/'tests'/'RetinexNet-3C'/ds/'run'/'checkpoints'
            self.assertEqual(runner.frozen_source(base,ds,'Result',selected),canonical.resolve())
            self.assertEqual(runner.frozen_source(base,ds,'Test'),canonical.resolve())
            self.assertEqual(runner.frozen_source(base,ds,'Test',selected),selected.resolve())
            with self.assertRaises(ValueError):runner.frozen_source(base,ds,'Test',base/'results'/'RetinexNet-3C')
if __name__=='__main__':unittest.main()
