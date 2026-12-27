import ast
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent.parent/'archive/source/Retinex-3C/workflow.py'
tree=ast.parse((HERE/'colab_41.py').read_text())
scope=dict(Path=Path,json=json,shutil=shutil)
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[]),str(HERE/'colab_41.py'),'exec'),scope)

class DirectCheckpointTest(unittest.TestCase):
    def test_pinned_adapter(self):
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890')
        adapted=scope['native_adapter'](SOURCE)
        ast.parse(adapted)
        self.assertIn('out=a.model_root\n',adapted)
        self.assertIn('folder=a.model_root;',adapted)
        self.assertIn("out=a.output\n",adapted)
        self.assertIn("workflow_sha256':sha(Path(__file__))",adapted)
        self.assertNotIn("out=a.model_root/f",adapted)
        self.assertIn('for c in a.channels:',adapted)
    def test_fresh_placeholder_resume_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            model=Path(d)/'models/RetinexNet/RetinexNet-Dataset/checkpoints'
            stage=scope['training_stage']; cfg={'channels':1}
            self.assertEqual(stage(model,'01',False,True,False,cfg),model)
            (model/'Resume').mkdir(parents=True)
            (model/'Resume/.gitkeep').touch()
            self.assertEqual(stage(model,'01',False,False,False,cfg),model)
            (model/'protocol.json').write_text(json.dumps(cfg))
            (model/'Resume/state.json').write_text(json.dumps({'checkpoint':'full-1'}))
            for name in ('full-1.index','full-1.data-00000-of-00001'):(model/'Resume'/name).touch()
            self.assertEqual(stage(model,'01',True,False,False,cfg),model)
            with self.assertRaises(FileExistsError):stage(model,'01',False,False,False,cfg)
            self.assertEqual(stage(model,'01',False,True,True,cfg),model)
            self.assertTrue(model.with_name('checkpoints-backup-01').exists())
            model.mkdir();(model/'unknown').touch()
            self.assertEqual(stage(model,'02',False,True,False,cfg),model)
            self.assertFalse(model.exists())
            self.assertFalse(any(model.parent.glob('.pending-*')))
if __name__=='__main__':unittest.main()
