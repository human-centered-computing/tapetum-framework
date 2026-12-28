"""Verify standalone source equivalence and isolated CLI/optional TensorFlow run."""
import ast, hashlib, importlib.util, json, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
FILES=('model.py','utils.py','workflow.py','evaluate.py','standalone_train.py','standalone_test.py','upstream_model.py')
NAMES={'concat','DecomNet','RelightNet','lowlight_enhance'}

class StandaloneTests(unittest.TestCase):
    def test_same_seven_changes(self):
        from workflow import blob_sha, UPSTREAM_BLOB
        raw=(HERE/'upstream_model.py').read_bytes()
        self.assertEqual(blob_sha(raw),UPSTREAM_BLOB)
        f=next(n for n in ast.parse((HERE/'workflow.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='build_source')
        replacements=next(n for n in ast.walk(f) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='replacements')
        source=raw.decode()
        for old,new in ast.literal_eval(replacements.value):
            self.assertEqual(source.count(old),1); source=source.replace(old,new)
        def model_defs(code):
            return [ast.dump(n,include_attributes=False) for n in ast.parse(code).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in NAMES]
        self.assertEqual(model_defs(source),model_defs((HERE/'model.py').read_text()))
    def test_pinned_evaluator(self):
        self.assertEqual(hashlib.sha256((HERE/'evaluate.py').read_bytes()).hexdigest(),'9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023')
    def copy(self,root):
        dest=Path(root)/'RetinexNet-3C';dest.mkdir()
        for filename in FILES:shutil.copyfile(HERE/filename,dest/filename)
        return dest
    def test_isolated_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=self.copy(tmp)
            for name in ('standalone_train.py','standalone_test.py'):
                r=subprocess.run([sys.executable,str(dest/name),'--help'],cwd=tmp,capture_output=True,text=True)
                self.assertEqual(r.returncode,0,r.stderr)
                self.assertIn('--dataset',r.stdout)
    def test_unpaired_metric_filter(self):
        import standalone_test
        self.assertEqual(standalone_test.active_metrics(['psnr','ssim','lpips','loe','visual'],False),('loe','visual'))
    @unittest.skipUnless(importlib.util.find_spec('tensorflow') and importlib.util.find_spec('tf_keras'),'TensorFlow and tf-keras not installed')
    def test_legacy_checkpoint_exact_graph_equivalence(self):
        import numpy as np
        import standalone_train, workflow
        tf=standalone_train.tensorflow()
        x=np.random.default_rng(43).random((1,25,31,3),dtype=np.float32)
        attrs=('output_R_low','output_I_low','output_I_delta','output_S')
        with tempfile.TemporaryDirectory() as tmp:
            old,sess=workflow.graph_model((HERE/'upstream_model.py').read_bytes(),3,42,tf)
            try:
                before=sess.run([getattr(old,k) for k in attrs],{old.input_low:x})
                old.saver_Decom.save(sess,str(Path(tmp)/'decom'))
                old.saver_Relight.save(sess,str(Path(tmp)/'relight'))
            finally:sess.close()
            model,sess=standalone_train.graph_model(42,tf)
            try:
                model.saver_Decom.restore(sess,str(Path(tmp)/'decom'))
                model.saver_Relight.restore(sess,str(Path(tmp)/'relight'))
                after=sess.run([getattr(model,k) for k in attrs],{model.input_low:x})
            finally:sess.close()
            for name,a,b in zip(attrs,before,after):
                self.assertTrue(np.array_equal(a,b),name)
    @unittest.skipUnless(importlib.util.find_spec('tensorflow') and importlib.util.find_spec('tf_keras'),'TensorFlow and tf-keras not installed')
    def test_isolated_real_train_test(self):
        import numpy as np
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            dest=self.copy(tmp);p=Path(tmp);data=p/'dataset'
            for split,seed in [('Train',1),('Test',2)]:
                x=np.random.default_rng(seed).integers(10,70,(32,32,3),dtype=np.uint8)
                for part,im in [('Low',x),('Normal',x*3)]:
                    path=data/split/part;path.mkdir(parents=True)
                    Image.fromarray(im).save(path/'example.png')
            # Real one-step/epoch, no external model or metric downloads.
            train=[sys.executable,str(dest/'standalone_train.py'),'--dataset',str(data),'--model-root',str(p/'models'),'--epochs-decom','1','--epochs-relight','1','--batch','1','--crop','16']
            r=subprocess.run(train,cwd=tmp,capture_output=True,text=True,timeout=180);self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            weights=p/'models'/'RetinexNet-3C'
            # Test a copied checkpoint directory (metadata must be portable).
            copied=p/'copied-checkpoint';shutil.copytree(weights,copied)
            r=subprocess.run([sys.executable,str(dest/'standalone_test.py'),'--dataset',str(data),'--weights',str(copied),'--output',str(p/'results'),'--paired','--metrics','psnr','ssim','loe','visual','performance','enhanced-noise'],cwd=tmp,capture_output=True,text=True,timeout=180)
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            summary=json.loads((p/'results'/'complete.json').read_text())
            self.assertEqual(summary['images'],1);self.assertEqual(summary['parameters'],448073)
            self.assertTrue((p/'results'/'Images'/'example'/'Enhanced.png').is_file())
if __name__=='__main__':unittest.main()
