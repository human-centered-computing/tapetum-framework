"""Offline, isolated-folder regression tests; real TensorFlow smoke if available."""
import importlib.util,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from PIL import Image
import evaluate
import protocol_workflow as wf
import standalone_train as tr
import standalone_test as te

HERE=Path(__file__).resolve().parent
class Tests(unittest.TestCase):
    def test_exact_sources(self):
        hashes={
            'model.py':tr.MODEL_SHA,
            'main.py':'53f719aea54d3bbc1a9fee975ba5a7bb4982b144d8e2cadfccac3651aee2ac4c',
            'utils.py':'5b1aefa788ad89da32aaa493f821dad7123dda48a506014a1a2cbc8dcd4b1738',
            'protocol_workflow.py':tr.WORKFLOW_SHA,
            'evaluate.py':'9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023',
        }
        for name,digest in hashes.items():self.assertEqual(wf.sha(HERE/name),digest,name)
        self.assertEqual(wf.blob_sha(tr.verified_model()),wf.UPSTREAM_BLOB)
        self.assertIsNotNone(wf.build_source(tr.verified_model(),1))
    def test_local_checkpoint_moved_no_metadata_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            marker=p/'checkpoint'; marker.write_text('model_checkpoint_path:"/content/old/RetinexNet-Decom-20"')
            (p/'RetinexNet-Decom-20.index').write_bytes(b'x')
            (p/'RetinexNet-Decom-20.data-00000-of-00001').write_bytes(b'x')
            tf=SimpleNamespace(train=SimpleNamespace(get_checkpoint_state=lambda _:SimpleNamespace(model_checkpoint_path='/content/old/RetinexNet-Decom-20')))
            self.assertEqual(tr.local_checkpoint(tf,p),str((p/'RetinexNet-Decom-20').resolve()))
            self.assertIn('/content/old/',marker.read_text())
            (p/'RetinexNet-Decom-20.index').unlink()
            with self.assertRaises(FileNotFoundError):tr.local_checkpoint(tf,p)
    def test_pairs_metrics_and_unpaired(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for split in ('Train','Test'):
                for part in ('Low','Normal'):(p/split/part).mkdir(parents=True)
            a=np.arange(32*32*3,dtype=np.uint8).reshape(32,32,3)
            for split,v in (('Train',a),('Test',a[::-1])):
                Image.fromarray(v).save(p/split/'Low'/'image.png')
                Image.fromarray(v).save(p/split/'Normal'/'image.png')
            train=wf.pairs(p,'Train'); test=wf.pairs(p,'Test')
            self.assertNotEqual(wf.fingerprint(train),wf.fingerprint(test))
            x,y=next(wf.batches(train,1,16,42,0));self.assertTrue(np.array_equal(x,y))
            self.assertEqual(te.active_metrics(('psnr','ssim','lpips','loe','performance'),False),('loe','performance'))
            self.assertEqual(len(te.test_items(p,False,wf)),1)
            self.assertEqual(len(te.test_items(p,True,wf)),1)
            im=evaluate.rgb(test[0][1]);self.assertAlmostEqual(evaluate.ssim(im,im),1)
            self.assertEqual(evaluate.psnr(im,im),100)
            self.assertEqual(evaluate.loe(im,im),0)
    def test_cli_and_preflight_offline(self):
        for file in ('standalone_train.py','standalone_test.py'):
            result=subprocess.run([sys.executable,str(HERE/file),'--help'],cwd=HERE,capture_output=True,text=True,check=True)
            self.assertIn('--dataset',result.stdout)
        with patch('urllib.request.urlopen',side_effect=AssertionError('unexpected source network request')):
            self.assertTrue(tr.verified_model())
    @unittest.skipUnless(importlib.util.find_spec('tensorflow') and importlib.util.find_spec('tf_keras'),'TensorFlow/legacy Keras not installed')
    def test_actual_tiny_train_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);dataset=p/'tiny'
            rng=np.random.default_rng(123)
            for split in ('Train','Test'):
                v=rng.integers(0,85,(32,32,3),dtype=np.uint8)
                for part,im in [('Low',v),('Normal',v*3)]:
                    (dataset/split/part).mkdir(parents=True)
                    Image.fromarray(im).save(dataset/split/part/'one.png')
            model=p/'weights';output=p/'results'
            subprocess.run([sys.executable,str(HERE/'standalone_train.py'),'--dataset',str(dataset),'--model-root',str(model),'--epochs-decom','1','--epochs-relight','1','--batch','1','--crop','16'],cwd=HERE,check=True)
            subprocess.run([sys.executable,str(HERE/'standalone_test.py'),'--dataset',str(dataset),'--weights',str(model),'--output',str(output),'--paired','--metrics','psnr','ssim','loe','performance','visual'],cwd=HERE,check=True)
            self.assertEqual(json.loads((model/'complete.json').read_text())['protocol']['channels'],1)
            self.assertEqual(json.loads((output/'complete.json').read_text())['images'],1)
            self.assertTrue((output/'Images'/'one'/'Enhanced.png').is_file())
if __name__=='__main__':unittest.main()
