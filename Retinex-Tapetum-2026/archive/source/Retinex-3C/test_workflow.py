import os, tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image
from workflow import pairs,batches,build_source,blob_sha,UPSTREAM_BLOB,noise,flat_mask

class Tests(unittest.TestCase):
    def test_exact_upstream_source_and_two_variants(self):
        raw=Path(os.environ.get('RETINEX_UPSTREAM_SOURCE','/tmp/retinex-upstream-model.py')).read_bytes()
        self.assertEqual(blob_sha(raw),UPSTREAM_BLOB)
        self.assertIsNotNone(build_source(raw,1));self.assertIsNotNone(build_source(raw,3))
        with self.assertRaises(ValueError):build_source(raw+b'\n',3)
    def test_pair_and_patch_plan(self):
        with tempfile.TemporaryDirectory() as f:
            p=Path(f)
            for part in ('Low','Normal'):(p/'Train'/part).mkdir(parents=True)
            x=np.arange(16*16*3,dtype=np.uint8).reshape(16,16,3)
            Image.fromarray(x).save(p/'Train/Low/a.png')
            Image.fromarray(x).save(p/'Train/Normal/A.png')
            data=pairs(p,'Train')
            a,b=next(batches(data,1,8,42,0));c,d=next(batches(data,1,8,42,0))
            self.assertTrue(np.array_equal(a,b));self.assertTrue(np.array_equal(a,c))
            (p/'Train/Normal/A.png').unlink()
            with self.assertRaises(ValueError):pairs(p,'Train')
    def test_noise_constant(self):
        x=np.full((24,24,3),.25,dtype=np.float32);m=flat_mask(x)
        self.assertLess(noise(x,m),1e-5)
if __name__=='__main__':unittest.main()
