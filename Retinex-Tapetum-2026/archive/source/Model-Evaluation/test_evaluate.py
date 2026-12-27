import tempfile, unittest, json, csv
from pathlib import Path
import numpy as np
from PIL import Image
from evaluate import evaluate, loe

class EvaluationTest(unittest.TestCase):
    def test_common_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for name in ("low","normal","a","b"): (p/name).mkdir()
            arr=np.tile(np.arange(32,dtype=np.uint8)[None,:,None],(32,1,3))*4
            for d,im in [("low",arr),("normal",arr+30),("a",arr+30),("b",arr+40)]:
                Image.fromarray(im).save(p/d/"image.png")
            manifest={"dataset":"synthetic","low":str(p/"low"),"normal":str(p/"normal"),"models":[{"name":"A","mode":"original","enhanced":str(p/"a")},{"name":"B","mode":"custom","enhanced":str(p/"b")}]}
            r=evaluate(manifest,p/"paired",["psnr","ssim","loe"],1)
            self.assertEqual(r[0]["psnr"],100); self.assertAlmostEqual(r[0]["ssim"],1,places=5)
            self.assertLess(r[1]["psnr"],100); self.assertTrue((p/"paired"/"complete.json").exists())
            self.assertEqual(r[0]["loe"],0); self.assertTrue((p/"paired"/"comparison_001.png").exists())
            del manifest["normal"]
            r=evaluate(manifest,p/"unpaired",["psnr","ssim","loe"])
            self.assertIsNone(r[0]["psnr"]); self.assertIsNone(r[0]["ssim"])
            (p/"b"/"image.png").rename(p/"b"/"wrong.png")
            with self.assertRaises(ValueError): evaluate(manifest,p/"invalid",["loe"])
            self.assertFalse((p/"invalid").exists())
if __name__=="__main__": unittest.main()
