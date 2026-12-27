import csv,json,tempfile,unittest
from pathlib import Path
from compare_retinex import compare,MODELS

class CompareTests(unittest.TestCase):
    def make(self,root,m,hash_,scores):
        p=root/'results'/m/'RetinexNet-Dataset';p.mkdir(parents=True)
        (p/'protocol.json').write_text(json.dumps(dict(paired=True,metric_source='same',metric_convention='same',test=[dict(image='a',low_sha256=hash_,normal_sha256='normal')])))
        (p/'complete.json').write_text('{}')
        for name,row in [('per_image.csv',dict(image='a',**scores)),('summary.csv',dict(images=1,**scores))]:
            with (p/name).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
    def test_common(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            self.make(root,MODELS[0],'input',{'psnr':20,'ssim':.8});self.make(root,MODELS[1],'input',{'psnr':21})
            rows=compare(root,'RetinexNet-Dataset',MODELS[:2])
            self.assertEqual(rows[1]['psnr'],21)
            self.assertNotIn('ssim',rows[0])
    def test_mismatch(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            self.make(root,MODELS[0],'input',{'psnr':20});self.make(root,MODELS[1],'different',{'psnr':21})
            with self.assertRaises(ValueError):compare(root,'RetinexNet-Dataset',MODELS[:2])

if __name__=='__main__':unittest.main()
