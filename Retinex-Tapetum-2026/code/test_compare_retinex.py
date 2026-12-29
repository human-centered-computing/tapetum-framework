import csv,json,tempfile,unittest
from pathlib import Path
from compare_retinex import compare,MODELS,selected_images,visual_comparison

class CompareTests(unittest.TestCase):
    def make(self,root,m,hash_,scores):
        p=root/'results'/m/'RetinexNet-Dataset';p.mkdir(parents=True)
        (p/'protocol.json').write_text(json.dumps(dict(paired=True,metric_source='same',metric_convention='same',model_training={'shared_refinement':'shared-refinement-64-v1'},test=[dict(image='a',low_sha256=hash_,normal_sha256='normal')])))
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

    def test_visual_standard(self):
        self.assertNotIn(('refinement','Refined'),selected_images(MODELS[0]))
        self.assertIn(('refinement','Refined'),selected_images(MODELS[2]))
        self.assertIn(('enhancement','RGBAttentionMap'),selected_images('Retinex-Tapetum'))
        from PIL import Image
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for m in (MODELS[0],MODELS[2]):
                self.make(root,m,'input',{'psnr':20})
                d=root/'results'/m/'RetinexNet-Dataset'/'Images'/'a';d.mkdir(parents=True)
                for n,c in [('Reflectance','white'),('Illumination','gray'),('Enhanced','red'),('Base','green')]:
                    Image.new('RGB',(10,10),c).save(d/(n+'.png'))
            out=visual_comparison(root,'RetinexNet-Dataset',(MODELS[0],MODELS[2]),root/'visuals')
            self.assertEqual(len(out),1)
            with Image.open(out[0]) as im:
                # The third row is enhancement. 3C-Refinement must show Base.
                self.assertEqual(im.getpixel((540,26+2*266+26+120)),(0,128,0))
                # The fourth row is refinement, only the refinement model has it.
                self.assertEqual(im.getpixel((540,26+3*266+26+120)),(255,0,0))
                self.assertEqual(im.getpixel((180,26+3*266+26+120)),(20,20,20))

if __name__=='__main__':unittest.main()
