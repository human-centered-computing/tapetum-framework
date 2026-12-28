import json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from config import load_profile,dataset_key,JOINT_WEIGHTS
from colab_ui import result_path_for
from hpo import optimize,score
class HPO(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_dataset_config_and_cross(self):
        self.assertEqual(load_profile()['weights'],JOINT_WEIGHTS)
        self.assertEqual(load_profile('auto','LOL-v1')['name'],'config-lolv1')
        self.assertEqual(load_profile('auto','Missing')['name'],'default')
        self.assertEqual(dataset_key('LOL-v2 / Real_captured'),'lolv2-realcaptured')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'config-lolv1.py').write_text("PROFILE={'weights':{'RGB':{'ssim':.7}},'defaults':{'lr':.0002}}")
            r=load_profile('config-lolv1','LOL-v1',p)
            self.assertEqual(r['weights']['RGB']['ssim'],.7);self.assertEqual(r['defaults']['lr'],.0002)
            (p/'config-lolv1.py').write_text("print('not allowed')")
            with self.assertRaises(ValueError):load_profile('config-lolv1','LOL-v1',p)
        self.assertEqual(result_path_for('/tmp/run','RetinexTapetum-config-lolv1','LOL-v1','LOL-v2 / Real_captured'),Path('/tmp/run/resultcross/RetinexTapetum/LOL-v1/LOL-v2-Real_captured/config-lolv1'))
        self.assertEqual(result_path_for('/tmp/run','RetinexTapetum','LOL-v1','LOL-v1'),Path('/tmp/run/results/RetinexTapetum/LOL-v1'))
        self.assertEqual(result_path_for('/tmp/run','RetinexTapetum','LOL-v2 / Real_captured','LOL-v2 / Real_captured'),Path('/tmp/run/results/RetinexTapetum/LOL-v2-Real_captured'))
        self.assertEqual(score({'ssim':.7,'lpips':.2,'psnr':100},'psnr',{'ssim':.8}),-1e6)
        self.assertEqual(score({'ssim':.8,'lpips':.3,'psnr':100},'psnr',{'ssim':.79,'lpips':.2}),-1e6)
    def test_profile_ui_real_widgets(self):
        try:import ipywidgets
        except ImportError:self.skipTest('ipywidgets unavailable')
        import colab_ui as ui
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for name in ['LOL-v1','LOL-v2/Real_captured']:
                for split in ['Train','Test']:
                    for kind in ['Low','Normal']:
                        folder=root/'datasets'/name/split/kind;folder.mkdir(parents=True)
                        Image.fromarray(np.zeros((16,16,3),np.uint8)).save(folder/'1.png')
            with patch.object(ui,'ROOT',root),patch.object(ui,'DRIVE',root/'drive'),patch('IPython.display.display') as display:
                ui.show();widgets={w.description:w for w in display.call_args.args[0].children if hasattr(w,'description')}
                self.assertEqual(widgets['Eğitim Config'].value,'default')
                widgets['Eğitim Config'].value='config-lolv1'
                widgets['Eğitilen veri seti'].value='LOL-v2 / Real_captured'
                self.assertEqual(widgets['Eğitim verisi'].value,'LOL-v1')
                self.assertEqual(widgets['Test verisi'].value,'LOL-v1')
                self.assertEqual(widgets['Eğitim seçimi'].value,'refinement')
                self.assertFalse(widgets['Hazır Base checkpoint'].disabled)
                widgets['Eğitim seçimi'].value='all'
                self.assertTrue(widgets['Hazır Base checkpoint'].disabled)
    def test_real_optuna_structure_train_only(self):
        try:import optuna
        except ImportError:self.skipTest('Optuna unavailable')
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);data=root/'LOL-v1'
            for typ in ('Low','Normal'):(data/'Train'/typ).mkdir(parents=True)
            for k in range(5):
                x=np.random.default_rng(k).integers(10,90,(24,24,3),dtype=np.uint8)
                Image.fromarray(x).save(data/'Train'/'Low'/f'{k}.png')
                Image.fromarray((x.astype(float)*2).clip(0,255).astype(np.uint8)).save(data/'Train'/'Normal'/f'{k}.png')
            (data/'Test').write_text('This is deliberately not a dataset folder.')
            configs=root/'config';configs.mkdir()
            (configs/'config-lolv1.py').write_text("PROFILE={'defaults':{'batch_size':2,'crop':16}}")
            out=root/'hpo';r=optimize(data,out,profile='config-lolv1',profile_dir=configs,stage='structure',trials=2,epochs=1,eval_every=1,device='cpu',start=True)
            self.assertEqual(r['weights']['RGB']['chroma'],1.)
            selected=list(out.glob('*/structure-best.json'));self.assertEqual(len(selected),1)
            v=json.loads(selected[0].read_text());self.assertIn('ssim',v['validation'])
            protocol=json.loads((selected[0].parent/'protocol.json').read_text());self.assertEqual(len(protocol['split']['train']),4);self.assertEqual(len(protocol['split']['validation']),1)
            self.assertTrue((selected[0].parent/'study.db').exists())
if __name__=='__main__':unittest.main()
