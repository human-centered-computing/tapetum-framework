"""No real training data/checkpoints; tiny independent pipeline regression."""
import json,tempfile,unittest,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import developer
from developer import folders,load_component
from tensor_io import read_stage,write_stage,read_image,digest,upstream,as_numpy
from model import RetinexTapetum
from model_decomnet_rgb import RetinexNetRGBDecom
import decomnet,auxiliary_signals,tapetum_module,reconstruction,comparison,training
from prepare_dataset import prepare_dataset
from dataset_arrays import export,record,read
from dataset_manager import variant_name

class DeveloperTest(unittest.TestCase):
    def test_tensor_exact_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'a';a=np.array([[[[-.02143674,1.2451231]]]],dtype=np.float32)
            write_stage(folder,{'signal':a},stage='auxiliary',sample='a',provenance={},modes={'signal':'signed'})
            b,_=read_stage(folder);np.testing.assert_array_equal(as_numpy(b['signal']),a)
            with self.assertRaises(FileExistsError):write_stage(folder,{'signal':a},stage='auxiliary',sample='a',provenance={})
            with (folder/'signal.npy').open('ab') as f:f.write(b'x')
            with self.assertRaises(ValueError):read_stage(folder)

    def test_dataset_modes(self):
        self.assertEqual(str(variant_name('LOL-v1','GR')),'LOL-v1-RG')
        self.assertEqual(str(variant_name('LOL-v2/Real_captured','B')),'LOL-v2/Real_captured-B')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'original'
            for role in ('Low','Normal'):(src/'Train'/role).mkdir(parents=True)
            lo=src/'Train'/'Low'/'x.png';hi=src/'Train'/'Normal'/'x.png'
            Image.new('RGB',(8,8),(10,20,30)).save(lo)
            Image.new('RGB',(8,8),(100,150,200)).save(hi)
            prepare_dataset(src,root/'copy',splits=('Train',))
            self.assertEqual(digest(lo),digest(root/'copy'/'Train'/'Low'/'x.png'))
            prepare_dataset(src,root/'blue','normal-channels','B',('Train',))
            p=next((root/'blue'/'Train'/'Low').iterdir())
            self.assertEqual(Image.open(p).getpixel((0,0)),(10,20,200))
            self.assertEqual(tuple(np.load(root/'blue'/'Tensors'/'Train'/'Low'/(p.name+'.npy'),allow_pickle=False)[0,0]),(10,20,200))
            self.assertEqual(Image.open(lo).getpixel((0,0)),(10,20,30))
    def test_complete_pipeline_comparison_and_component_training(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset=root/'dataset'
            for k in ('Low','Normal'):(dataset/'Train'/k).mkdir(parents=True)
            items=[]
            for i in range(3):
                name=f's{i}'
                lo=dataset/'Train'/'Low'/(name+'.png'); hi=dataset/'Train'/'Normal'/(name+'.png')
                Image.fromarray(np.full((16,16,3),30+i*4,dtype=np.uint8)).save(lo)
                Image.fromarray(np.full((16,16,3),120+i*4,dtype=np.uint8)).save(hi)
                items.append((name,lo,hi))
            export(dataset)
            run=root/'outputs'/'fixture'/'Train'/'run1';run.mkdir(parents=True)
            spec={'dataset':'fixture','split':'Train','samples':{k:{'low_sha256':digest(l),'normal_sha256':digest(n),'low_npy_sha256':record(dataset,l)['npy_sha256'],'normal_npy_sha256':record(dataset,n)['npy_sha256']} for k,l,n in items}}
            (run/'dataset.json').write_text(json.dumps(spec))
            dec=RetinexNetRGBDecom(3).eval();model=RetinexTapetum(base=8,lambda_max=1.35).eval()
            for k,l,_ in items:
                d,s,t,r=folders(run,'baseline',k);low=read(dataset,l)
                decomnet.run(low,dec,d,sample=k,weight_id='synthetic-fixture')
                auxiliary_signals.run(d,s)
                tapetum_module.run(d,s,t,model,weight_id='synthetic-fixture',variant='baseline')
                reconstruction.run(d,s,t,r,model,weight_id='synthetic-fixture',variant='baseline')
                # Same frozen tensors, independent alternative RGB gate.
                _,_,t2,r2=folders(run,'candidate',k)
                tapetum_module.run(d,s,t2,model,weight_id='synthetic-fixture',variant='baseline',rgb=False)
                reconstruction.run(d,s,t2,r2,model,weight_id='synthetic-fixture',variant='baseline')
                # Reconstructor-only variant reuses baseline Tapetum.
                _,_,_,r3=folders(run,'no-refine',k)
                reconstruction.run(d,s,t,r3)
                x,_=read_stage(d);z,_=read_stage(t);q,_=read_stage(r)
                self.assertTrue(torch.equal(z['I_base'],x['R']*z['L_t']))
                self.assertTrue(torch.equal(q['enhanced'],(q['I_base']+q['residual']).clamp(0,1)))
            p=comparison.compare(run,items,'baseline','candidate',dataset_root=dataset)
            self.assertTrue((p/'mean.csv').is_file());self.assertTrue((p/'delta.csv').is_file())
            chosen=comparison.compare(run,items,'baseline','candidate',dataset_root=dataset,selected=['psnr','entropy_bits'],label='selected')
            import csv
            with (chosen/'mean.csv').open() as f: cols=csv.DictReader(f).fieldnames
            self.assertIn('psnr',cols);self.assertIn('entropy_bits',cols);self.assertNotIn('ssim',cols);self.assertNotIn('colorfulness',cols)
            self.assertTrue((comparison.compare(run,items,'baseline','no-refine',dataset_root=dataset)/'delta.csv').is_file())
            old=training.ROOT;training.ROOT=root
            try:
                args=['--dataset','fixture','--dataset-root',str(dataset),'--output',str(root/'outputs'),'--input-run','run1','--experiment','synthetic','--models-root',str(root),'--base','8','--crop','8','--epochs','1']
                tpath=training.train('tapetum',args);rpath=training.train('reconstruction',args)
                self.assertTrue((tpath/'best.pt').exists());self.assertTrue((rpath/'best.pt').exists())
                load_component(tpath/'best.pt','baseline',8,1.35,'tapetum','cpu')
                load_component(rpath/'best.pt','baseline',8,1.35,'reconstruction','cpu')
                a2=args.copy();a2[a2.index('--experiment')+1]='ablated'
                apath=training.train('tapetum',a2+['--no-rgb','--no-dark'])
                state=torch.load(apath/'best.pt',weights_only=True,map_location='cpu')
                self.assertEqual(state['training_ablation'],{'rgb':False,'dark':False,'spatial':True,'d_signal':True,'fixed_gain':1.})
                self.assertEqual(json.loads((apath/'training.json').read_text())['active_trainable_modules'],['lambda_map_net'])
                trained=load_component(apath/'best.pt','baseline',8,1.35,'tapetum','cpu')
                d,s,_,_=folders(run,'baseline','s0')
                with self.assertRaises(ValueError):tapetum_module.run(d,s,root/'invalid',trained,weight_id='synthetic',variant='baseline')
                tapetum_module.run(d,s,root/'ablation',trained,weight_id='synthetic',variant='baseline',rgb=False,dark=False)
                x,_=read_stage(d); y,_=read_stage(s)
                z=tapetum_module.tapetum_forward(model,x['low'],x['R'],x['L'],y['D'],rgb=False,spatial=False,d_signal=False)
                self.assertTrue(torch.equal(z['L_t'],x['L']))
                z2=tapetum_module.tapetum_forward(model,x['low'],x['R'],x['L'],y['D'],rgb=True,spatial=False,d_signal=False)
                self.assertTrue(torch.equal(z2['Lambda'],torch.ones_like(x['L'])))
                a3=args.copy();a3[a3.index('--experiment')+1]='no-hf'
                hfpath=training.train('reconstruction',a3+['--no-hf-signal'])
                self.assertFalse(torch.load(hfpath/'best.pt',weights_only=True,map_location='cpu')['training_ablation']['hf'])
            finally:training.ROOT=old
if __name__=='__main__':unittest.main()
