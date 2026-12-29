"""Shared-head contract, real CPU gradients, and all panel CLI/profile routes."""
import hashlib,importlib.util,runpy,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
MODELS=('RetinexNet-Refinement','RetinexNet-3C','Retinex-Tapetum','Retinex-Tapetum-Sequence')
DATASETS=('LOL-v1','LOL-v2 / Real_captured','LOL-v2 / Synthetic','UHD-LL down4')
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
class TestSharedRefinement(unittest.TestCase):
    def test_same_bytes_params_initial_output_gradients(self):
        files=[ROOT/m/'shared_refinement.py' for m in MODELS]
        self.assertEqual(len({hashlib.sha256(p.read_bytes()).digest() for p in files}),1)
        low,r,l,base=[torch.rand(2,3,16,16,generator=torch.Generator().manual_seed(i)) for i in range(4)]
        target=low*.7+.2;all_states=[];losses=[]
        for i,p in enumerate(files):
            shared=load('shared_'+str(i),p);torch.manual_seed(42)
            m=shared.SharedRefinement()
            self.assertEqual(sum(v.numel() for v in m.parameters()),44675)
            self.assertEqual(shared.lr_at(19),.001);self.assertEqual(shared.lr_at(20),.0001)
            _,_,hf=shared.wiener_guide(low,r,l)
            feat=shared.features(low,base,r,l,hf)
            self.assertEqual(tuple(feat.shape),(2,13,16,16))
            self.assertTrue(torch.equal(feat[:,0:3],low))
            self.assertTrue(torch.equal(feat[:,3:6],base))
            self.assertTrue(torch.equal(feat[:,6:9],r))
            self.assertTrue(torch.equal(feat[:,9:12],l))
            self.assertTrue(torch.equal(feat[:,12:],hf))
            self.assertEqual(m(feat).abs().max().item(),0)
            # Verify adapter produces precisely the same output, loss and gradient.
            adapter=shared.LegacyAdapter();adapter.load_state_dict(m.state_dict())
            _,delta=adapter(torch.cat([low,r,l],1),base,hf)
            torch.testing.assert_close(m(feat),delta,rtol=0,atol=0)
            opt=torch.optim.Adam(m.parameters(),lr=shared.LR)
            loss=shared.objective(base+m(feat),target,low);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),shared.GRAD_CLIP,error_if_nonfinite=True);opt.step()
            all_states.append(m.state_dict());losses.append(loss.item())
        self.assertEqual(len(set(losses)),1)
        for state in all_states[1:]:
            for k,v in state.items():torch.testing.assert_close(v,all_states[0][k],rtol=0,atol=0)
    def test_panel_profiles(self):
        for m in MODELS:
            panel=runpy.run_path(str(ROOT/m/'standard_panel.py'))
            for dataset in DATASETS:
                p=panel['load_config']('auto',dataset);s=p['defaults']
                self.assertEqual(s['refinement_lr'],.001)
                self.assertEqual(s['seed'],42);self.assertEqual(s['crop'],96)
                if m.startswith('RetinexNet'):
                    self.assertEqual((s['width'],s['epochs'],s['batch'],s['w_char'],s['w_ssim']),(64,100,16,1.,1.))
                else:
                    self.assertEqual((s['refinement_epochs'],s['batch_size'],s['refinement_grad_clip']),(100,16,1.))
                    self.assertEqual(p['weights']['Refinement'],{'charbonnier':1.,'ssim':1.,'edge_aware_noise':1.})
                    st=dict(s,decomposition_epochs=s.get("decomposition_epochs",100),refinement_ssim=1.,refinement_edge_noise=1.)
                    cmd=panel['modern_train_command'](Path('/data'),Path('/weights'),st,'auto','all')
                    self.assertEqual(cmd[cmd.index('--refinement-head')+1],'shared64')
    def test_legacy_real_adapter_workflow(self):
        # The TensorFlow frozen model is substituted only for this CPU test;
        # the exact portable legacy feature, training and checkpoint paths run.
        from PIL import Image
        for m in MODELS[:2]:
            with tempfile.TemporaryDirectory() as td:
                root=Path(td)
                standalone=load('standalone_'+m,ROOT/m/'standalone.py')
                path,upstream=standalone.prepare()
                w=standalone.module('wf_'+m,path)
                data=root/'data'
                for role in ('Low','Normal'):(data/'Train'/role).mkdir(parents=True)
                for i in range(3):
                    x=np.random.default_rng(i).integers(20,120,(24,24,3),dtype=np.uint8)
                    Image.fromarray(x).save(data/'Train'/'Low'/f'{i}.png')
                    Image.fromarray(np.clip(x*1.7,0,255).astype(np.uint8)).save(data/'Train'/'Normal'/f'{i}.png')
                tr=w.full.pairs(data,'Train')
                def frozen(x):
                    r=x*.8+.1;l=np.repeat(x.mean(axis=-1,keepdims=True),3,axis=-1) if standalone.FROZEN_CHANNELS==1 else x*.6+.2
                    return r,l,r*l,l
                a=SimpleNamespace(device='cpu',inputs=['low','reflectance','illumination','structure'],pool=15,window=3,strength=1.,width=64,lr=.001,w_char=1.,w_ssim=1.,seed=42,crop=16,batch=2,epochs=1,model_dir=root/'model')
                protocol=w.cfg(a,{},tr,[])
                self.assertEqual(protocol['shared_refinement'],'shared-refinement-64-v1')
                self.assertEqual(protocol['input_channels'],13)
                self.assertEqual(len(list(w.shared_batches(tr,2,16,42,0))),2)
                output=w.train(a,'wiener-hf',frozen,protocol,tr,[])
                st=torch.load(output/'best.pt',weights_only=True)
                self.assertEqual(st['protocol'],protocol)
                self.assertEqual(sum(v.numel() for v in st['model'].values()),44675)
                self.assertGreater(st['model']['net.4.weight'].abs().sum().item(),0)
if __name__=='__main__':unittest.main()
