"""Synthetic CPU checks only; never reads or writes real project models."""
import tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import workflow as w
from model import RetinexTapetum
class Joint(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_intermediate_map_checkboxes(self):
        from colab_ui import intermediate_map_checks,selected_intermediate_maps,MAP_NAMES
        from types import SimpleNamespace
        class FakeWidgets:
            @staticmethod
            def Layout(**kwargs):return kwargs
            @staticmethod
            def Checkbox(**kwargs):return SimpleNamespace(**kwargs)
        checks=intermediate_map_checks(FakeWidgets)
        self.assertEqual(selected_intermediate_maps(checks),MAP_NAMES)
        checks[MAP_NAMES[0]].value=False
        self.assertEqual(selected_intermediate_maps(checks),MAP_NAMES[1:])
        for check in checks.values():check.value=False
        self.assertEqual(selected_intermediate_maps(checks),())
    def test_edge_aware_noise_gradient_and_target(self):
        from joint_losses import edge_aware_noise_loss,tapetum_noise_auxiliary,WEIGHTS
        torch.manual_seed(42)
        y=torch.full((1,3,24,24),.4);y[:,:,:,12:]=.7
        x=y*.1
        noisy=y+.05*torch.randn_like(y)
        self.assertEqual(float(edge_aware_noise_loss(y,x,y)),0.)
        self.assertGreater(float(edge_aware_noise_loss(noisy,x,y)),0.)
        self.assertGreater(float(edge_aware_noise_loss(torch.full_like(y,.55),x,y)),0.)
        m=RetinexTapetum(base=8);o=m(x,y)
        self.assertEqual(WEIGHTS['Tapetum']['edge_aware_noise'],.05)
        loss=tapetum_noise_auxiliary(o,x,y,m.tapetum_net,m.lambda_map_net)
        loss.backward()
        for net in (m.tapetum_net,m.lambda_map_net):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in net.parameters()))
        for net in (m.decom_net,m.refine_net):
            self.assertTrue(all(p.grad is None for p in net.parameters()))
        # 25-channel T, existing Wiener cue still reaches Refinement.
        self.assertEqual(m.tapetum_net.net[0].in_channels,25)
        seen=[]
        hook=m.refine_net.register_forward_pre_hook(lambda _,args:seen.append(args[0][:,-1:].detach()))
        try:o=m(x,y)
        finally:hook.remove()
        torch.testing.assert_close(seen[0],o['frequency_high'])

    def test_model(self):
        m=RetinexTapetum(base=8)
        self.assertEqual(tuple(m.decom_net.head.weight.shape),(64,3,9,9))
        self.assertEqual(len(m.decom_net.body),5)
        self.assertEqual(m.decom_net.out.out_channels,6)
        full=RetinexTapetum(base=64)
        self.assertEqual(sum(p.numel() for p in full.parameters()),377879)
        self.assertEqual(full.tapetum_net.net[0].in_channels,25)
        self.assertEqual(full.tapetum_net.net[0].out_channels,64)
        self.assertEqual(full.tapetum_net.net[2].in_channels,64)
        self.assertEqual(full.tapetum_net.net[-1].out_channels,3)
        self.assertEqual(sum(p.numel() for p in full.lambda_map_net.parameters()),117825)
        self.assertEqual(full.ARCHITECTURE,"joint-3c-rgb-wiener-single-lambda-rich-h-global-attention-width64-v5")
        x=torch.rand(2,3,17,19);y=torch.rand_like(x);o=m(x,y)
        self.assertTrue(torch.all(o['illumination_t']>=-1e-7))
        self.assertTrue(torch.all(o['illumination_t']<=1.0+1e-7))
        l,h,t=o['illumination_low'],o['spatial_strength'],o['tapetum_attention']
        self.assertEqual(tuple(h.shape),(2,1,17,19))
        self.assertEqual(tuple(o['lambda_map'].shape),(2,1,17,19))
        self.assertEqual(tuple(o['selected_gate'].shape),(2,1,17,19))
        self.assertEqual(tuple(o['headroom'].shape),(2,1,17,19))
        self.assertTrue(torch.all((h>=-1)&(h<=1)))
        torch.testing.assert_close(o['illumination_t'],l+h*torch.where(h<0,l.amin(1,keepdim=True),1-l.amax(1,keepdim=True))*t)
        self.assertTrue(torch.all((o['tapetum_attention']>=0)&(o['tapetum_attention']<=1)))
        self.assertEqual(o['enhanced'].shape,x.shape)
        loss,terms=w.joint_objective(o,x,y,m.tapetum_net,m.lambda_map_net);loss.backward()
        self.assertIn("RGBTapetum",terms)
        for name in ('decom_net','tapetum_net','lambda_map_net','refine_net'):
            ps=list(getattr(m,name).parameters())
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in ps),name)
            self.assertTrue(any(p.grad.abs().sum()>0 for p in ps),name)
    def test_attention_context_and_controls(self):
        from model import TapetumAttention
        from joint_losses import attention_target_loss
        x=torch.rand(2,3,23,25);m=RetinexTapetum(base=8)
        c=TapetumAttention.global_features(x)
        self.assertEqual(tuple(c.shape),(2,9,1,1))
        self.assertEqual(sum(p.numel() for p in m.tapetum_net.parameters()),51587)
        learned=m(x,attention_context=c)
        torch.testing.assert_close(learned['tapetum_attention'],torch.full_like(x,.8))
        ones=m(x,attention_context=c,attention_mode='ones')
        torch.testing.assert_close(ones['illumination_t'],ones['illumination_low']+ones['lambda_map'])
        torch.testing.assert_close(ones['spatial_strength'],learned['spatial_strength'])
        loss=attention_target_loss(learned,torch.rand_like(x))
        self.assertTrue(torch.isfinite(loss))
        import workflow as w
        self.assertIn('attention_target',w.WEIGHTS['RGBTapetum'])
    def test_wiener_attention_channel_and_crop_alignment(self):
        from model import TapetumAttention
        from joint_losses import rgb_tapetum_auxiliary
        full=torch.rand(2,3,35,41)
        crop=full[:,:,5:28,7:32].contiguous()
        target=torch.rand_like(crop)
        m=RetinexTapetum(base=8,attention_high_frequency=True)
        context=TapetumAttention.global_features(full)
        seen=[]
        hook=m.tapetum_net.net[0].register_forward_pre_hook(lambda _,args:seen.append(args[0].detach().clone()))
        try:
            out=m(crop,target,attention_context=context)
            rgb_tapetum_auxiliary(out,crop,target,m.tapetum_net,context)
        finally:hook.remove()
        self.assertEqual(len(seen),2)
        self.assertEqual(tuple(seen[0].shape),(2,26,23,25))
        self.assertEqual(tuple(out['frequency_high'].shape),(2,1,23,25))
        self.assertLess(float(out['frequency_high'].min()),0.)
        self.assertGreater(float(out['frequency_high'].max()),0.)
        torch.testing.assert_close(seen[0][:,25:26],out['frequency_high'],atol=0,rtol=0)
        torch.testing.assert_close(seen[0][:,16:25],context.expand(-1,-1,23,25),atol=0,rtol=0)
        torch.testing.assert_close(seen[0],seen[1],atol=0,rtol=0)
        self.assertFalse(torch.allclose(context,TapetumAttention.global_features(crop)))
        with self.assertRaisesRegex(ValueError,'aligned signed Wiener'):
            m.tapetum_net(crop,out['illumination_low'],out['reflectance_low'],out['dark_prior'],context)
        # The fresh initialized final layer is deliberately zero, so use controlled
        # nonzero weights to demonstrate sensitivity of the new channel itself.
        att=TapetumAttention(high_frequency=True)
        with torch.no_grad():
            for p in att.parameters():p.zero_()
            att.net[0].weight[0,25,1,1]=1.
            att.net[2].weight[0,0,1,1]=1.
            att.net[-1].weight[0,0,0,0]=1.
            cue=out['frequency_high']
            args=(crop,out['illumination_low'],out['reflectance_low'],out['dark_prior'],context)
            positive=att(*args,frequency_high=torch.ones_like(cue)*.1)
            negative=att(*args,frequency_high=torch.ones_like(cue)*-.1)
            self.assertTrue(torch.all(positive[:,0]>negative[:,0]))
            torch.testing.assert_close(positive[:,1:],negative[:,1:])

    def test_historical_checkpoint_protocols(self):
        self.assertTrue(w.checkpoint_attention_hf(dict(architecture=RetinexTapetum.HF26_ARCHITECTURE,loss_protocol='joint-rgb-tapetum-structure-chroma1-v2',sources=w.HF26_SOURCE)))
        for _,loss,source in w.LEGACY_INFERENCE_SOURCES:
            self.assertFalse(w.checkpoint_attention_hf(dict(architecture=RetinexTapetum.LEGACY_ARCHITECTURE,loss_protocol=loss,sources=source)))
        self.assertFalse(w.checkpoint_attention_hf(dict(architecture=RetinexTapetum.ARCHITECTURE,loss_protocol=w.LOSS_PROTOCOL,sources=w.sources())))
        with self.assertRaises(ValueError):
            w.checkpoint_attention_hf(dict(architecture=RetinexTapetum.HF26_ARCHITECTURE,loss_protocol=w.LOSS_PROTOCOL,sources=w.HF26_SOURCE))
    def test_legacy_checkpoint_explicit_only(self):
        # Historical v5 state is constructible explicitly for a historical loader,
        # but cannot silently populate the v6 default 26-channel network.
        old=RetinexTapetum(base=64,attention_high_frequency=False)
        new=RetinexTapetum(base=64,attention_high_frequency=True)
        self.assertEqual(old.ARCHITECTURE,old.LEGACY_ARCHITECTURE)
        self.assertEqual(old.tapetum_net.net[0].in_channels,25)
        self.assertEqual(sum(p.numel() for p in old.parameters()),377879)
        with self.assertRaisesRegex(RuntimeError,'size mismatch'):
            new.load_state_dict(old.state_dict(),strict=True)
        with self.assertRaisesRegex(RuntimeError,'size mismatch'):
            new.load_state_dict(old.state_dict(),strict=False)
        # Explicit v5 branch ignores the Wiener channel for T exactly as before.
        x=torch.rand(1,3,17,19)
        with torch.no_grad():
            v=old(x)
            args=(x,v['illumination_low'],v['reflectance_low'],v['dark_prior'])
            t0=old.tapetum_net(*args)
            t1=old.tapetum_net(*args,frequency_high=torch.ones_like(v['frequency_high']))
            torch.testing.assert_close(t0,t1,atol=0,rtol=0)
            torch.testing.assert_close(t0,v['tapetum_attention'],atol=0,rtol=0)

    def test_chroma_weight_exact_gradient(self):
        from joint_losses import joint_objective,WEIGHTS,LOSS_PROTOCOL
        from losses import chroma_consistency_loss
        self.assertEqual(WEIGHTS['RGB']['chroma'],1.)
        self.assertEqual(LOSS_PROTOCOL,'joint-rgb-tapetum-structure-chroma1-edge-noise-v3')
        torch.manual_seed(42);m=RetinexTapetum(base=8)
        x=torch.rand(1,3,16,16);y=torch.rand_like(x)
        out=m(x,y);param=m.tapetum_net.net[-1].weight
        loss1,_=joint_objective(out,x,y,m.tapetum_net,m.lambda_map_net)
        grad1,=torch.autograd.grad(loss1,param,retain_graph=True)
        try:
            WEIGHTS['RGB']['chroma']=.12
            loss0,_=joint_objective(out,x,y,m.tapetum_net,m.lambda_map_net)
            grad0,=torch.autograd.grad(loss0,param,retain_graph=True)
        finally:
            WEIGHTS['RGB']['chroma']=1.
        chroma=chroma_consistency_loss(out['base_enhanced'],y)
        gg,=torch.autograd.grad(chroma,param)
        torch.testing.assert_close(loss1-loss0,.88*chroma)
        torch.testing.assert_close(grad1-grad0,.88*gg,rtol=2e-3,atol=2e-7)
        self.assertTrue(gg.abs().sum()>0)

    def test_rgb_tapetum_auxiliary_gradient_isolation(self):
        from joint_losses import rgb_tapetum_auxiliary,WEIGHTS
        from model import TapetumAttention
        torch.manual_seed(42)
        m=RetinexTapetum(base=8)
        x=torch.rand(2,3,23,25,requires_grad=True);y=torch.rand_like(x,requires_grad=True)
        c=TapetumAttention.global_features(x)
        o=m(x,y,attention_context=c)
        terms=rgb_tapetum_auxiliary(o,x,y,m.tapetum_net,c)
        self.assertEqual(set(terms),set(WEIGHTS['RGBTapetum']))
        aux=sum(WEIGHTS['RGBTapetum'][k]*v for k,v in terms.items())
        aux.backward()
        for name in ('decom_net','lambda_map_net','refine_net'):
            self.assertTrue(all(p.grad is None for p in getattr(m,name).parameters()),name)
        self.assertIsNone(x.grad);self.assertIsNone(y.grad)
        grads=[p.grad for p in m.tapetum_net.parameters()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum()>0 for g in grads))
    def test_feasible_oracle_and_signed_texture(self):
        from joint_losses import attention_target_loss,multiscale_signed_gradient_loss,srgb_to_lab,lab_chroma_loss
        # Four spatial elements: feasible target 0.25, out of range target,
        # negative target, zero slope. Only the first receives supervision.
        r=torch.full((1,3,1,4),.8,requires_grad=True);l=torch.full_like(r,.4,requires_grad=True)
        lam=torch.tensor([.4,.4,.4,0.]).reshape(1,1,1,4).requires_grad_()
        t=torch.full_like(r,.5,requires_grad=True)
        normal=torch.tensor([.4,1.,.1,.32]).reshape(1,1,1,4).expand_as(r)
        out=dict(reflectance_low=r,illumination_low=l,lambda_map=lam,tapetum_attention=t)
        loss=attention_target_loss(out,normal);self.assertAlmostEqual(float(loss),.0625,places=6);loss.backward()
        self.assertTrue(torch.all(t.grad[:,:,:,0]>0))
        self.assertEqual(float(t.grad[:,:,:,1:].abs().sum()),0.)
        self.assertIsNone(r.grad);self.assertIsNone(l.grad);self.assertIsNone(lam.grad)
        z=torch.zeros_like(lam);new_t=torch.full_like(t,.3,requires_grad=True)
        out.update(lambda_map=z,tapetum_attention=new_t)
        zero=attention_target_loss(out,normal);zero.backward();self.assertEqual(float(zero),0.);self.assertEqual(float(new_t.grad.abs().sum()),0.)
        x=torch.rand(1,3,16,16,requires_grad=True)
        self.assertEqual(float(multiscale_signed_gradient_loss(x,x)),0.)
        flipped=1-x.detach()
        g=multiscale_signed_gradient_loss(x,flipped)
        self.assertGreater(float(g),0.)
        c=lab_chroma_loss(x,flipped);self.assertGreater(float(c),0.)
        (g+c).backward();self.assertTrue(torch.isfinite(x.grad).all())
        lab=srgb_to_lab(torch.zeros(1,3,2,2))
        self.assertLess(float(lab.abs().max()),1e-5)

    def test_signed_spatial_endpoints(self):
        from model import LambdaMap
        class Constant(torch.nn.Module):
            def __init__(self, h):
                super().__init__()
                self.h = h
            def forward(self, x):
                return torch.full_like(x[:, :1], self.h)
        l=torch.tensor([0., .114, .486, .996, 1.]).view(1,1,1,-1).expand(1,3,1,-1)
        d=(1-l[:, :1])
        layer=LambdaMap()
        for h in (-1., -.5, 0., .5, 1.):
            layer.net=Constant(h)
            spatial,strength,budget=layer(l,d,l,return_maps=True)
            expected=h*l.amin(1,keepdim=True) if h<0 else h*(1-l.amax(1,keepdim=True))
            torch.testing.assert_close(spatial,expected)
            for t in (0., .5, 1.):
                lt=l+spatial*t
                self.assertTrue(torch.all((lt>=-1e-7)&(lt<=1+1e-7)))
                if t==1 and h==-1:torch.testing.assert_close(lt,torch.zeros_like(l))
                if t==1 and h==1:torch.testing.assert_close(lt,torch.ones_like(l))
    def test_shared_budget_unequal_rgb(self):
        from model import LambdaMap
        class Signed(torch.nn.Module):
            def forward(self,x):
                return x[:, :1]*0 + torch.tensor([-1.,1.]).view(1,1,1,2)
        L=torch.tensor([.1,.8,.4,.6,.7,.2]).view(1,3,1,2)
        layer=LambdaMap();layer.net=Signed()
        lam,h,headroom=layer(L,1-L.mean(1,keepdim=True),L,True)
        torch.testing.assert_close(lam,torch.tensor([-.1,.2]).view(1,1,1,2))
        self.assertTrue(torch.all((L+lam>=-1e-7)&(L+lam<=1+1e-7)))
        self.assertEqual(lam.shape,(1,1,1,2))

    def test_rich_h_features(self):
        from model import LambdaMap
        L=torch.full((1,3,17,19),.02,requires_grad=True)
        low=torch.rand_like(L)
        features=LambdaMap.features(L,1-L.mean(1,keepdim=True),low)
        self.assertEqual(features.shape,(1,12,17,19))
        self.assertTrue(features.isfinite().all())
        self.assertGreater(float(features[:,9:10].std()),0)
        features.sum().backward()
        self.assertTrue(L.grad.isfinite().all())
    def test_direct_spatial_target(self):
        from model import LambdaMap
        from joint_losses import spatial_target_loss
        layer=LambdaMap()
        self.assertEqual(layer.net[0].in_channels,12)
        self.assertEqual(layer.net[0].out_channels,64)
        self.assertEqual(layer.net[4].dilation,(4,4))
        self.assertEqual(layer.net[2].dilation,(2,2))
        self.assertEqual(layer.net[-2].out_channels,1)
        r=torch.full((1,3,2,3),.8)
        l=torch.full_like(r,.4)
        t=torch.full_like(r,.75)
        h=torch.tensor([[-.6,.0,.5],[-.2,.7,1.]]).view(1,1,2,3)
        normal=r*(l+h*torch.where(h<0,l.amin(1,keepdim=True),1-l.amax(1,keepdim=True))*t)
        h=h.clone().requires_grad_()
        out=dict(reflectance_low=r,illumination_low=l,tapetum_attention=t,spatial_strength=h)
        self.assertLess(float(spatial_target_loss(out,normal)),1e-10)
        out['spatial_strength']=torch.zeros_like(h,requires_grad=True)
        loss=spatial_target_loss(out,normal);loss.backward()
        self.assertGreater(float(out['spatial_strength'].grad.abs().sum()),0)
        self.assertIn('spatial_target',w.WEIGHTS['Spatial'])
    def test_preview_after_promotion(self):
        from colab_ui import preview_bytes
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);stage=root/'.pending-joint-example';final=root/'checkpoints'
            p=stage/'TrainingVisuals'/'epoch-0100'/'688'/'Preview-Formulas.png'
            p.parent.mkdir(parents=True);p.write_bytes(b'valid image bytes')
            args=['train','--output',str(final)]
            self.assertEqual(preview_bytes(p,args),b'valid image bytes')
            stage.rename(final)
            self.assertEqual(preview_bytes(p,args),b'valid image bytes')
            self.assertIsNone(preview_bytes(p.with_name('missing.png'),args))
    def test_hf_switch_reaches_both_consumers(self):
        from inference_controls import infer,switches
        m=RetinexTapetum(attention_high_frequency=True).eval();x=torch.rand(1,3,24,24)
        seen_t=[];seen_ref=[]
        a=m.tapetum_net.net[0].register_forward_pre_hook(lambda _,args:seen_t.append(args[0][:,25:26].detach().clone()))
        b=m.refine_net.register_forward_pre_hook(lambda _,args:seen_ref.append(args[0][:,-1:].detach().clone()))
        try:
            with torch.no_grad():
                enabled=infer(m,x,switches())
                disabled=infer(m,x,switches(wiener_high_frequency=False))
        finally:a.remove();b.remove()
        self.assertGreater(float(seen_t[0].abs().sum()),0.)
        torch.testing.assert_close(seen_t[0],seen_ref[0],atol=0,rtol=0)
        torch.testing.assert_close(seen_t[1],torch.zeros_like(seen_t[1]),atol=0,rtol=0)
        torch.testing.assert_close(seen_ref[1],torch.zeros_like(seen_ref[1]),atol=0,rtol=0)
        torch.testing.assert_close(disabled['frequency_high'],torch.zeros_like(disabled['frequency_high']))
    def test_checkpoint_archive_selection(self):
        from inference_controls import archived_checkpoint_names,archived_checkpoint,archive_result_path
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);c=p/'checkpoints';good=p/'checkpoints-backup-valid';bad=p/'checkpoints-backup-incomplete'
            for f in (c,good,bad):f.mkdir()
            (good/'complete.json').write_text('{}');(good/'best.pt').write_bytes(b'weights')
            self.assertEqual(archived_checkpoint_names(c),('checkpoints-backup-valid',))
            self.assertEqual(archived_checkpoint(c,good.name),good)
            with self.assertRaises(ValueError):archived_checkpoint(c,bad.name)
            self.assertEqual(archive_result_path(p/'results',good.name),p/'results-Checkpoint-valid')

    def test_independent_inference_networks(self):
        import itertools
        from inference_controls import infer,switches,subset_name,ablation_result_path
        torch.manual_seed(42);m=RetinexTapetum().eval()
        x=torch.rand(1,3,24,24)
        with torch.no_grad():original=m(x)
        paths=set()
        for combination in itertools.product((False,True),repeat=4):
            selected=switches(*combination)
            paths.add(ablation_result_path(Path('/tmp/results/LOL-v1'),selected))
            calls={k:0 for k in ('tapetum_net','lambda_map_net','refine_net')}
            def counter(k):
                def hook(*_):calls[k]+=1
                return hook
            hooks=[getattr(m,k).register_forward_hook(counter(k)) for k in calls]
            with torch.no_grad():o=infer(m,x,selected)
            for h in hooks:h.remove()
            self.assertEqual(tuple(calls.values()),tuple(int(v) for v in combination[:3]))
            self.assertEqual(o['lambda_map'].shape,(1,1,24,24))
            self.assertEqual(o['tapetum_attention'].shape,(1,3,24,24))
            torch.testing.assert_close(o['illumination_t'],o['illumination_low']+o['lambda_map']*o['tapetum_attention'])
            self.assertTrue(torch.all((o['illumination_t']>=-1e-7)&(o['illumination_t']<=1+1e-7)))
            if not combination[0]:torch.testing.assert_close(o['tapetum_attention'],torch.ones_like(o['tapetum_attention']))
            if not combination[1]:
                value=1 if combination[0] else 0
                torch.testing.assert_close(o['spatial_strength'],torch.full_like(o['spatial_strength'],value))
            if not combination[2]:torch.testing.assert_close(o['residual'],torch.zeros_like(o['residual']))
            if not combination[3]:torch.testing.assert_close(o['frequency_high'],torch.zeros_like(o['frequency_high']))
            if not any(combination):torch.testing.assert_close(o['enhanced'],original['reflectance_low']*original['illumination_low'],rtol=0,atol=0)
            if all(combination):
                self.assertEqual(set(o),set(original))
                for k in o:torch.testing.assert_close(o[k],original[k],rtol=0,atol=0)
        self.assertEqual(len(paths),16)
        self.assertIn(Path('/tmp/results/LOL-v1'),paths)

    def test_staged_training_frozen_base_and_metrics(self):
        import json
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);d=p/'dataset';weights=p/'staged'/'checkpoints'
            for split,n in [('Train',5),('Test',2)]:
                for typ in ('Low','Normal'):(d/split/typ).mkdir(parents=True)
                for k in range(n):
                    x=np.random.default_rng(k).integers(10,100,(24,24,3),dtype=np.uint8)
                    Image.fromarray(x).save(d/split/'Low'/f'{k}.png')
                    Image.fromarray((x.astype(float)*2).clip(0,255).astype(np.uint8)).save(d/split/'Normal'/f'{k}.png')
            w.train(d,weights,epochs=2,refinement_epochs=2,batch_size=2,crop=16,base=8,device='cpu')
            b=torch.load(weights/'base-best.pt',map_location='cpu',weights_only=True)
            f=torch.load(weights/'best.pt',map_location='cpu',weights_only=True)
            last=torch.load(weights/'last.pt',map_location='cpu',weights_only=True)
            self.assertEqual(b['phase'],'base');self.assertEqual(f['phase'],'refinement')
            self.assertEqual([i['phase'] for i in last['history']],['base','base','refinement','refinement'])
            self.assertEqual(set(last['history'][-1]['losses']),{'Refinement'})
            self.assertNotIn('Refinement',last['history'][0]['losses'])
            for key,v in b['model'].items():
                if not key.startswith('refine_net.'):
                    torch.testing.assert_close(f['model'][key],v,atol=0,rtol=0)
                    torch.testing.assert_close(last['model'][key],v,atol=0,rtol=0)
            self.assertTrue(any(not torch.equal(f['model'][k],b['model'][k]) for k in b['model'] if k.startswith('refine_net.')))
            m=RetinexTapetum(base=8);m.load_state_dict(f['model'])
            inp=torch.rand(1,3,24,24)
            with patch.object(m.refine_net,'forward',side_effect=AssertionError('Refiner must not execute')):
                o=m(inp,refinement_enabled=False)
            torch.testing.assert_close(o['base_enhanced'],o['enhanced'],atol=0,rtol=0)
            w.test(d,weights,p/'results',True,['psnr','ssim'],png=False,device='cpu')
            w.test(d,weights,p/'results',True,['psnr','ssim'],png=False,device='cpu',refinement=False)
            self.assertTrue((p/'results'/'summary.csv').exists())
            self.assertTrue((p/'results-Ablation-T1-H1-R0-W1'/'summary.csv').exists())
            self.assertFalse(w.checkpoint_attention_hf(dict(architecture=RetinexTapetum.ARCHITECTURE,loss_protocol=w.LOSS_PROTOCOL,sources=w.V7_SOURCE)))

    def test_train_test_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);d=p/'dataset'
            for split,n in [('Train',5),('Test',2)]:
                for typ in ('Low','Normal'):(d/split/typ).mkdir(parents=True)
                for k in range(n):
                    x=np.random.default_rng(k).integers(10,80,(24,24,3),dtype=np.uint8)
                    Image.fromarray(x).save(d/split/'Low'/f'{k}.png')
                    Image.fromarray((x.astype(float)*2.6).clip(0,255).astype(np.uint8)).save(d/split/'Normal'/f'{k}.png')
            weights=p/'models'/'checkpoints';results=p/'results'
            w.train(d,weights,epochs=1,batch_size=2,crop=16,base=8,png=True,device='cpu')
            self.assertTrue((weights/'complete.json').is_file());
            import json
            manifest=json.loads((weights/'complete.json').read_text());self.assertEqual(manifest['protocol']['loss_protocol'],w.LOSS_PROTOCOL);
            self.assertEqual(manifest['protocol']['architecture'],RetinexTapetum.ARCHITECTURE)
            self.assertEqual(torch.load(weights/'best.pt',map_location='cpu',weights_only=True)['model']['tapetum_net.net.0.weight'].shape[1],25)
            self.assertIn('Tapetum',manifest['history'][0]['losses']);self.assertIn('RGBTapetum',manifest['history'][0]['losses']);self.assertTrue(list(weights.rglob('Preview.png')));self.assertTrue(list(weights.rglob('Preview-Formulas.png')))
            w.test(d,weights,results,True,('psnr','ssim','visual','performance'),png=True,device='cpu')
            self.assertTrue((results/'Images'/'0'/'RGBAttentionMap.png').is_file())
            self.assertTrue((results/'summary.csv').is_file())
            self.assertEqual(np.load(results/'Images'/'0'/'SpatialStrength.npy').shape,(24,24,1))
            self.assertEqual(np.load(results/'Images'/'0'/'DarknessGatedSpatialAmplificationMap.npy').shape,(24,24,1))
            self.assertEqual(np.load(results/'Images'/'0'/'SelectedGate.npy').shape,(24,24,1))
            w.test(d,weights,p/'no_intermediates',True,('psnr',),png=False,device='cpu')
            prior_sha=w.sha(weights/'best.pt')
            import itertools,json
            from inference_controls import switches,ablation_result_path
            for flags in itertools.product((False,True),repeat=4):
                if all(flags):continue
                selected=switches(*flags)
                w.test(d,weights,results,True,('psnr','ssim','visual'),png=True,device='cpu',**selected)
                subset=ablation_result_path(results,selected)
                self.assertTrue((subset/'Images'/'0'/'RGBAttentionMap.png').is_file())
                self.assertTrue((subset/'Visuals'/'0-Formulas.png').is_file())
                self.assertEqual(json.loads((subset/'protocol.json').read_text())['inference_ablation']['selected'],selected)
                self.assertEqual(w.sha(weights/'best.pt'),prior_sha)
            self.assertNotIn('inference_ablation',json.loads((results/'protocol.json').read_text()))
            selected=switches(False,True,True,False)
            custom=p/'selected_maps'
            w.test(d,weights,custom,True,('psnr','visual'),png=True,device='cpu',maps=['WienerHighFrequency','Residual'],**selected)
            sub=ablation_result_path(custom,selected)/'Images'/'0'
            self.assertTrue((sub/'WienerHighFrequency.png').is_file())
            self.assertEqual(float(np.abs(np.load(sub/'WienerHighFrequency.npy')).sum()),0.)
            self.assertTrue((sub/'Residual.npy').is_file());self.assertFalse((sub/'Reflectance.png').exists())
            self.assertTrue((sub/'Enhanced.png').exists())
            self.assertFalse((p/'no_intermediates'/'Images'/'0'/'RGBAttentionMap.png').exists())
            self.assertTrue((p/'no_intermediates'/'Images'/'0'/'Enhanced.png').is_file())
            with self.assertRaises(FileExistsError):w.train(d,weights,epochs=1,batch_size=2,crop=16,base=8,device='cpu')
if __name__=='__main__':unittest.main()
