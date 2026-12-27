"""Structural, gradient and full-reference numerical equivalence checks."""
import unittest
import torch
from model import JointAblation, VARIANTS, SWITCHES, variant_from_switches
from joint_reference import RetinexTapetum
from objective import objective, variant_weights
from joint_losses import joint_objective

class TestAblation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.low=torch.rand(2,3,17,19)*.45
        self.normal=(self.low*2).clamp(0,1)

    def test_active_modules_and_gradients(self):
        expected={k:{'decom_net'}|{n for active,n in zip(v,('tapetum_net','lambda_map_net','refine_net','relight_net')) if active} for k,v in SWITCHES.items()}
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                torch.manual_seed(42)
                m=JointAblation(variant)
                self.assertEqual(set(dict(m.named_children())),expected[variant])
                out=m(self.low,self.normal)
                self.assertEqual(out['enhanced'].shape,self.low.shape)
                loss,groups=objective(out,self.low,self.normal,variant)
                self.assertEqual(set(groups),set(variant_weights(variant)))
                loss.backward()
                for name,module in m.named_children():
                    gradients=[p.grad for p in module.parameters()]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients),name)
                    self.assertTrue(any(g.abs().sum()>0 for g in gradients),name)
                rgb,spatial,refinement,relight=SWITCHES[variant]
                if not refinement:self.assertTrue(torch.equal(out['raw_enhanced'],out['base_enhanced']))
                if not relight:
                    self.assertTrue((out['illumination_t']>=out['illumination_low']).all())
                    self.assertTrue((out['illumination_t']<=1+1e-7).all())
                if rgb and not spatial:
                    torch.testing.assert_close(out['illumination_t'],(out['illumination_low']+out['tapetum_attention']).clamp(0,1))
                if not any((rgb,spatial,relight)):self.assertTrue(torch.equal(out['illumination_t'],out['illumination_low']))

    def test_combined_is_exact_full_reference_before_refinement(self):
        torch.manual_seed(42)
        full=RetinexTapetum(base=64)
        torch.manual_seed(42)
        ab=JointAblation('rgb-spatial',base=64)
        full.eval();ab.eval()
        with torch.no_grad():
            a,b=full(self.low),ab(self.low)
            for key in ('reflectance_low','illumination_low','tapetum_attention','lambda_map','illumination_t','base_enhanced'):
                torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)

    def test_full_parity(self):
        torch.manual_seed(42)
        full=RetinexTapetum(base=64)
        torch.manual_seed(42)
        ab=JointAblation('rgb-spatial-refinement',base=64)
        a,b=full(self.low,self.normal),ab(self.low,self.normal)
        self.assertEqual(set(a),set(b))
        for key in a:
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        loss_a,groups_a=joint_objective(a,self.low,self.normal)
        loss_b,groups_b=objective(b,self.low,self.normal,'rgb-spatial-refinement')
        torch.testing.assert_close(loss_a,loss_b,rtol=0,atol=0)
        self.assertEqual(groups_a,groups_b)
        loss_a.backward();loss_b.backward()
        for (na,pa),(nb,pb) in zip(full.named_parameters(),ab.named_parameters()):
            self.assertEqual(na,nb)
            torch.testing.assert_close(pa.grad,pb.grad,rtol=0,atol=0)

    def test_high_frequency_switch(self):
        for variant in VARIANTS:
            torch.manual_seed(42);on=JointAblation(variant,high_frequency=True)
            torch.manual_seed(42);off=JointAblation(variant,high_frequency=False)
            with torch.no_grad():
                a,b=on(self.low),off(self.low)
            for key in ('reflectance_low','illumination_low','dark_prior','base_enhanced'):
                torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            self.assertEqual(sum(p.numel() for p in on.parameters()),sum(p.numel() for p in off.parameters()))
            if SWITCHES[variant][2]:
                self.assertTrue(torch.equal(b['frequency_high'],torch.zeros_like(b['frequency_high'])))
                self.assertTrue(a['frequency_high'].abs().sum()>0)
                for key in ('clean_reflectance','clean_illumination'):
                    torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            else:
                self.assertNotIn('frequency_high',a)
                torch.testing.assert_close(a['enhanced'],b['enhanced'],rtol=0,atol=0)

    def test_darkness_gate_switch(self):
        for variant in VARIANTS:
            torch.manual_seed(42);on=JointAblation(variant,darkness_gate=True)
            torch.manual_seed(42);off=JointAblation(variant,darkness_gate=False)
            with torch.no_grad():
                a,b=on(self.low),off(self.low)
            for key in ('reflectance_low','illumination_low','dark_prior'):
                torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            self.assertEqual(sum(p.numel() for p in on.parameters()),sum(p.numel() for p in off.parameters()))
            if SWITCHES[variant][1]:
                torch.testing.assert_close(a['lambda_map'],b['lambda_map']*(1-a['illumination_low']),rtol=0,atol=0)
                if SWITCHES[variant][0]:
                    torch.testing.assert_close(a['tapetum_attention'],b['tapetum_attention'],rtol=0,atol=0)
            else:
                torch.testing.assert_close(a['enhanced'],b['enhanced'],rtol=0,atol=0)

    def test_switch_mapping_and_guard(self):
        for k,v in SWITCHES.items():self.assertEqual(k,variant_from_switches(*v))
        for flags in [(True,False,True,True),(False,False,False,True),(1,False,True,False)]:
            with self.assertRaises(ValueError):variant_from_switches(*flags)

    def test_decomposition_initialization_is_shared(self):
        models=[]
        for variant in VARIANTS:
            torch.manual_seed(42);models.append(JointAblation(variant))
        for m in models[1:]:
            for p,q in zip(m.decom_net.parameters(),models[0].decom_net.parameters()):
                torch.testing.assert_close(p,q,rtol=0,atol=0)

if __name__=='__main__':
    unittest.main()
