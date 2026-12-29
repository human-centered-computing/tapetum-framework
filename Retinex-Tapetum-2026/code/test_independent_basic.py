import importlib.util,unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
def import_model(name):
 spec=importlib.util.spec_from_file_location(name,ROOT/name/'model.py');obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj
class IndependentBasicTest(unittest.TestCase):
 def test_attention_only(self):
  torch.manual_seed(42);m=import_model('Retinex-Tapetum-Basic-Attention').RetinexTapetum()
  self.assertEqual(set(dict(m.named_children())),{'decom_net','tapetum_net'})
  self.assertEqual(sum(p.numel() for p in m.parameters()),253577)
  x=torch.rand(1,3,16,16);v=m(x)
  self.assertNotIn('lambda_map',v);self.assertNotIn('residual',v)
  torch.testing.assert_close(v['illumination_t'],(v['illumination_low']+v['tapetum_attention']).clamp(0,1))
  torch.testing.assert_close(v['enhanced'],v['reflectance_low']*v['illumination_t'])
  self.assertEqual(m.tapetum_net.net[0].in_channels,22)
 def test_amplification_only(self):
  torch.manual_seed(42);m=import_model('Retinex-Tapetum-Basic-Amplification').RetinexTapetum()
  self.assertEqual(set(dict(m.named_children())),{'decom_net','lambda_map_net'})
  self.assertEqual(sum(p.numel() for p in m.parameters()),321543)
  x=torch.rand(1,3,16,16);v=m(x)
  self.assertNotIn('tapetum_attention',v);self.assertNotIn('residual',v)
  torch.testing.assert_close(v['illumination_t'],(v['illumination_low']+v['lambda_map']).clamp(0,1))
  torch.testing.assert_close(v['enhanced'],v['reflectance_low']*v['illumination_t'])
if __name__=='__main__':unittest.main()
