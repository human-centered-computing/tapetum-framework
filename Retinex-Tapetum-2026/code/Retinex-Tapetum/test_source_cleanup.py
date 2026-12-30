"""EN: CPU regression checks for separating historical and standard model code.
TR: Tarihsel ve standart model kodunu ayıran CPU regresyon kontrolleri.
"""
import ast
import itertools
import unittest
from pathlib import Path

import torch
from model import RetinexTapetum, TapetumAttention
from shared_refinement import SharedRefinement
from legacy_refinement import ColorRefinement, CNN64Refinement, ResidualBlock, ChannelGate
from inference_controls import infer, switches
from workflow import sources

HERE = Path(__file__).resolve().parent


class SourceCleanup(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_legacy_classes_are_isolated_and_hashed(self):
        names = {node.name for node in ast.parse((HERE / 'model.py').read_text()).body
                 if isinstance(node, ast.ClassDef)}
        self.assertNotIn('ResidualBlock', names)
        self.assertNotIn('ChannelGate', names)
        self.assertNotIn('ColorRefinement', names)
        self.assertNotIn('CNN64Refinement', names)
        self.assertIn('legacy_refinement.py', sources())
        self.assertTrue(any(isinstance(m, ResidualBlock) for m in ColorRefinement().modules()))
        self.assertTrue(any(isinstance(m, ChannelGate) for m in ColorRefinement().modules()))
        self.assertEqual(CNN64Refinement().net[0].in_channels, 13)

    def test_standard_head_and_attention_shapes(self):
        model = RetinexTapetum()
        model.refine_net = SharedRefinement()
        self.assertFalse(any(isinstance(m, (ResidualBlock, ChannelGate)) for m in model.modules()))
        self.assertEqual(model.tapetum_net.net[0].in_channels, 22)
        self.assertEqual(TapetumAttention(high_frequency=True).net[0].in_channels, 23)
        x = torch.rand(2, 3, 19, 21)
        out = model(x)
        self.assertEqual(out['enhanced'].shape, x.shape)
        self.assertEqual(out['spatial_strength'].shape, (2, 1, 19, 21))
        self.assertEqual(out['tapetum_attention'].shape, x.shape)
        torch.testing.assert_close(out['illumination_t'],
                                   out['illumination_low'] + out['lambda_map'] * out['tapetum_attention'])
        for flags in itertools.product((False, True), repeat=4):
            result = infer(model, x, switches(*flags))
            self.assertTrue(torch.isfinite(result['enhanced']).all())
        torch.testing.assert_close(infer(model, x, switches())['enhanced'], out['enhanced'])


if __name__ == '__main__':
    unittest.main()
