import unittest
import torch
from refinement import Refinement


class RefinementTests(unittest.TestCase):
    def test_exact_four_channel_input_and_residual_equation(self):
        model = Refinement().eval()
        base = torch.rand(2, 3, 17, 21)
        high = torch.randn(2, 1, 17, 21) * 0.1
        seen = []
        h = model.refine_net.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach()))
        with torch.no_grad():
            out = model(base, high)
        h.remove()
        self.assertEqual(tuple(seen[0].shape), (2, 4, 17, 21))
        self.assertTrue(torch.equal(seen[0], torch.cat([base, high], dim=1)))
        self.assertEqual(out["residual"].shape, base.shape)
        self.assertLessEqual(out["residual"].abs().max().item(), 0.080001)
        self.assertTrue(torch.equal(out["refined"], (base + out["residual"]).clamp(0, 1)))

    def test_only_refinement_parameters_update(self):
        model = Refinement()
        base = torch.rand(1, 3, 12, 13)
        high = torch.randn(1, 1, 12, 13) * 0.1
        target = torch.rand_like(base)
        loss = (model(base, high)["refined"] - target).abs().mean()
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        self.assertTrue(all(n.startswith("refine_net.") for n, _ in model.named_parameters()))

    def test_rejects_three_channel_high_frequency(self):
        with self.assertRaises(ValueError):
            Refinement()(torch.rand(1, 3, 8, 8), torch.rand(1, 3, 8, 8))


if __name__ == "__main__":
    unittest.main()
