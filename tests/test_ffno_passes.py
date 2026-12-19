"""The passes of ffno_passes, run eagerly on whole tensors, are FFNO3D: values, forward-mode and reverse-mode derivatives."""
import os
import sys
import unittest

import torch
import torch.autograd.forward_ad as fwAD
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_batched_backend as fixtures
from ffno.models.ffno_model import depth_weights
from ffno.service import ffno_passes as passes


class PassesEqualForward(unittest.TestCase):
    setUp = fixtures.BatchedBackendEqualsForward.setUp
    tearDown = fixtures.BatchedBackendEqualsForward.tearDown

    def run_passes(self, x, z):
        run = passes.Eager(self.model, z[None, None], torch.ones(6, 1, 1, 1), torch.zeros(6, 1, 1, 1))
        return passes.network(run, x[None], z[None, None], depth_weights(z[None, None]), 48e3, 48e3, linear=False)[0]

    def test_values_and_derivatives(self):
        self.model.requires_grad_(False)
        self.model.checkpoint_blocks = False
        z = self.z.clone()
        z[:, 6:] *= 1.6                         # unequal spacings: the height operator's per-column quadrature
        whole = lambda x: self.model(x[None], z[None], 48e3, 48e3)[0]
        x, direction = self.x, torch.randn_like(self.x)
        relative = lambda a, b: float((a - b).norm() / b.norm())
        with torch.no_grad():
            self.assertLess(relative(self.run_passes(x, z), whole(x)), 1e-5)
        expected, expected_dot = torch.func.jvp(whole, (x,), (direction,))
        with torch.no_grad(), fwAD.dual_level():
            got_dot = fwAD.unpack_dual(self.run_passes(fwAD.make_dual(x, direction), z)).tangent
        self.assertLess(relative(got_dot, expected_dot), 1e-5)
        seed = torch.randn_like(expected)
        leaf = x.clone().requires_grad_(True)
        expected_bar, = torch.autograd.grad(whole(leaf), leaf, seed)
        got_bar, = torch.autograd.grad(self.run_passes(leaf, z), leaf, seed)
        self.assertLess(relative(got_bar, expected_bar), 1e-5)


if __name__ == "__main__":
    unittest.main()
