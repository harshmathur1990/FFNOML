"""The passes of ffno_passes, run eagerly on whole tensors, are FFNO3D: values, forward-mode and reverse-mode derivatives,
and every output level (the small ones too) within float32 of FFNO3D in float64, whose GroupNorm takes two passes."""
import contextlib
import copy
import os
import sys
import unittest
from unittest import mock

import torch
import torch.autograd.forward_ad as fwAD
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_batched_backend as fixtures
import ffno.models.ffno_model as ffno_model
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

    def test_split_dual_products(self):
        # the JVP with each product applied to primal and tangent separately equals PyTorch's own rule, with two
        # convolutions and matrix products per layer instead of its three
        from torch.profiler import profile, ProfilerActivity
        self.model.requires_grad_(False)
        z = self.z.clone()
        z[:, 6:] *= 1.6
        x, direction = self.x, torch.randn_like(self.x)

        def jvp(split):
            with torch.no_grad(), fwAD.dual_level(), (passes.split_dual_products() if split else contextlib.nullcontext()):
                with profile(activities=[ProfilerActivity.CPU]) as prof:
                    y, t = fwAD.unpack_dual(self.run_passes(fwAD.make_dual(x, direction), z))
            calls = {e.key: e.count for e in prof.key_averages()}
            return y, t, sum(calls.get(k, 0) for k in ('aten::convolution', 'aten::mm', 'aten::bmm'))
        y0, t0, products0 = jvp(False)
        y1, t1, products1 = jvp(True)
        torch.testing.assert_close(y1, y0, rtol=1e-6, atol=0)
        torch.testing.assert_close(t1, t0, rtol=1e-5, atol=1e-6 * float(t0.abs().max()))
        self.assertLess(products1, 0.7 * products0)          # 2/3, plus the few products without a tangent

    def test_every_level_against_float64(self):
        self.model.requires_grad_(False)
        self.model.checkpoint_blocks = False
        double = copy.deepcopy(self.model).double()
        float32_mlp = ffno_model.float32_mlp

        def in_weight_dtype(mlp, x):        # the wavenumber features are float32: run the double model's MLPs in double
            layers = mlp if isinstance(mlp, torch.nn.Sequential) else (mlp,)
            weight = next(layer.weight for layer in layers if isinstance(layer, torch.nn.Linear))
            return float32_mlp(mlp, x.to(torch.promote_types(x.dtype, weight.dtype)))
        z = self.z.clone()
        z[:, 6:] *= 1.6
        x, direction = self.x, torch.randn_like(self.x)
        with mock.patch.object(ffno_model, "float32_mlp", in_weight_dtype):
            expected, expected_dot = torch.func.jvp(lambda a: double(a[None], z[None].double(), 48e3, 48e3)[0],
                                                    (x.double(),), (direction.double(),))
        with torch.no_grad(), fwAD.dual_level():
            got, got_dot = fwAD.unpack_dual(self.run_passes(fwAD.make_dual(x, direction), z))
        for level in range(expected.shape[0]):
            for name, a, b in (("value", got, expected), ("JVP", got_dot, expected_dot)):
                error = float((a[level].double() - b[level]).norm() / b[level].norm())
                self.assertLess(error, 2e-5, f"{name} of level {level}")


if __name__ == "__main__":
    unittest.main()
