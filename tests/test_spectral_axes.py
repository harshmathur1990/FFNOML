"""The horizontal spectral convolution's wavenumbers on an anisotropic grid: H is the x axis (spacing dx), W the y axis
(spacing dy), in the plain model, the batched backend and the distributed path alike."""
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ffno.models.ffno_model import SpectralConv2dFull, spectral_wavenumbers
from ffno.service.batched_backend import spectral_by_frequency_rows


class SpectralAxes(unittest.TestCase):
    def test_wavenumbers_follow_the_axes(self):
        k_h, k_w = spectral_wavenumbers(8, 6, 30e3, 60e3)
        self.assertEqual(tuple(k_h.shape), (8, 4))
        self.assertAlmostEqual(float(k_h[1, 0]), 1 / (8 * 30e3), delta=1e-6 / (8 * 30e3))   # along H: dx (float32)
        self.assertAlmostEqual(float(k_w[0, 1]), 1 / (6 * 60e3), delta=1e-6 / (6 * 60e3))   # along W: dy
        self.assertTrue(torch.all(k_h[:, 1:] == k_h[:, :1]) and torch.all(k_w[1:] == k_w[:1]))

    def test_convolution_uses_dx_along_h(self):
        torch.manual_seed(5)
        spec = SpectralConv2dFull(3, 3, hidden=8, rank=2).eval()
        with torch.no_grad():
            spec.freq_u.weight.normal_()          # a nonzero low-rank part, so both MLPs see the wavenumbers
        x = torch.randn(1, 3, 2, 8, 6)
        with torch.no_grad():
            out = spec(x, 30e3, 60e3)
            # the same operator built by hand with H on dx and W on dy
            gated = x * spec.input_gate(x)
            x_ft = torch.fft.rfft2(gated, dim=(-2, -1))
            k_h = torch.fft.fftfreq(8, d=30e3)
            k_w = torch.fft.rfftfreq(6, d=60e3)
            mixed = spec.mix_spectrum(x_ft, spec.k_features(*torch.meshgrid(k_h, k_w, indexing="ij")))
            expected = spec.post(torch.fft.irfft2(mixed, s=(8, 6), dim=(-2, -1)))
            swapped = spec(x, 60e3, 30e3)
            batched = spectral_by_frequency_rows(spec, x, 30e3, 60e3, weight_bytes=4 * 3 * 3 * 4 * 2)  # 2 rows a block
        torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(batched, out, rtol=1e-5, atol=1e-6)
        self.assertGreater(float((out - swapped).abs().max()), 1e-4)   # the spacings are not interchangeable

    def test_square_grid_unchanged(self):
        # dx = dy: the wavenumbers do not depend on which spacing goes to which axis
        a = spectral_wavenumbers(8, 6, 48e3, 48e3)
        b = (torch.fft.fftfreq(8, d=48e3)[:, None].expand(8, 4), torch.fft.rfftfreq(6, d=48e3)[None, :].expand(8, 4))
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))


if __name__ == "__main__":
    unittest.main()
