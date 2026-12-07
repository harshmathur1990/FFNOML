"""Automatic execution must preserve the original network and its derivatives."""
import os
import sys
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_batched_backend as fixtures
from ffno.service.adaptive_backend import AdaptiveFFNOBackend
from ffno.service.fsdp_runtime import linear_populations
from ffno.models.ffno_model import FFNO3D


class AdaptiveBackend(unittest.TestCase):
    def setUp(self):
        fixtures.BatchedBackendEqualsForward.setUp(self)
        torch.set_num_threads(1)
        self.model.requires_grad_(False)
        self.model.checkpoint_blocks = False
        torch.manual_seed(9)
        self.features = torch.randn(6, 12, 4, 3)
        self.features[0] = 5500 + 100 * self.features[0]
        self.features[1:4] *= 200
        self.features[4] = 16 + .1 * self.features[4]
        self.features[5] = -7 + .1 * self.features[5]
        self.heights = self.z[:12, :4, :3].clone() * 1e6
        self.heights[:, 2:] *= 6  # all chunks must use the same tall-column period
        self.direction = torch.randn_like(self.features)
        self.direction[0] *= 100
        self.direction[1:4] *= 200
        self.direction[4:] *= .01

    tearDown = fixtures.BatchedBackendEqualsForward.tearDown

    def backend(self, **kwargs):
        return AdaptiveFFNOBackend(self.path, lambda **_: FFNO3D(**fixtures.CONFIG),
                                   devices=os.environ.get('FFNO_TEST_ADAPTIVE_DEVICES', 'cpu').split(','), log=lambda _: None, **kwargs)

    def whole(self, x, z):
        inputs = torch.cat((x[0:1].log10(), x[1:4] / 1000, x[4:6]), 0)
        return linear_populations(self.model(inputs[None], z[None] / 1e6, 48000., 48000.)[0]).permute(1, 2, 3, 0)

    def relative(self, actual, expected, tolerance):
        a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        self.assertTrue(np.isfinite(a).all())
        self.assertLess(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-30), tolerance)

    def test_full_auto_and_stream_match_original_values_and_derivatives(self):
        expected, tangent = torch.func.jvp(lambda x: self.whole(x, self.heights),
                                          (self.features,), (self.direction,))
        seed = torch.randn_like(expected) / expected.detach().clamp_min(1e-30)
        x = self.features.detach().requires_grad_(True)
        z = self.heights.detach().requires_grad_(True)
        xb, zb = torch.autograd.grad(self.whole(x, z), (x, z), seed)
        expected_paths = [('full', {}), ('auto', {'memory_budget_bytes': 10**12}),
                          ('auto', {'memory_budget_bytes': 0}),
                          ('stream', {'chunk_depth': 3, 'chunk_rows': 2})]
        for mode, options in expected_paths:
            with self.subTest(mode=mode, options=options):
                b = self.backend(mode=mode, **options)
                args = (self.features.numpy(), self.heights.numpy(), 48000., 48000.)
                actual = b.predict_si(*args)
                got_dot = b.jvp_si(*args, self.direction.numpy())
                got_bars = b.vjp_si(*args, seed.numpy())
                self.relative(actual, expected.detach().numpy(), 2e-4)
                self.relative(got_dot, tangent.detach().numpy(), 3e-4)
                self.relative(got_bars['features'], xb.numpy(), 4e-4)
                self.relative(got_bars['z_scale'], zb.numpy(), 5e-4)
                left = float(np.sum(got_dot.astype('float64') * seed.numpy()))
                right = float(np.sum(self.direction.numpy().astype('float64') * got_bars['features']))
                self.assertLess(abs(left-right)/max(abs(left), abs(right), 1e-20), 5e-4)
                path = 'stream' if mode == 'stream' or options.get('memory_budget_bytes') == 0 else 'full'
                self.assertEqual(b.last_execution['path'], path)

    def test_shared_row_subsets_preserve_height_vjp(self):
        z = torch.linspace(14., -1., 12)[:,None,None].repeat(1,4,3)*1e6
        z[:,2:] *= 1.7
        full = self.backend(mode='full')
        stream = self.backend(mode='stream', chunk_depth=3, chunk_rows=2)
        args = (self.features.numpy(), z.numpy(), 48000., 48000.)
        prediction = full.predict_si(*args)
        seed = np.random.default_rng(19).standard_normal(prediction.shape).astype(np.float32)/np.maximum(prediction,1e-30)
        reference = full.vjp_si(*args,seed)
        actual = stream.vjp_si(*args,seed)
        self.relative(actual['features'],reference['features'],4e-4)
        self.relative(actual['z_scale'],reference['z_scale'],5e-4)

    def test_fixed_heights_vjp_full_and_stream(self):
        z = torch.linspace(14., -1., 12)[:,None,None].repeat(1,4,3)*1e6
        full = self.backend(mode='full')
        stream = self.backend(mode='stream', chunk_depth=3, chunk_rows=2)
        args = (self.features.numpy(), z.numpy(), 48000., 48000.)
        prediction = full.predict_si(*args)
        seed = np.random.default_rng(23).standard_normal(prediction.shape).astype(np.float32)/np.maximum(prediction,1e-30)
        reference = full.vjp_si(*args,seed)
        for backend in (full, stream):
            fixed = backend.vjp_si(*args,seed,fixed_heights=True)
            self.relative(fixed['features'],reference['features'],4e-4)
            self.assertTrue(np.all(fixed['z_scale']==0))

    def test_shared_grid_height_derivative_matches_independent_column_perturbations(self):
        layer = self.model.blocks[0].vertical.double()
        torch.manual_seed(17)
        x = torch.randn(1,fixtures.CONFIG['width'],12,4,3,dtype=torch.float64)
        base = 14-15*torch.linspace(0,1,12,dtype=torch.float64)**1.2
        z = base[None,:,None,None].repeat(1,1,4,3).requires_grad_(True)
        seed = torch.randn_like(x)
        direction = torch.randn_like(z);direction[:,:,:,0]=0
        value = layer(x,z)
        gradient = torch.autograd.grad(value,z,seed)[0]
        h=1e-5
        with torch.no_grad():
            finite = ((layer(x,z+h*direction)-layer(x,z-h*direction))*seed).sum()/(2*h)
        pairing = (gradient*direction).sum()
        relative = abs(float(pairing-finite))/max(abs(float(pairing)),abs(float(finite)),1e-20)
        self.assertLess(relative,2e-5)
        _,tangent = torch.func.jvp(lambda heights:layer(x,heights),(z.detach(),),(direction,))
        self.assertLess(abs(float((tangent*seed).sum()-finite))/max(abs(float(finite)),1e-20),2e-5)

    def test_auto_tries_actual_graph_when_upper_estimate_is_conservative(self):
        b = self.backend(memory_budget_bytes=10**9)
        with mock.patch.object(b, '_estimated_full_bytes', return_value=10**15):
            b.predict_si(self.features.numpy(), self.heights.numpy(), 48000., 48000.)
        self.assertEqual(b.last_execution['path'], 'full')

    def test_oom_falls_back_and_remembers_failure_per_operation(self):
        b = self.backend(memory_budget_bytes=10**12)
        args = (self.features.numpy(), self.heights.numpy(), 48000., 48000.)
        expected = self.whole(self.features, self.heights).detach().numpy()
        with mock.patch.object(b, '_run_full', side_effect=torch.cuda.OutOfMemoryError('test OOM')) as full:
            # Each device gets one full-graph attempt before its failure is cached.
            for _ in range(len(b.devices) + 1):
                self.relative(b.predict_si(*args), expected, 2e-4)
            self.assertEqual(full.call_count, len(b.devices))
            b.jvp_si(*args, self.direction.numpy())
            self.assertEqual(full.call_count, len(b.devices) + 1)
        self.assertEqual(b.last_execution['path'], 'stream')

    def test_streaming_learns_per_operation_device_limit(self):
        b = self.backend(mode='stream')
        b.pool.context = ('JVP', (12, 4, 3), 1.)
        output = np.zeros(12)
        failures = []
        def operation(_, device, a, end):
            if end-a > 3:
                failures.append((a, end))
                raise torch.cuda.OutOfMemoryError('test batch capacity')
            output[a:end] = np.arange(a, end) + 1
        b.pool.run(12, 12, operation)
        np.testing.assert_equal(output, np.arange(12)+1)
        count = len(failures)
        self.assertGreater(count, 0)
        output[:] = 0
        b.pool.run(12, 12, operation)
        np.testing.assert_equal(output, np.arange(12)+1)
        self.assertEqual(len(failures), count)
        b.pool.context = ('VJP', (12, 4, 3), 1.)
        b.pool.run(12, 12, operation)
        self.assertGreater(len(failures), count)

    def test_non_memory_errors_are_not_hidden_by_fallback(self):
        b = self.backend(memory_budget_bytes=10**12)
        with mock.patch.object(b, '_run_full', side_effect=RuntimeError('invalid physics')):
            with self.assertRaisesRegex(RuntimeError, 'invalid physics'):
                b.predict_si(self.features.numpy(), self.heights.numpy(), 48000., 48000.)

    def test_full_mode_never_silently_batches(self):
        b = self.backend(mode='full')
        with mock.patch.object(b, '_run_full', side_effect=torch.cuda.OutOfMemoryError('forced')):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                b.predict_si(self.features.numpy(), self.heights.numpy(), 48000., 48000.)

    def test_invalid_requests_fail_before_memory_selection(self):
        b = self.backend()
        x, z = self.features.numpy().copy(), self.heights.numpy()
        x[0, 0, 0, 0] = -1
        with self.assertRaises(ValueError):
            b.predict_si(x, z, 48000., 48000.)
        with self.assertRaises(ValueError):
            b.jvp_si(self.features.numpy(), z, 48000., 48000., np.zeros((1,)))
        for options in ({'mode': 'wrong'}, {'memory_fraction': 0}, {'chunk_depth': 0},
                        {'memory_budget_bytes': -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.backend(**options)

    def test_inputs_are_unchanged_and_taller_requests_get_new_memory_profiles(self):
        b = self.backend(mode='full')
        x, z = self.features.numpy().copy(), self.heights.numpy().copy()
        xc, zc = x.copy(), z.copy()
        b.predict_si(x, z, 48000., 48000.)
        self.assertTrue(np.array_equal(x, xc))
        self.assertTrue(np.array_equal(z, zc))
        estimates = [b._estimated_full_bytes(z, mode) for mode in ('PREDICT', 'JVP', 'VJP')]
        self.assertLess(estimates[0], estimates[1])
        self.assertLess(estimates[1], estimates[2])
        self.assertNotEqual(b._geometry_key(z, 'PREDICT'), b._geometry_key(10*z, 'PREDICT'))


if __name__ == '__main__':
    unittest.main()
