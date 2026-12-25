"""Streamed derivative actions must match full-network AD, independent of batching."""
import os
import sys
import unittest
import tempfile
from unittest import mock

import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_batched_backend as fixtures
CONFIG = fixtures.CONFIG
from ffno.service.batched_backend import BatchedFFNOBackend
from ffno.service.fsdp_runtime import linear_populations
from ffno.models.ffno_model import FFNO3D


class StreamingDerivatives(unittest.TestCase):
    setUp = fixtures.BatchedBackendEqualsForward.setUp
    tearDown = fixtures.BatchedBackendEqualsForward.tearDown

    def test_actions_against_whole_network(self):
        # A small but spatially nonuniform physical cube; all six SI features vary.
        features = torch.randn_like(self.x)
        features[0] = 5500 + 200*features[0]
        features[1:4] *= 500
        features[4] = 16 + 0.2*features[4]
        features[5] = -7 + 0.2*features[5]
        heights = self.z*1e6
        # A taller subset selects a whole-volume Fourier period beyond the reference
        # length. Row batches must all use that same period, including derivatives.
        heights[:,6:] *= 1.6
        direction = torch.randn_like(features)
        direction[0] *= 100
        direction[1:4] *= 200
        direction[4:6] *= 0.1
        def whole(x,z):
            inputs = torch.cat((x[0:1].log10(),x[1:4]/1000,x[4:6]),0)
            return linear_populations(self.model(inputs[None],z[None]/1e6,48e3,48e3)[0]).permute(1,2,3,0)
        self.model.requires_grad_(False)
        self.model.checkpoint_blocks = False
        expected, expected_dot = torch.func.jvp(lambda x:whole(x,heights),(features,),(direction,))
        seed = torch.randn_like(expected)/expected.detach().clamp_min(1e-30)
        f,z = features.detach().requires_grad_(True),heights.detach().requires_grad_(True)
        expected_bars = torch.autograd.grad(whole(f,z),(f,z),seed)
        for depth,rows in ((5,3),(24,11)):
            with self.subTest(depth=depth,rows=rows):
                backend = BatchedFFNOBackend(self.path,lambda **_:FFNO3D(**CONFIG),
                    devices=os.environ.get('FFNO_TEST_BATCHED_DEVICES','cpu').split(','),
                    chunk_depth=depth,chunk_rows=rows,log=lambda _:None)
                actual = backend.predict_si(features.numpy(),heights.numpy(),48e3,48e3)
                got_dot = backend.jvp_si(features.numpy(),heights.numpy(),48e3,48e3,direction.numpy())
                with tempfile.TemporaryDirectory() as directory:
                    got_bars = backend.vjp_si(features.numpy(),heights.numpy(),48e3,48e3,seed.numpy(),
                                             checkpoint_directory=directory)
                    self.assertEqual(os.listdir(directory),[])
                def relative(a,b):
                    return np.linalg.norm(np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64))/max(np.linalg.norm(b),1e-30)
                self.assertLess(relative(actual,expected.detach().numpy()),2e-4)
                self.assertLess(relative(got_dot,expected_dot.detach().numpy()),3e-4)
                self.assertLess(relative(got_bars['features'],expected_bars[0].numpy()),4e-4)
                self.assertLess(relative(got_bars['z_scale'],expected_bars[1].numpy()),4e-4)
                left = np.vdot(got_dot.astype(np.float64),seed.numpy().astype(np.float64))
                right = np.vdot(direction.numpy().astype(np.float64),got_bars['features'].astype(np.float64))
                self.assertLess(abs(left-right)/max(abs(left),abs(right),1e-20),5e-4)

    def test_fixed_heights_vjp(self):
        # Population mesh: every column on the same heights; the caller discards the height cotangent.
        features = torch.randn_like(self.x)
        features[0] = 5500 + 200*features[0]
        features[1:4] *= 500
        features[4] = 16 + 0.2*features[4]
        features[5] = -7 + 0.2*features[5]
        heights = (self.z[:,:1,:1]*1e6).expand_as(self.z).contiguous()
        def whole(x):
            inputs = torch.cat((x[0:1].log10(),x[1:4]/1000,x[4:6]),0)
            return linear_populations(self.model(inputs[None],heights[None]/1e6,48e3,48e3)[0]).permute(1,2,3,0)
        self.model.requires_grad_(False)
        self.model.checkpoint_blocks = False
        f = features.detach().requires_grad_(True)
        output = whole(f)
        seed = torch.randn_like(output)/output.detach().clamp_min(1e-30)
        expected, = torch.autograd.grad(output,(f,),seed)
        for depth,rows in ((5,3),(24,11)):
            with self.subTest(depth=depth,rows=rows):
                backend = BatchedFFNOBackend(self.path,lambda **_:FFNO3D(**CONFIG),
                    devices=os.environ.get('FFNO_TEST_BATCHED_DEVICES','cpu').split(','),
                    chunk_depth=depth,chunk_rows=rows,log=lambda _:None)
                full = backend.vjp_si(features.numpy(),heights.numpy(),48e3,48e3,seed.numpy())
                fixed = backend.vjp_si(features.numpy(),heights.numpy(),48e3,48e3,seed.numpy(),fixed_heights=True)
                scale = np.linalg.norm(expected.numpy())
                self.assertLess(np.linalg.norm(fixed['features']-expected.numpy())/scale,4e-4)
                self.assertLess(np.linalg.norm(fixed['features']-full['features'])/scale,4e-4)
                self.assertTrue(np.all(fixed['z_scale']==0))

    def test_fixed_heights_jvp_uses_shared_column(self):
        # Heights carry no tangent: the vertical transform must take the shared-column quadrature, not the per-column
        # one (that needs D x M weights per column and ran out of a T4's memory for one row at 452 x 252 x 252).
        import ffno.models.ffno_model as ffno_model
        features = torch.randn_like(self.x)
        features[0] = 5500 + 200*features[0]
        features[1:4] *= 500
        features[4] = 16 + 0.2*features[4]
        features[5] = -7 + 0.2*features[5]
        heights = (self.z[:,:1,:1]*1e6).expand_as(self.z).contiguous()
        direction = torch.randn_like(features)
        direction[0] *= 100
        direction[1:4] *= 200
        direction[4:6] *= 0.1
        def whole(x):
            inputs = torch.cat((x[0:1].log10(),x[1:4]/1000,x[4:6]),0)
            return linear_populations(self.model(inputs[None],heights[None]/1e6,48e3,48e3)[0]).permute(1,2,3,0)
        self.model.requires_grad_(False)
        self.model.checkpoint_blocks = False
        _, expected = torch.func.jvp(whole,(features,),(direction,))
        backend = BatchedFFNOBackend(self.path,lambda **_:FFNO3D(**CONFIG),devices=['cpu'],chunk_depth=5,chunk_rows=3,
                                     log=lambda _:None)
        ranks = []
        original = ffno_model.height_fourier_weights
        def recording(columns,k):
            ranks.append(columns.ndim)
            return original(columns,k)
        with mock.patch.object(ffno_model,'height_fourier_weights',recording):
            got = backend.jvp_si(features.numpy(),heights.numpy(),48e3,48e3,direction.numpy())
        self.assertTrue(ranks)
        self.assertEqual(set(ranks),{1})
        scale = np.linalg.norm(expected.numpy())
        self.assertLess(np.linalg.norm(got-expected.numpy())/scale,3e-4)

    def test_vjp_reuses_forward_pass_at_identical_inputs(self):
        from ffno.service.batched_derivatives import forget_forward
        features = torch.randn_like(self.x)
        features[0] = 5500 + 200*features[0]
        features[1:4] *= 500
        features[4] = 16 + 0.2*features[4]
        features[5] = -7 + 0.2*features[5]
        heights = (self.z[:,:1,:1]*1e6).expand_as(self.z).contiguous().numpy()
        lines = []
        backend = BatchedFFNOBackend(self.path,lambda **_:FFNO3D(**CONFIG),devices=['cpu'],chunk_depth=5,chunk_rows=3,
                                     log=lines.append)
        prediction = backend.predict_si(features.numpy(),heights,48e3,48e3)
        rng = np.random.default_rng(5)
        seeds = [(rng.standard_normal(prediction.shape)/np.maximum(prediction,1e-30)).astype(np.float32) for _ in range(2)]
        with mock.patch.dict(os.environ,{'FFNO_BATCHED_VJP_CACHE':'0'}):
            reference = [backend.vjp_si(features.numpy(),heights,48e3,48e3,s,fixed_heights=True) for s in seeds]
        self.assertIsNone(getattr(backend,'_vjp_forward',None))
        lines.clear()
        cached = [backend.vjp_si(features.numpy(),heights,48e3,48e3,s,fixed_heights=True) for s in seeds]
        self.assertEqual(sum('forward pass reused' in line for line in lines),1)
        for got,want in zip(cached,reference):
            np.testing.assert_array_equal(got['features'],want['features'])
        # another atmosphere replaces the kept forward pass
        moved = features.numpy().copy(); moved[0] *= 1.01
        lines.clear()
        backend.vjp_si(moved,heights,48e3,48e3,seeds[0],fixed_heights=True)
        self.assertFalse(any('forward pass reused' in line for line in lines))
        self.assertTrue(backend._vjp_forward.matches(moved,heights,48e3,48e3))
        # a failing VJP releases it
        with self.assertRaises(ValueError):
            backend.vjp_si(moved,heights,48e3,48e3,seeds[0][...,:2])
        self.assertIsNone(backend._vjp_forward)
        forget_forward(backend)

    def test_oom_subdivision_preserves_both_derivative_actions(self):
        from ffno.service.batched_derivatives import _Stream, _Value
        backend = BatchedFFNOBackend(self.path,lambda **_:FFNO3D(**CONFIG),devices=['cpu'],
                                    chunk_depth=7,chunk_rows=3,log=lambda _:None)
        def constrained(_,x):
            if x.shape[2]>2:
                raise torch.cuda.OutOfMemoryError('simulated batch memory limit')
            return x.square()
        values=torch.randn(2,7,3,2);direction=torch.randn_like(values)
        with torch.autograd.forward_ad.dual_level() as level:
            tangent=_Stream(backend,'jvp',level).local(constrained,_Value(values,direction))
        torch.testing.assert_close(tangent.dot,2*values*direction)
        stream=_Stream(backend,'vjp');x=_Value(values);y=stream.local(constrained,x)
        bar,=stream.backward(y,torch.ones_like(values),(x,))
        torch.testing.assert_close(bar,2*values)
        self.assertGreater(backend.pool.splits,0)


@unittest.skipUnless(torch.cuda.is_available(), "device fields need a GPU")
class DeviceFields(unittest.TestCase):
    """FFNO_BATCHED_DEVICE_FIELDS=1 keeps the hidden fields in the GPU's memory: the same batches and kernels as host
    fields, so the same bits, including the kept forward pass of a later VJP and checkpoints in a directory."""
    setUp = fixtures.BatchedBackendEqualsForward.setUp
    tearDown = fixtures.BatchedBackendEqualsForward.tearDown

    def test_device_fields_match_host_fields_exactly(self):
        features = torch.randn_like(self.x)
        features[0] = 5500 + 200*features[0]
        features[1:4] *= 500
        features[4] = 16 + 0.2*features[4]
        features[5] = -7 + 0.2*features[5]
        heights = (self.z*1e6).numpy()
        direction = torch.randn_like(features).numpy()*0.01
        features = features.numpy()
        results = {}
        for flag in ('0','1'):
            with mock.patch.dict(os.environ,{'FFNO_BATCHED_DEVICE_FIELDS':flag}):
                backend = BatchedFFNOBackend(self.path,lambda **_:FFNO3D(**CONFIG),devices=['cuda:0'],
                                             chunk_depth=5,chunk_rows=3,log=lambda _:None)
            self.assertEqual(backend.field_device is not None,flag=='1')
            prediction = backend.predict_si(features,heights,48e3,48e3)
            seed = (np.random.default_rng(3).standard_normal(prediction.shape)/np.maximum(prediction,1e-30)).astype(np.float32)
            with tempfile.TemporaryDirectory() as directory:
                in_directory = backend.vjp_si(features,heights,48e3,48e3,seed,checkpoint_directory=directory)
            results[flag] = (prediction,backend.jvp_si(features,heights,48e3,48e3,direction),
                             *(backend.vjp_si(features,heights,48e3,48e3,seed)[k] for k in ('features','z_scale')),
                             backend.vjp_si(features,heights,48e3,48e3,seed,fixed_heights=True)['features'],
                             in_directory['features'])
        for name,host,device in zip(('predict','jvp','vjp features','vjp heights','vjp kept forward','vjp directory'),
                                    results['0'],results['1']):
            with self.subTest(name):
                np.testing.assert_array_equal(device,host)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
