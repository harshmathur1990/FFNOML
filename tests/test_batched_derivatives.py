"""Streamed derivative actions must match full-network AD, independent of batching."""
import os
import sys
import unittest
import tempfile

import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_batched_backend as fixtures
CONFIG = fixtures.CONFIG
from ffno_batched_backend import BatchedFFNOBackend
from ffno_fsdp_runtime import linear_populations
from models.ffno_model import FFNO3D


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

    def test_oom_subdivision_preserves_both_derivative_actions(self):
        from ffno_batched_derivatives import _Stream, _Value
        backend = BatchedFFNOBackend(self.path,lambda **_:FFNO3D(**CONFIG),devices=['cpu'],
                                    chunk_depth=7,chunk_rows=3,log=lambda _:None)
        def constrained(_,x):
            if x.shape[2]>2:
                raise torch.cuda.OutOfMemoryError('simulated batch memory limit')
            return x.square()
        values=torch.randn(2,7,3,2);direction=torch.randn_like(values)
        tangent=_Stream(backend,'jvp').local(constrained,_Value(values,direction))
        torch.testing.assert_close(tangent.dot,2*values*direction)
        stream=_Stream(backend,'vjp');x=_Value(values);y=stream.local(constrained,x)
        bar,=stream.backward(y,torch.ones_like(values),(x,))
        torch.testing.assert_close(bar,2*values)
        self.assertGreater(backend.pool.splits,0)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
