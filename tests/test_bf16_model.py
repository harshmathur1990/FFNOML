"""FFNO3D with bfloat16 weights and activations, as ffno_fsdp_runtime runs it for FFNO_FSDP_PRECISION=bf16: the buffers
stay float32, and heights, phases, FFTs, normalisation statistics, the frequency MLPs and the head's last layer are
computed in float32, so the output is float32 and close to the float32 model's, plain and with the distributed modules."""
import copy
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_height_operator import model_of  # noqa: E402
from ffno.distributed_inference import enable_distributed_inference  # noqa: E402


def as_bf16(model):
    """ffno_fsdp_runtime's conversion: parameters to bfloat16, floating buffers kept float32."""
    model = copy.deepcopy(model).to(torch.bfloat16)
    for module in model.modules():
        for key, buffer in module._buffers.items():
            if buffer is not None and buffer.is_floating_point():
                module._buffers[key] = buffer.float()
    return model


class BFloat16Model(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.model = model_of().float().eval()
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if ".freq_u." in name:
                    p.normal_(std=0.1)                       # the low-rank mixing, zero at initialisation
        depth, nx, ny = 24, 12, 10
        self.x = torch.randn(1, 6, depth, nx, ny)
        self.z = torch.linspace(14.0, -1.0, depth)[:, None, None].repeat(1, nx, ny)[None]

    def check(self, reference, reduced):
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in reduced.parameters()))
        self.assertTrue(all(b.dtype == torch.float32 for b in reduced.buffers() if b.is_floating_point()))
        with torch.no_grad():
            expected = reference(self.x, self.z, 48e3, 48e3)
            got = reduced(self.x, self.z, 48e3, 48e3)
        self.assertEqual(got.dtype, torch.float32)
        self.assertTrue(torch.isfinite(got).all())
        error = (got - expected).norm() / expected.norm()
        self.assertGreater(error.item(), 0.0)                # the network did run in bfloat16
        self.assertLess(error.item(), 3e-2)

    def test_plain_model(self):
        self.check(self.model, as_bf16(self.model))

    def test_distributed_modules(self):
        reference = enable_distributed_inference(copy.deepcopy(self.model))
        self.check(reference, enable_distributed_inference(as_bf16(self.model)))

    def test_float32_model_unchanged_by_the_casts(self):
        # every float32 cast is the identity for a float32 model: the distributed modules give the plain model's result
        with torch.no_grad():
            plain = self.model(self.x, self.z, 48e3, 48e3)
            distributed = enable_distributed_inference(copy.deepcopy(self.model))(self.x, self.z, 48e3, 48e3)
        self.assertEqual(plain.dtype, torch.float32)
        torch.testing.assert_close(distributed, plain, rtol=1e-5, atol=1e-5)

    def test_training_refuses_bf16(self):
        from ffno.train_utils import train
        with self.assertRaisesRegex(ValueError, "training runs in float32 only"):
            train(as_bf16(self.model), None, None, None, None, None, "unused.pt", num_epochs=1, device="cpu")


if __name__ == "__main__":
    unittest.main()
