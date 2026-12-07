"""The FSDP VJP with fixed heights (the population mesh discards the height cotangent): on columns that share their
heights it returns the same feature cotangent as the full VJP, zeros for the heights, and needs less GPU memory,
because the height operator keeps one shared quadrature instead of per-column Fourier weights. Needs CUDA and the
zaug H checkpoint (FFNOML_TEST_H_CHECKPOINT overrides its path)."""

import os
from pathlib import Path
import socket
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

CHECKPOINT = os.environ.get(
    "FFNOML_TEST_H_CHECKPOINT",
    "/mn/stornext/d9/data/harshm/data/ffnoml/models/zaug/H/3D_sim_train_H.pt",
)
LEVELS = tuple(f"H level {i}" for i in range(1, 7))


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _mesh_atmosphere(nz=160, nx=16, ny=16, seed=0):
    """SI features (T, vx, vy, vz, log10 ne, log10 rho) on one height grid shared by every column, top first."""
    rng = np.random.default_rng(seed)
    z = np.linspace(2.2e6, -1.0e5, nz)
    zz = z[:, None, None] * np.ones((1, nx, ny))
    bump = 1 + 0.03 * rng.standard_normal((1, nx, ny))
    T = np.where(zz < 5e5, 6200 - 4.4e-3 * zz, 4000 + 4500 * np.tanh((zz - 5e5) / 1e6)) * bump
    v = 2e3 * rng.standard_normal((3, nz, nx, ny)) * 0.3
    log_rho = np.log10(2.6e-4) - (zz + 1e5) / 1.6e5 / np.log(10) + 0.01 * rng.standard_normal((nz, nx, ny))
    log_ne = 19.5 - (zz + 1e5) / 3.0e5 / np.log(10) + 0.01 * rng.standard_normal((nz, nx, ny))
    features = np.stack([T, v[0], v[1], v[2], log_ne, log_rho]).astype(np.float32)
    return features, zz.astype(np.float32)


@unittest.skipUnless(torch.cuda.is_available() and os.path.exists(CHECKPOINT), "needs CUDA and the zaug H checkpoint")
class FixedHeightsVJPTest(unittest.TestCase):
    def test_fixed_heights_vjp_matches_and_saves_memory(self):
        import torch.distributed as dist
        from ffno.service.fsdp_runtime import DistributedFSDPBackend

        os.environ.setdefault("LOCAL_RANK", "0")
        torch.cuda.set_device(0)
        # NCCL (RCCL on ROCm), as the service: gloo's collectives on GPU tensors hang on eagle9's MI100s (ROCm 6.4)
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{_free_port()}", rank=0, world_size=1)
        try:
            backend = DistributedFSDPBackend(CHECKPOINT, "ffno.model_factory", "create_ffno3d", LEVELS,
                                             factory_kwargs={"atoms": ["H"]}, require_multi_gpu=False)
            features, z = _mesh_atmosphere()
            cotangent = np.random.default_rng(1).standard_normal(z.shape + (len(LEVELS),)).astype(np.float32)
            cotangent /= backend.predict_local(features, z, 4.8e4, 4.8e4)      # d/dn of an objective in ln n

            def run(fixed):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(backend.device)
                result = backend.vjp_local(features, z, 4.8e4, 4.8e4, cotangent, fixed_heights=fixed)
                return result, torch.cuda.max_memory_allocated(backend.device)

            full, full_peak = run(False)
            fixed, fixed_peak = run(True)
            scale = np.abs(full["features"]).max(axis=(1, 2, 3), keepdims=True)
            np.testing.assert_allclose(fixed["features"] / scale, full["features"] / scale, rtol=0, atol=1e-5)
            self.assertTrue(np.all(fixed["z_scale"] == 0))
            self.assertTrue(np.any(full["z_scale"] != 0))
            print(f"peak GPU memory: full VJP {full_peak / 2**30:.2f} GiB, fixed heights {fixed_peak / 2**30:.2f} GiB")
            self.assertLess(fixed_peak, 0.8 * full_peak)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
