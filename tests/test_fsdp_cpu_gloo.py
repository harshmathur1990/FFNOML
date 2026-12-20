"""The FFNO service on CPU ranks over gloo (FFNO_FSDP_DEVICE=cpu, ffno_fsdp_service_cpu_hosts.sh): two ranks, each holding
an x slab, give the populations, VJP and JVP of one rank holding the whole cube, also when only one rank holds a column
taller than half the height operator's reference length (the periodic length is the whole cube's). Both ways a rank
runs its slab: resident (DistributedFSDPBackend) and streamed from host memory in batches (BatchedFFNOBackend). Needs
the zaug H checkpoint (FFNOML_TEST_H_CHECKPOINT overrides its path); no GPU."""

from datetime import timedelta
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

CHECKPOINT = os.environ.get("FFNOML_TEST_H_CHECKPOINT", "")   # a trained H checkpoint; the test is skipped without it
LEVELS = tuple(f"H level {i}" for i in range(1, 7))
DX = 4.8e4
DY = 1.5 * DX   # an anisotropic grid: the split along x must keep each axis's spacing


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _atmosphere(nz=96, nx=12, ny=12, seed=0):
    """SI features (T, vx, vy, vz, log10 ne, log10 rho) and heights, top first, with column-to-column variation."""
    rng = np.random.default_rng(seed)
    z = np.linspace(2.2e6, -1.0e5, nz)
    zz = z[:, None, None] * np.ones((1, nx, ny))
    bump = 1 + 0.03 * rng.standard_normal((1, nx, ny))
    T = np.where(zz < 5e5, 6200 - 4.4e-3 * zz, 4000 + 4500 * np.tanh((zz - 5e5) / 1e6)) * bump
    v = 0.6e3 * rng.standard_normal((3, nz, nx, ny))
    log_rho = np.log10(2.6e-4) - (zz + 1e5) / 1.6e5 / np.log(10) + 0.01 * rng.standard_normal((nz, nx, ny))
    log_ne = 19.5 - (zz + 1e5) / 3.0e5 / np.log(10) + 0.01 * rng.standard_normal((nz, nx, ny))
    features = np.stack([T, v[0], v[1], v[2], log_ne, log_rho]).astype(np.float32)
    return features, zz.astype(np.float32)


class _Streamed:
    """BatchedFFNOBackend with the resident backend's calls, on the CPU, in small batches."""

    def __init__(self):
        from ffno.model_factory import create_ffno3d
        from ffno.service.batched_backend import BatchedFFNOBackend
        self.backend = BatchedFFNOBackend(CHECKPOINT, lambda Cin, Cout, device: create_ffno3d(Cin=Cin, Cout=Cout,
                                          device=device, atoms=["H"]), devices=["cpu"], chunk_depth=40, chunk_rows=5,
                                          log=lambda _: None)
        self.device = "cpu"

    def describe(self):
        return {"sharding_strategy": "replicated"}

    def predict_local(self, features, z, dx, dy):
        return self.backend.predict_si(features, z, dx, dy)

    def vjp_local(self, features, z, dx, dy, seed):
        return self.backend.vjp_si(features, z, dx, dy, seed)

    def jvp_local(self, features, z, dx, dy, direction):
        return self.backend.jvp_si(features, z, dx, dy, direction)


def _run(rank, world, port, output, tall, streamed=False, changed=False):
    import torch.distributed as dist
    from ffno.distributed_inference import partition_range
    from ffno.service.fsdp_runtime import DistributedFSDPBackend

    os.environ.update(FFNO_FSDP_DEVICE="cpu", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(world))
    torch.set_num_threads(2)
    # a collective the ranks enter in different order fails after 5 min instead of hanging the suite
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=timedelta(minutes=5))
    try:
        backend = _Streamed() if streamed else DistributedFSDPBackend(
            CHECKPOINT, "ffno.model_factory", "create_ffno3d", LEVELS, factory_kwargs={"atoms": ["H"]},
            require_multi_gpu=False)
        features, z = _atmosphere()
        if tall:
            z[0, -2:] = 25e6       # 25 Mm tops in the last x rows only (rank 1 of 2): over half of the 40 Mm length
        rng = np.random.default_rng(1)
        cotangent = rng.standard_normal(z.shape + (len(LEVELS),)).astype(np.float32)
        tangent = rng.standard_normal(features.shape).astype(np.float32) * features.std(axis=(1, 2, 3), keepdims=True)
        x0, x1 = partition_range(z.shape[1], rank, world)
        if changed:
            # a VJP the backend keeps the forward pass of, then a change in rank 0's rows only (of 2 ranks): every rank
            # must compute the forward pass again, rank 1 too (its slab depends on rank 0's through the 2D FFT)
            backend.vjp_local(features[:, :, x0:x1], z[:, x0:x1], DX, DY, cotangent[:, x0:x1])
            features = features.copy()
            features[0, :, :2] *= 1.02
        local = (features[:, :, x0:x1], z[:, x0:x1])
        populations = backend.predict_local(*local, DX, DY)
        if tall:
            np.savez(f"{output}/rank{rank}.npz", populations=populations)
            return
        vjp = backend.vjp_local(*local, DX, DY, cotangent[:, x0:x1] / populations)
        jvp = backend.jvp_local(*local, DX, DY, tangent[:, :, x0:x1])
        np.savez(f"{output}/rank{rank}.npz", populations=populations, features_bar=vjp["features"],
                 z_bar=vjp["z_scale"], jvp=jvp, x0=x0, x1=x1, device=str(backend.device),
                 sharding=backend.describe()["sharding_strategy"])
    finally:
        dist.destroy_process_group()


def _run_products(rank, world, port, output, keep):
    """A CG-like sequence at one atmosphere (JVP, JVP, VJP, VJP with fixed heights), then a change in rank 0's rows
    only and a JVP and a VJP there, with the kept linearisation on or off (keep)."""
    import torch.distributed as dist
    from ffno.distributed_inference import partition_range
    from ffno.service.fsdp_runtime import DistributedFSDPBackend

    os.environ.update(FFNO_FSDP_DEVICE="cpu", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(world),
                      FFNO_LINEARISATION=keep)
    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=timedelta(minutes=5))
    try:
        backend = DistributedFSDPBackend(CHECKPOINT, "ffno.model_factory", "create_ffno3d", LEVELS,
                                         factory_kwargs={"atoms": ["H"]}, require_multi_gpu=False)
        features, z = _atmosphere()
        rng = np.random.default_rng(2)
        x0, x1 = partition_range(z.shape[1], rank, world)
        tangents = [rng.standard_normal(features.shape).astype(np.float32) * features.std(axis=(1, 2, 3), keepdims=True)
                    for _ in range(3)]
        seeds = [rng.standard_normal(z.shape + (len(LEVELS),)).astype(np.float32) for _ in range(3)]
        moved = features.copy()
        moved[0, :, :2] *= 1.02
        out = {}
        for name, f, index in (("jvp0", features, 0), ("jvp1", features, 1), ("vjp0", features, 0),
                               ("vjp1", features, 1), ("jvp2", moved, 2), ("vjp2", moved, 2)):
            local = (f[:, :, x0:x1], z[:, x0:x1], DX, DY)
            out[name] = (backend.jvp_local(*local, tangents[index][:, :, x0:x1]) if name.startswith("jvp") else
                         backend.vjp_local(*local, seeds[index][:, x0:x1], fixed_heights=True)["features"])
        held = backend._linearisation
        out["kept"] = np.array(0 if held is None else sum(len(block) for block in held["cores"]))
        np.savez(f"{output}/rank{rank}.npz", **out)
    finally:
        dist.destroy_process_group()


def _spawn_products(world, output, keep):
    mp.start_processes(_run_products, args=(world, _free_port(), output, keep), nprocs=world, join=True,
                       start_method="spawn")
    return [dict(np.load(f"{output}/rank{rank}.npz")) for rank in range(world)]


def _spawn(world, output, tall=False, streamed=False, changed=False):
    mp.start_processes(_run, args=(world, _free_port(), output, tall, streamed, changed), nprocs=world, join=True,
                       start_method="spawn")
    parts = [dict(np.load(f"{output}/rank{rank}.npz")) for rank in range(world)]
    if tall:
        return np.concatenate([p["populations"] for p in parts], axis=1)
    whole = {key: np.concatenate([p[key] for p in parts], axis=axis)
             for key, axis in (("populations", 1), ("features_bar", 2), ("z_bar", 1), ("jvp", 1))}
    whole["device"] = {str(p["device"]) for p in parts}
    whole["sharding"] = {str(p["sharding"]) for p in parts}
    return whole


@unittest.skipUnless(os.path.exists(CHECKPOINT), "needs the zaug H checkpoint")
class CPUGlooServiceTest(unittest.TestCase):
    def test_two_cpu_ranks_match_one(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            single = _spawn(1, one)
            split = _spawn(2, two)
        self.check_split(single, split)

    def test_two_streamed_cpu_ranks_match_one(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            single = _spawn(1, one)
            split = _spawn(2, two, streamed=True)
        self.check_split(single, split)

    def test_streamed_ranks_recompute_the_kept_forward_pass_together(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            single = _spawn(1, one, changed=True)
            split = _spawn(2, two, streamed=True, changed=True)
        self.check_split(single, split)

    def test_products_at_a_kept_linearisation_equal_products_without(self):
        """Two resident ranks: the products that use the kept core outputs equal those that do not, exactly, and one
        rank's changed rows make every rank build a new linearisation."""
        with tempfile.TemporaryDirectory() as on, tempfile.TemporaryDirectory() as off:
            kept = _spawn_products(2, on, "1")
            plain = _spawn_products(2, off, "0")
        for rank, (k, p) in enumerate(zip(kept, plain)):
            self.assertEqual(int(k["kept"]), 8, rank)          # 4 blocks x (spectral, vertical)
            self.assertEqual(int(p["kept"]), 0, rank)
            for name in ("jvp0", "jvp1", "vjp0", "vjp1", "jvp2", "vjp2"):
                np.testing.assert_array_equal(k[name], p[name], err_msg=f"rank {rank} {name}")

    def check_split(self, single, split):
        self.assertEqual(single["device"] | split["device"], {"cpu"})
        self.assertEqual(split["sharding"], {"replicated"})
        self.assertTrue(np.all(single["populations"] > 0))
        np.testing.assert_allclose(np.log10(split["populations"]), np.log10(single["populations"]), rtol=0, atol=1e-4)
        for key in ("features_bar", "z_bar", "jvp"):
            scale = np.abs(single[key]).max()
            self.assertGreater(scale, 0, key)
            np.testing.assert_allclose(split[key] / scale, single[key] / scale, rtol=0, atol=1e-4, err_msg=key)

    def test_tall_column_on_one_rank(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two, \
                tempfile.TemporaryDirectory() as three:
            single = _spawn(1, one, tall=True)
            split = _spawn(2, two, tall=True)
            streamed = _spawn(2, three, tall=True, streamed=True)
        self.assertTrue(np.all(single > 0))
        np.testing.assert_allclose(np.log10(split), np.log10(single), rtol=0, atol=1e-4)
        np.testing.assert_allclose(np.log10(streamed), np.log10(single), rtol=0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
