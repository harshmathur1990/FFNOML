"""The FFNO service on CPU ranks over gloo (FFNO_FSDP_DEVICE=cpu, ffno_fsdp_service_cpu_hosts.sh): two ranks, each holding
an x slab, give the populations, VJP and JVP of one rank holding the whole cube, also when only one rank holds a column
taller than half the height operator's reference length (the periodic length is the whole cube's). Both ways a rank
runs its slab: resident (DistributedFSDPBackend) and streamed from host memory in batches (BatchedFFNOBackend). And the
resident service's kept linearisation over an LM iteration's products and their edge cases (PRODUCTS), with H and CA,
also over NCCL on two GPUs. Needs the zaug H and CA checkpoints (FFNOML_TEST_H_CHECKPOINT overrides H's path; CA's is
beside it); no GPU except for the NCCL case."""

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
CA_CHECKPOINT = os.path.join(os.path.dirname(os.path.dirname(CHECKPOINT)), "CA", "3D_sim_train_CA.pt")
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


# The products of an LM iteration and their edge cases, in order: (name, operation, atmosphere, dx factor, fixed heights).
# A VJP first (the gradient, which builds the linearisation); a JVP at the same point; a forward pass at a trial
# atmosphere and the original re-sent (a rejected step); a VJP that differentiates the heights (which does not use
# it); a changed dx, then, at that dx, a change in rank 0's rows only (each builds a new one on every rank, rank 1 as
# well although its own inputs are unchanged); and products repeated there (memory and the held linearisation stay the
# same).
PRODUCTS = (("vjp0", "VJP", "original", 1.0, True), ("jvp0", "JVP", "original", 1.0, True),
            ("trial", "PREDICT", "moved", 1.0, True), ("jvp1", "JVP", "original", 1.0, True),
            ("vjp_z", "VJP", "original", 1.0, False), ("vjp1", "VJP", "original", 1.0, True),
            ("jvp_dx", "JVP", "original", 1.5, True), ("jvp2", "JVP", "moved", 1.5, True),
            ("vjp2", "VJP", "moved", 1.5, True), ("jvp3", "JVP", "moved", 1.5, True), ("vjp3", "VJP", "moved", 1.5, True))
BUILDS = ("vjp0", "jvp_dx", "jvp2")           # the products that build a linearisation


def _expected_events(name, rank):
    """The FFNO_LINEARISATION events a kept-linearisation product of PRODUCTS logs on `rank`, with eviction reasons."""
    if name in ("vjp0",):
        return ["BUILD"]
    if name == "jvp_dx":
        return ["EVICT inputs changed", "BUILD"]
    if name == "jvp2":
        return ["EVICT " + ("inputs changed" if rank == 0 else "inputs changed on another rank"), "BUILD"]
    return [] if name == "vjp_z" else ["HIT"]


def _run_products(rank, world, port, output, keep, backend_name):
    """PRODUCTS with the H and CA models side by side (both linearisations held at once) and the kept linearisation on
    or off (keep), on CPU ranks over gloo or on GPUs over NCCL; each product's builds and logged events per model."""
    import contextlib
    import io
    import torch.distributed as dist
    from ffno.distributed_inference import partition_range
    from ffno.service.fsdp_runtime import DistributedFSDPBackend
    from ffno.train_utils import get_checkpoint_io_metadata, load_checkpoint

    os.environ.update(LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(world), FFNO_LINEARISATION=keep,
                      FFNO_LINEARISATION_LOG="all")
    if backend_name == "gloo":
        os.environ["FFNO_FSDP_DEVICE"] = "cpu"
    else:
        torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    dist.init_process_group(backend_name, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=timedelta(minutes=5))
    try:
        models = {}
        for atom, path in (("H", CHECKPOINT), ("CA", CA_CHECKPOINT)):
            levels = int(get_checkpoint_io_metadata(load_checkpoint(path, map_location="cpu"))["Cout"])
            models[atom] = DistributedFSDPBackend(path, "ffno.model_factory", "create_ffno3d",
                                                  tuple(f"{atom} level {i}" for i in range(levels)),
                                                  factory_kwargs={"atoms": [atom]}, require_multi_gpu=False)
        builds = {atom: 0 for atom in models}
        for atom, model in models.items():
            keep_cores = model._keep_cores
            def counting(*args, atom=atom, keep_cores=keep_cores):
                builds[atom] += 1
                return keep_cores(*args)
            model._keep_cores = counting
        features, z = _atmosphere()
        moved = features.copy()
        if rank == 0:
            moved[0, :, :2] *= 1.02           # rank 0's rows only (2 ranks: rows 0-5): every rank must build anew
        x0, x1 = partition_range(z.shape[1], rank, world)
        rng = np.random.default_rng(2)
        out, held_bytes, product_builds, events = {}, {}, {}, {}
        for name, operation, atmosphere, factor, fixed in PRODUCTS:
            f = (features if atmosphere == "original" else moved)[:, :, x0:x1]
            local = (f, z[:, x0:x1], DX * factor, DY)
            for atom, model in models.items():
                if operation == "PREDICT":
                    model.predict_local(*local)
                    continue
                before, log = builds[atom], io.StringIO()
                with contextlib.redirect_stdout(log):
                    if operation == "JVP":
                        tangent = rng.standard_normal(features.shape).astype(np.float32) * features.std(axis=(1, 2, 3),
                                                                                                        keepdims=True)
                        out[f"{atom}_{name}"] = model.jvp_local(*local, tangent[:, :, x0:x1])
                    else:
                        seed = rng.standard_normal(z.shape + (len(model.level_names),)).astype(np.float32)
                        vjp = model.vjp_local(*local, seed[:, x0:x1], fixed_heights=fixed)
                        out[f"{atom}_{name}"] = vjp["features"]
                        if not fixed:
                            out[f"{atom}_{name}_z"] = vjp["z_scale"]
                held_bytes[f"{atom}_{name}"] = model.linearisation_bytes()
                product_builds[f"{atom}_{name}"] = builds[atom] - before
                events[f"{atom}_{name}"] = "\n".join(line for line in log.getvalue().splitlines()
                                                     if line.startswith("FFNO_LINEARISATION_"))
        for atom in models:
            out[f"{atom}_builds"] = np.array(builds[atom])
            products = [name for name, operation, *_ in PRODUCTS if operation != "PREDICT"]
            out[f"{atom}_held_bytes"] = np.array([held_bytes[f"{atom}_{name}"] for name in products])
            out[f"{atom}_product_builds"] = np.array([product_builds[f"{atom}_{name}"] for name in products])
            out[f"{atom}_events"] = np.array([events[f"{atom}_{name}"] for name in products])
        if backend_name == "nccl":
            out["device_bytes"] = np.array(torch.cuda.memory_allocated())
        np.savez(f"{output}/rank{rank}.npz", **out)
    finally:
        dist.destroy_process_group()


def _spawn_products(world, output, keep, backend_name="gloo"):
    mp.start_processes(_run_products, args=(world, _free_port(), output, keep, backend_name), nprocs=world, join=True,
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
        """Two CPU ranks: the products of PRODUCTS that use the kept linearisation equal those that do not, exactly."""
        self.check_kept_linearisation("gloo", exact=True)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2, "needs two GPUs")
    def test_products_at_a_kept_linearisation_over_nccl(self):
        """Two GPU ranks: the same over NCCL; the VJP's adjoint kernels differ from autograd's, so to float32 rounding."""
        self.check_kept_linearisation("nccl", exact=False)

    def check_kept_linearisation(self, backend_name, exact):
        with tempfile.TemporaryDirectory() as on, tempfile.TemporaryDirectory() as off:
            kept = _spawn_products(2, on, "1", backend_name)
            plain = _spawn_products(2, off, "0", backend_name)
        counts = ("builds", "held_bytes", "product_builds", "events")
        names = [key for key in plain[0] if key.split("_", 1)[1] not in counts and key != "device_bytes"]
        products = [name for name, operation, *_ in PRODUCTS if operation != "PREDICT"]
        for rank, (k, p) in enumerate(zip(kept, plain)):
            for atom in ("H", "CA"):
                self.assertEqual(int(k[f"{atom}_builds"]), len(BUILDS), f"rank {rank} {atom}")
                self.assertEqual(int(p[f"{atom}_builds"]), 0, f"rank {rank} {atom}")
                # each build on every rank, once, in the product after its change (rank 1 at jvp2 as well)
                self.assertEqual(k[f"{atom}_product_builds"].tolist(), [int(n in BUILDS) for n in products],
                                 f"rank {rank} {atom}")
                for name, text in zip(products, k[f"{atom}_events"]):
                    lines = str(text).splitlines()
                    found = [line.split()[0].removeprefix("FFNO_LINEARISATION_")
                             + ("" if "reason=" not in line else " " + line.split("reason='")[1].split("'")[0])
                             for line in lines]
                    self.assertEqual(found, _expected_events(name, rank), f"rank {rank} {atom} {name}: {lines}")
                self.assertTrue(all(str(text) == "" for text in p[f"{atom}_events"]), f"rank {rank} {atom}")
                held = k[f"{atom}_held_bytes"]
                # every product holds one linearisation of one size (8 fields of the slab: 4 blocks x 2 cores)
                self.assertTrue(np.all(held == held[0]) and held[0] > 0, f"rank {rank} {atom} {held}")
                self.assertTrue(np.all(p[f"{atom}_held_bytes"] == 0), f"rank {rank} {atom}")
            if "device_bytes" in k:
                # the two linearisations held, and nothing else growing: about H's and CA's 8 fields over the plain run
                self.assertLess(int(k["device_bytes"]) - int(p["device_bytes"]),
                                1.5 * (k["H_held_bytes"][0] + k["CA_held_bytes"][0]), f"rank {rank}")
            for name in names:
                if exact:
                    np.testing.assert_array_equal(k[name], p[name], err_msg=f"rank {rank} {name}")
                else:
                    scale = np.abs(p[name]).max()
                    np.testing.assert_allclose(k[name] / scale, p[name] / scale, rtol=0, atol=1e-5,
                                               err_msg=f"rank {rank} {name}")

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
