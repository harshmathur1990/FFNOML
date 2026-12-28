"""The FFNO service's x-slab scatter and gather (scatter_h, gather_h) on three CPU ranks over gloo: every rank receives
exactly its slab of a Fortran-ordered request array, and rank 0 reassembles the slabs into the same array, in Fortran
order (write_array sends it without a copy). Sizes that do not divide evenly over the ranks; no model. Rank 0's transfers
in one P2P batch (the default) and in batches of FFNO_SERVICE_P2P_BATCH peers. With two GPUs, the same over NCCL: every
rank's slab arrives on the host, and no device memory outlives the transfers."""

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

# (global shape, slab axis): features and tangents (6, nz, nx, ny), heights (nz, nx, ny), populations (nz, nx, ny, L)
CASES = (((6, 5, 7, 4), 2), ((5, 7, 4), 1), ((5, 7, 4, 6), 1))


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _run(rank, world, port, output, backend="gloo", batch="0"):
    os.environ["FFNO_SERVICE_P2P_BATCH"] = batch
    import torch.distributed as dist
    from ffno.distributed_inference import partition_range
    from ffno.service.fsdp_service import gather_h, scatter_h

    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    try:
        failures = []
        for case, (shape, axis) in enumerate(CASES):
            value = np.asfortranarray(np.random.default_rng(case).standard_normal(shape).astype(np.float32))
            local = scatter_h(value if rank == 0 else None, shape, axis, device)
            a, b = partition_range(shape[axis], rank, world)
            expected = np.take(value, np.arange(a, b), axis=axis)
            if not (local.device.type == "cpu" and local.is_contiguous() and np.array_equal(local.numpy(), expected)):
                failures.append(f"scatter case {case} rank {rank}")
            gathered = gather_h(expected, shape, axis, device)
            if rank == 0 and not (gathered.flags.f_contiguous and gathered.shape == shape
                                  and np.array_equal(gathered, value)):
                failures.append(f"gather case {case}")
            if device.type == "cuda" and torch.cuda.memory_allocated(device) != 0:
                failures.append(f"case {case} rank {rank}: {torch.cuda.memory_allocated(device)} bytes left on the GPU")
        Path(output, f"rank{rank}.txt").write_text("\n".join(failures))
    finally:
        dist.destroy_process_group()


class SlabScatterGatherTest(unittest.TestCase):
    def test_three_ranks_round_trip(self):
        world = 3
        with tempfile.TemporaryDirectory() as output:
            mp.spawn(_run, args=(world, _free_port(), output), nprocs=world, join=True)
            failures = [line for r in range(world) for line in Path(output, f"rank{r}.txt").read_text().splitlines()]
        self.assertEqual(failures, [])

    def test_four_ranks_in_batches_of_two(self):
        world = 4
        with tempfile.TemporaryDirectory() as output:
            mp.spawn(_run, args=(world, _free_port(), output, "gloo", "2"), nprocs=world, join=True)
            failures = [line for r in range(world) for line in Path(output, f"rank{r}.txt").read_text().splitlines()]
        self.assertEqual(failures, [])

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2, "needs two GPUs")
    def test_two_gpu_ranks_leave_no_device_memory(self):
        world = 2
        with tempfile.TemporaryDirectory() as output:
            mp.spawn(_run, args=(world, _free_port(), output, "nccl"), nprocs=world, join=True)
            failures = [line for r in range(world) for line in Path(output, f"rank{r}.txt").read_text().splitlines()]
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
