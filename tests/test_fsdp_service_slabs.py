"""The FFNO service's x-slab transfers (scatter_h, gather_h), which use DistributedBridge's slab scatter and gather
(distributed_bridge.torch; its own tests cover layouts, element types, empty slabs, the P2P schedule on 1-4 ranks,
waits, buffer lifetimes and failed starts). Here, as the service uses them: the transfers of PREDICT, JVP and VJP
requests on four gloo ranks, every slab exact, rank 0 posting its transfers to all peers in one batch (one batch per
peer, 64608c6, hung Olivia job 3461716) or in batches of FFNO_SERVICE_P2P_BATCH peers, which is checked before any
communication and passed on as the library's setting; Float32 transfers with FFNO_SERVICE_COPY_THREADS. With three or
more GPUs, the requests over NCCL, repeated (with two, one peer; with one, none), no device memory left after a
transfer and each rank's peak device memory at most its slabs. The ranks start their process group as the service does (start_process_group): over NCCL every
rank's first operation is its warm-up. Every run has a hard timeout that kills its workers."""

from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

# the transfers of one request of each operation, in fsdp_service.serve's order; nx = 11 is uneven over 3 and 4 ranks
NZ, NX, NY, LEVELS = 9, 11, 5, 6
FEATURES, HEIGHTS, POPULATIONS = ((6, NZ, NX, NY), 2), ((NZ, NX, NY), 1), ((NZ, NX, NY, LEVELS), 1)
REQUESTS = {"PREDICT": (("scatter", FEATURES), ("scatter", HEIGHTS), ("gather", POPULATIONS)),
            "JVP": (("scatter", FEATURES), ("scatter", HEIGHTS), ("scatter", FEATURES), ("gather", POPULATIONS)),
            "VJP": (("scatter", FEATURES), ("scatter", HEIGHTS), ("scatter", POPULATIONS), ("gather", FEATURES),
                    ("gather", HEIGHTS))}
TIMEOUT = 120          # seconds for one run of the workers; their process group times out after half of it


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _spawn(worker, args, world, timeout=TIMEOUT):
    """Runs worker(rank, *args) on `world` processes; after `timeout` seconds every worker is killed and the test fails."""
    context = mp.spawn(worker, args=args, nprocs=world, join=False)
    deadline = time.monotonic() + timeout
    while not context.join(timeout=max(deadline - time.monotonic(), 0.1)):
        if time.monotonic() >= deadline:
            for process in context.processes:
                process.kill()
            for process in context.processes:
                process.join()
            raise AssertionError(f"workers still running after {timeout} s: killed")


def _slab_elements(shape, axis, rank, world):
    from ffno.distributed_inference import partition_range
    a, b = partition_range(shape[axis], rank, world)
    return int(np.prod(shape)) // shape[axis] * (b - a)


def _allocated_bytes(elements, device):
    """What the CUDA caching allocator counts for one float32 tensor of `elements`, whatever its rounding."""
    before = torch.cuda.memory_allocated(device)
    probe = torch.empty(elements, dtype=torch.float32, device=device)
    size = torch.cuda.memory_allocated(device) - before
    del probe
    return size


def _worker(rank, world, port, output, backend, batch, plan):
    """Runs the transfers of `plan` ((kind, (shape, axis)), ...) and writes this rank's failures and, per transfer, its
    dist.batch_isend_irecv calls, each as [(op, peer, elements), ...]."""
    os.environ["FFNO_SERVICE_P2P_BATCH"] = batch
    if rank > 0:    # rank 0's setting, read there only: another host's value does not stop a rank
        os.environ["FFNO_SERVICE_COPY_THREADS"] = "not a number"
    import torch.distributed as dist
    from ffno.distributed_inference import partition_range
    from ffno.service.fsdp_service import gather_h, scatter_h, start_process_group

    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    calls = []
    batch_isend_irecv, all_reduce = dist.batch_isend_irecv, dist.all_reduce

    def recording(operations):      # the real transfers, recorded
        calls.append([(op.op.__name__, op.peer, op.tensor.numel()) for op in operations])
        return batch_isend_irecv(operations)

    def recording_all_reduce(tensor, *args, **kwargs):
        calls.append("all_reduce")
        return all_reduce(tensor, *args, **kwargs)

    failures, transfers, startup = [], [], []
    try:
        with mock.patch.object(dist, "batch_isend_irecv", recording), \
                mock.patch.object(dist, "all_reduce", recording_all_reduce):
            start_process_group(device, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                                timeout=timedelta(seconds=TIMEOUT // 2))       # as the service's main
            startup = calls[:]
            for step, (kind, (shape, axis)) in enumerate(plan):
                value = np.asfortranarray(np.random.default_rng(step).standard_normal(shape).astype(np.float32))
                a, b = partition_range(shape[axis], rank, world)
                expected = np.take(value, np.arange(a, b), axis=axis)
                first = len(calls)
                if device.type == "cuda":
                    # the peak during the transfer: rank 0 the other ranks' slabs at once, the others their own, each
                    # as the allocator counts it
                    slabs = range(1, world) if rank == 0 else (rank,)
                    bound = sum(_allocated_bytes(_slab_elements(shape, axis, r, world), device) for r in slabs)
                    torch.cuda.reset_peak_memory_stats(device)
                if kind == "scatter":
                    local = scatter_h(value if rank == 0 else None, shape, axis, device)
                    if not (local.device.type == "cpu" and local.is_contiguous()
                            and np.array_equal(local.numpy(), expected)):
                        failures.append(f"step {step} scatter {shape}: rank {rank}'s slab differs")
                else:
                    gathered = gather_h(expected, shape, axis, device)
                    if rank == 0 and not (gathered.flags.f_contiguous and gathered.shape == shape
                                          and np.array_equal(gathered, value)):
                        failures.append(f"step {step} gather {shape}: the gathered array differs")
                transfers.append({"kind": kind, "shape": list(shape), "axis": axis, "calls": calls[first:]})
                if device.type == "cuda":
                    if torch.cuda.memory_allocated(device) != 0:
                        failures.append(f"step {step} rank {rank}: {torch.cuda.memory_allocated(device)} bytes left "
                                        "on the GPU")
                    peak = torch.cuda.max_memory_allocated(device)
                    transfers[-1].update(peak_bytes=peak, slab_bytes=bound)
                    if peak > bound:
                        failures.append(f"step {step} {kind} {shape} rank {rank}: peak device memory {peak} bytes, "
                                        f"more than the {bound} of its slabs")
    except Exception as error:      # noqa: BLE001 -- reported by the test, with the schedule so far
        failures.append(f"rank {rank}: {type(error).__name__}: {error}")
    finally:
        Path(output, f"rank{rank}.json").write_text(json.dumps({"failures": failures, "transfers": transfers,
                                                                "startup": startup}))
        if dist.is_initialized():
            dist.destroy_process_group()


def _request_plan(repeats):
    return tuple(step for _ in range(repeats) for name in ("PREDICT", "JVP", "VJP") for step in REQUESTS[name])


class SlabScatterGatherTest(unittest.TestCase):
    def _run(self, world, backend="gloo", batch="0", plan=None):
        """Every rank's failures, and every rank's transfers with their P2P batches."""
        plan = plan or _request_plan(1)
        with tempfile.TemporaryDirectory() as output:
            _spawn(_worker, (world, _free_port(), output, backend, batch, plan), world)
            data = [json.loads(Path(output, f"rank{r}.json").read_text()) for r in range(world)]
        failures = [f for d in data for f in d["failures"]]
        transfers = [d["transfers"] for d in data]
        if not failures:
            self.assertEqual([len(t) for t in transfers], [len(plan)] * world)
            # over NCCL every rank's first operation is the warm-up, before any P2P
            self.assertEqual([d["startup"] for d in data], [["all_reduce"] if backend == "nccl" else []] * world)
        return failures, transfers

    def assertSchedule(self, transfers, world, groups):
        """Per transfer, rank 0 posts one batch per group of peers, each with the slabs of every peer in the group in the
        transfer's direction; every other rank one batch with its own slab to or from rank 0."""
        for transfer in transfers[0]:
            shape, axis = transfer["shape"], transfer["axis"]
            op = "isend" if transfer["kind"] == "scatter" else "irecv"
            expected = [[[op, peer, _slab_elements(shape, axis, peer, world)] for peer in group] for group in groups]
            self.assertEqual(transfer["calls"], expected, f"rank 0's batches in the {transfer['kind']} of {shape}")
        for rank in range(1, world):
            for transfer in transfers[rank]:
                shape, axis = transfer["shape"], transfer["axis"]
                op = "irecv" if transfer["kind"] == "scatter" else "isend"
                expected = [[[op, 0, _slab_elements(shape, axis, rank, world)]]]
                self.assertEqual(transfer["calls"], expected, f"rank {rank}'s batches in the {transfer['kind']} of {shape}")

    def test_four_ranks_post_every_peer_in_one_batch(self):
        """The regression of 64608c6: per scatter one batch of rank 0 with its three sends, per gather one with its
        three receives, over the transfers of a PREDICT, a JVP and a VJP request."""
        failures, transfers = self._run(4, plan=_request_plan(1))
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 4, [[1, 2, 3]])

    def test_four_ranks_in_batches_of_two(self):
        """FFNO_SERVICE_P2P_BATCH=2 reaches the library: rank 0 posts batches of two peers."""
        failures, transfers = self._run(4, batch="2")
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 4, [[1, 2], [3]])

    def test_p2p_batch_setting_is_checked(self):
        from ffno.service import fsdp_service
        for raw, backend, expected in (("", "nccl", 0), ("0", "nccl", 0), ("2", "gloo", 2), (" 3 ", "gloo", 3)):
            with mock.patch.dict(os.environ, {"FFNO_SERVICE_P2P_BATCH": raw}):
                self.assertEqual(fsdp_service.configure_p2p_batch(backend), expected)
        for raw, backend in (("-1", "gloo"), ("abc", "gloo"), ("1.5", "gloo"), ("1", "nccl"), ("2", "nccl")):
            with mock.patch.dict(os.environ, {"FFNO_SERVICE_P2P_BATCH": raw}), self.assertRaises(ValueError):
                fsdp_service.configure_p2p_batch(backend)

    def test_transfers_are_float32_with_the_copy_threads(self):
        """scatter_h and gather_h hand the library Float32 and, on rank 0, FFNO_SERVICE_COPY_THREADS (default 8); on
        other ranks no thread count, whatever their setting."""
        import torch.distributed as dist
        from ffno.service import fsdp_service
        device = torch.device("cpu")
        for rank, raw, threads in ((0, None, 8), (0, "3", 3), (1, "not a number", None)):
            environment = {} if raw is None else {"FFNO_SERVICE_COPY_THREADS": raw}
            with mock.patch.dict(os.environ, environment), mock.patch.object(dist, "get_rank", return_value=rank), \
                    mock.patch.object(fsdp_service.bridge, "scatter_slabs") as scatter, \
                    mock.patch.object(fsdp_service.bridge, "gather_slabs") as gather:
                if raw is None:
                    os.environ.pop("FFNO_SERVICE_COPY_THREADS", None)
                fsdp_service.scatter_h("whole", (6, 2, 3, 4), 2, device)
                fsdp_service.gather_h("slab", (2, 3, 4), 1, device)
            scatter.assert_called_once_with("whole", (6, 2, 3, 4), 2, device, dtype=np.float32, copy_threads=threads)
            gather.assert_called_once_with("slab", (2, 3, 4), 1, device, dtype=np.float32, copy_threads=threads)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_one_gpu_rank_warms_up_and_posts_no_transfers(self):
        """A service of one GPU rank: the NCCL warm-up, then no P2P."""
        failures, transfers = self._run(1, backend="nccl", plan=_request_plan(1))
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 1, [])

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2, "needs two GPUs")
    def test_two_gpu_ranks_leave_no_device_memory(self):
        """Two GPU ranks (the regression's default): the requests over NCCL, one peer."""
        failures, transfers = self._run(2, backend="nccl")
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 2, [[1]])

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 3, "needs three GPUs")
    def test_gpu_ranks_with_every_peer_over_nccl(self):
        """Three or four GPU ranks: the transfers of PREDICT, JVP and VJP requests three times over, uneven slabs."""
        world = min(torch.cuda.device_count(), 4)
        failures, transfers = self._run(world, backend="nccl", plan=_request_plan(3))
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, world, [list(range(1, world))])
        # rank 0 holds every other rank's slab on its device during a transfer, and nothing more
        self.assertEqual([t["peak_bytes"] for t in transfers[0]], [t["slab_bytes"] for t in transfers[0]])


if __name__ == "__main__":
    unittest.main()
