"""Whole-cube FFNO prediction and streaming derivatives from host RAM for small GPUs.

Not tiling: every operation of FFNO3D is either local or factorizes, so it can be batched without changing the operator.

    kernel-1 layers (lift, gates, post, pw, mlp, head)   any batch
    2D FFT and spectral multiply                         depth planes: each plane is already independent; the
                                                         multiply also over k_y rows, each frequency's own mixing
    vertical branch (HeightSpectralConv)                 rows of columns: it acts on each column alone
    GroupNorm over the volume                            streaming, height-weighted sum and sum of squares, applied in
                                                         a second pass

Hidden states stay in host RAM (22 GB each for 504 x 504 x 452), and batches go through the GPUs that are visible. There
is no collective, and the checkpoint's own layers do the work. The network is ffno_passes' (one pass per stretch between
GroupNorms); batched_derivatives runs it, for predictions too, with its streaming JVP/VJP.

"""

import contextlib
import copy
import math
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.distributed as dist

from ffno.service.fsdp_runtime import (LOG10_POPULATION_LIMIT, PRECISIONS, Z_METRES_PER_MODEL_UNIT, VELOCITY_M_S_PER_MODEL_UNIT,
                               check_precision, linear_populations)
from ffno.distributed_inference import DistributedSpectralConv2dFull
from ffno.models.ffno_model import depth_weights
from ffno.service import ffno_passes as passes
from ffno.service.ffno_passes import plane_sums, spectral_by_frequency_rows, spectral_core_by_frequency_rows  # noqa: F401  (re-exported)
from ffno.train_utils import get_checkpoint_io_metadata, get_checkpoint_normalization, load_checkpoint


def precision_context(device, precision):
    """float32: plain. bf16: autocast, so matrix products and convolutions run in bfloat16 with float32 weights; FFTs,
    normalizations, reductions and exp stay float32 (autocast's policy), and every result stored in host RAM is float32."""
    dtype = PRECISIONS[precision]
    return contextlib.nullcontext() if dtype is None else torch.autocast(torch.device(device).type, dtype=dtype)


def _is_out_of_memory(exception):
    return isinstance(exception, torch.cuda.OutOfMemoryError) or "out of memory" in str(exception).lower()


_WORKER = threading.local()     # the GPU worker thread's pinned staging buffers (unset on other threads)


class _Staging:
    """Pinned host buffers of one GPU worker thread, handed out in order within a batch and reused by its next batch
    (the worker waits for its stream before that). Pageable copies run at 5-10 GB/s on a T4, pinned ones at 13 GB/s,
    and a pinned host-to-device copy does not block the thread."""

    def __init__(self):
        self.buffers, self.next = [], 0

    def take(self, shape, dtype):
        size = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        if self.next == len(self.buffers):
            self.buffers.append(None)
        buffer = self.buffers[self.next]
        if buffer is None or buffer.numel() < size:
            buffer = self.buffers[self.next] = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self.next += 1
        return buffer[:size].view(dtype).view(shape)


def on_devices(*values):
    """device -> float32 copies of the small host tensors `values` on that device, each made once."""
    copies, lock = {}, threading.Lock()

    def get(device):
        with lock:
            if device not in copies:
                copies[device] = tuple(v.float().to(device) for v in values)
            return copies[device]
    return get


def to_device(host, device):
    """host (any strides) on device: on a GPU worker through its pinned staging, without waiting for the copy."""
    staging = getattr(_WORKER, "staging", None)
    if staging is None or torch.device(device).type != "cuda":
        return host.to(device)
    buffer = staging.take(host.shape, host.dtype)
    buffer.copy_(host)
    return buffer.to(device, non_blocking=True)


def to_host_many(pairs, small=()):
    """destination[...] = value for every (destination, device value) of `pairs`, and host copies of the small device
    tensors `small` (returned), with one wait for the device."""
    staging = getattr(_WORKER, "staging", None)
    devices = [v.device for _, v in pairs] + [s.device for s in small]
    if staging is None or not any(d.type == "cuda" for d in devices):
        for destination, value in pairs:
            destination.copy_(value)
        return [s.cpu() for s in small]
    buffers = [staging.take(v.shape, v.dtype) for _, v in pairs] + [staging.take(s.shape, s.dtype) for s in small]
    for buffer, value in zip(buffers, [v for _, v in pairs] + list(small)):
        buffer.copy_(value, non_blocking=True)
    torch.cuda.current_stream(devices[0]).synchronize()
    for (destination, _), buffer in zip(pairs, buffers):
        destination.copy_(buffer)
    return [b.clone() for b in buffers[len(pairs):]]


class _GPUPool:
    """One model replica per visible GPU, and `streams` threads per GPU, each with its own CUDA stream, that take index
    ranges from a shared queue: one thread's copies overlap another's kernels. A range that runs out of GPU memory is
    split in two and queued again; its results are written only once it has succeeded. An ordered run (a pass with a
    collective, which every rank must enter with the same batches in the same order) has one thread on one GPU, takes
    the batches in order and is never split."""

    def __init__(self, model, devices, precision="float32", streams=2):
        self.replicas = {device: copy.deepcopy(model).eval().to(device) for device in devices}
        self.precision = precision
        self.streams = max(1, int(streams))
        # (device, slot): the slot's CUDA stream and pinned buffers, kept from one pass to the next: the caching allocator
        # reuses a freed block only on the stream that made it, and pinning host memory costs ~0.3 s per GB
        self.slots = {}
        self.splits = 0
        self.context = None
        self.memory_limits = {}

    def run(self, total, step, work, ordered=False):
        tasks = queue.Queue()
        for start in range(0, total, step):
            tasks.put((start, min(start + step, total)))
        lock = threading.Lock()
        pending = [tasks.qsize()]
        failures = []
        context = self.context
        nested_codes = []
        if context is not None:
            for cell in (getattr(work, "__closure__", None) or ()):
                try:
                    value = cell.cell_contents
                except ValueError:  # a later-defined reverse closure is not bound yet
                    continue
                nested_codes.append(getattr(value, "__code__", None))
        nested_codes = tuple(nested_codes)
        code = getattr(work, "__code__", type(work))

        def worker(device, slot):
            # any exception ends the run: a worker that died silently would leave its batch pending and the others
            # waiting for it
            try:
                serve(device, slot)
            except BaseException as exception:
                with lock:
                    failures.append(exception)

        def serve(device, slot):
            replica = self.replicas[device]
            gpu = torch.device(device).type == "cuda"
            if gpu and (device, slot) not in self.slots:
                self.slots[device, slot] = (torch.cuda.Stream(device), _Staging())
            stream, _WORKER.staging = self.slots[device, slot] if gpu else (None, None)
            # grad and autocast modes are per thread
            with torch.no_grad(), precision_context(device, self.precision), \
                    (torch.cuda.stream(stream) if gpu else contextlib.nullcontext()):
                while True:
                    with lock:
                        if failures or pending[0] == 0:
                            return
                    try:
                        a, b = tasks.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    key = (device, context, code, nested_codes)
                    with lock:
                        limit = self.memory_limits.get(key) if context is not None and not ordered else None
                    if limit is not None and b - a > limit:
                        middle = a + limit
                        with lock:
                            pending[0] += 1
                            self.splits += 1
                        tasks.put((a, middle))
                        tasks.put((middle, b))
                        continue
                    try:
                        if gpu:
                            stream.synchronize()      # copies of a batch that failed may still be in flight
                            _WORKER.staging.next = 0
                        work(replica, device, a, b)
                        if gpu:
                            stream.synchronize()      # its staged inputs are free for the next batch
                    except RuntimeError as exception:
                        if not _is_out_of_memory(exception) or ordered:
                            with lock:
                                failures.append(exception)
                            return
                        del exception
                        torch.cuda.empty_cache()
                        if b - a < 2:
                            with lock:
                                failures.append(RuntimeError(f"{device}: one index ({a}) does not fit in GPU memory"))
                            return
                        middle = (a + b) // 2
                        with lock:
                            pending[0] += 1
                            self.splits += 1
                            if context is not None:
                                self.memory_limits[key] = min(self.memory_limits.get(key, b-a), (b-a)//2)
                        tasks.put((a, middle))
                        tasks.put((middle, b))
                        continue
                    with lock:
                        pending[0] -= 1

        if ordered and len(self.replicas) != 1:
            raise RuntimeError("a pass with a collective runs on one GPU per rank")
        threads = [threading.Thread(target=worker, args=(device, slot))
                   for device in self.replicas for slot in range(1 if ordered else self.streams)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if failures:
            raise failures[0]
        if pending[0] != 0:
            raise RuntimeError(f"{pending[0]} batches of a pass were not run")


class BatchedFFNOBackend:
    """A checkpoint's FFNO3D on the visible GPUs, predicting a whole cube of any size that fits in host RAM."""

    def __init__(self, checkpoint_path, factory, *, devices=None, chunk_depth=16, chunk_rows=16, precision="float32",
                 log=print):
        check_precision(precision, [])
        checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
        normalization = get_checkpoint_normalization(checkpoint)
        metadata = get_checkpoint_io_metadata(checkpoint)
        if normalization is None or metadata is None:
            raise RuntimeError("checkpoint must contain normalization_stats and io_metadata")
        model = factory(Cin=int(metadata["Cin"]), Cout=int(metadata["Cout"]), device="cpu")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model.eval()
        model.requires_grad_(False)
        self.levels = int(metadata["Cout"])
        self.epoch = checkpoint.get("epoch")
        self.mean_x = torch.as_tensor(normalization["mean_X"], dtype=torch.float32)[:, None, None, None]
        self.std_x = torch.as_tensor(normalization["std_X"], dtype=torch.float32)[:, None, None, None]
        self.mean_y = torch.as_tensor(normalization["mean_Y"], dtype=torch.float32)[:, None, None, None]
        self.std_y = torch.as_tensor(normalization["std_Y"], dtype=torch.float32)[:, None, None, None]
        if devices is None:
            devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        if not devices:
            raise RuntimeError("no GPU is visible (FFNO_BATCHED_DEVICES=cpu runs on the CPU)")
        self.devices = list(dict.fromkeys(str(torch.device(d)) for d in devices))
        check_precision(precision, self.devices)
        self.chunk_depth = int(chunk_depth)
        self.chunk_rows = int(chunk_rows)
        if self.chunk_depth < 1 or self.chunk_rows < 1:
            raise ValueError("batch sizes must be positive")
        self.precision = precision
        # FFNO_BATCHED_STREAMS: worker threads (CUDA streams) per GPU
        self.pool = _GPUPool(model, self.devices, precision, int(os.environ.get("FFNO_BATCHED_STREAMS", "2")))
        self.width = model.lift[0].out_channels
        self.n_blocks = len(model.blocks)
        self.log = log
        # one rank of a map split in x-slabs over torch.distributed ranks (the FFNO service): moment sums and their
        # cotangents are summed over the ranks, and the spectral pass exchanges its transposes (DistributedSpectralConv2dFull)
        self.distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        if self.distributed and len(self.devices) != 1:
            raise RuntimeError("a rank of the distributed FFNO service streams through one device")
        self.spectral_core = (lambda spec, x, dx, dy: DistributedSpectralConv2dFull(spec).core(x, dx, dy)) \
            if self.distributed else spectral_core_by_frequency_rows

    def on_every_rank(self, flag):
        """Whether `flag` holds on every rank (one all_reduce); `flag` on one rank."""
        if not self.distributed:
            return bool(flag)
        device = self.devices[0] if dist.get_backend() == "nccl" else "cpu"
        value = torch.tensor([1.0 if flag else 0.0], device=device)
        dist.all_reduce(value, op=dist.ReduceOp.MIN)
        return bool(value.item())

    def sum_over_ranks(self, values):
        """Small CPU tensors summed over the ranks (one all_reduce), unchanged on one rank."""
        if not self.distributed or not values:
            return values
        device = self.devices[0] if dist.get_backend() == "nccl" else "cpu"
        flat = torch.cat([v.reshape(-1).double() for v in values]).to(device)
        dist.all_reduce(flat)
        flat = flat.cpu()
        return [part.view_as(v).to(v.dtype) for part, v in zip(flat.split([v.numel() for v in values]), values)]

    def prepare_vertical_boxes(self, z, operation):
        # HeightSpectralConv selects its period from the tallest column of the entire
        # cube (over every rank). Selecting it separately per row batch would change the operator.
        # The request's geometry is also the pool's context: a pass's batch that ran out of GPU memory is split, and
        # the size that fitted is kept for the pass at this operation, shape and span, so later passes and requests
        # start from it instead of running out of memory again (134 splits in one 252^2 JVP without it: +22% time).
        span = (z.amax(dim=0) - z.amin(dim=0)).max().reshape(1)
        if self.distributed:
            device = self.devices[0] if dist.get_backend() == "nccl" else "cpu"
            span = span.to(device)
            dist.all_reduce(span, op=dist.ReduceOp.MAX)
        span = float(span)
        self.pool.context = (operation, tuple(z.shape), span)
        self.vertical_boxes = {
            id(replica): [block.vertical.box_for_span(span) for block in replica.blocks]
            for replica in self.pool.replicas.values()
        }
        # whether every column has the same heights above its lowest level (HeightSpectralConv's shared quadrature),
        # decided once for the cube: the module's own check waits for the GPU in every batch
        relative = z - z.amin(dim=0, keepdim=True)
        self.vertical_shared = bool((relative == relative[:, :1, :1]).all())

    def jvp_si(self, features, z_m, dx, dy, direction):
        from ffno.service.batched_derivatives import jvp_si
        return jvp_si(self, features, z_m, dx, dy, direction)

    def vjp_si(self, features, z_m, dx, dy, seed, *, checkpoint_directory=None, fixed_heights=False):
        from ffno.service.batched_derivatives import vjp_si
        return vjp_si(self, features, z_m, dx, dy, seed, checkpoint_directory=checkpoint_directory,
                      fixed_heights=fixed_heights)

    # ------------------------------------------------ whole model

    def predict_log10(self, features, z_scale, dx, dy):
        """log10 populations (levels, D, H, W) from features in the training's units: (6, D, H, W) with log10 T, velocities
        in km/s, log10 ne, log10 rho, and z in Mm, (D, H, W). The passes of ffno_passes, streamed (no derivatives)."""
        from ffno.service.batched_derivatives import _Stream, _Value
        started = time.time()
        features = torch.as_tensor(np.asarray(features, dtype=np.float32))
        z = torch.as_tensor(np.asarray(z_scale, dtype=np.float32))
        if features.ndim != 4 or features.shape[0] != 6 or features.shape[1:] != z.shape:
            raise ValueError(f"expected features (6,D,H,W) and z (D,H,W), got {tuple(features.shape)}, {tuple(z.shape)}")
        if not (torch.isfinite(features).all() and torch.isfinite(z).all()):
            raise ValueError("FFNO request contains NaN or Inf")
        depth, rows, columns = z.shape
        self.pool.splits = 0
        self.prepare_vertical_boxes(z, "PREDICT")
        done = lambda index, _: self.log(f"BATCHED block {index + 1}/{self.n_blocks} done {time.time() - started:.0f} s")
        output = passes.network(_Stream(self, 'forward'), _Value((features - self.mean_x) / self.std_x), _Value(z[None]),
                                _Value(depth_weights(z[None, None])[0]), float(dx), float(dy), linear=False,
                                after_block=done).data
        self.log(f"BATCHED prediction {rows}x{columns}x{depth}: {time.time() - started:.0f} s on {len(self.devices)} GPUs, "
                 f"{self.pool.splits} batches split")
        return output

    def predict_si(self, features, z_m, dx, dy):
        """Linear populations [m^-3], (D, H, W, levels), from the service's SI features: (T, vx, vy, vz, log10 ne, log10 rho)
        with T in K, velocities in m/s, and z in m."""
        features = np.array(features, dtype=np.float32)
        if not (features[0] > 0).all():
            raise ValueError("FFNO request temperature must be positive")
        model_units = torch.as_tensor(features)
        model_units[0] = torch.log10(model_units[0])
        model_units[1:4] /= VELOCITY_M_S_PER_MODEL_UNIT
        z = torch.as_tensor(np.asarray(z_m, dtype=np.float32)) / Z_METRES_PER_MODEL_UNIT
        log10_populations = self.predict_log10(model_units, z, dx, dy)
        limited = int((log10_populations.abs() > LOG10_POPULATION_LIMIT).sum())
        if limited:
            self.log(f"BATCHED {limited} predicted populations beyond 10^+-{LOG10_POPULATION_LIMIT:g} limited to it")
        populations = linear_populations(log10_populations)
        if not torch.isfinite(populations).all() or (populations <= 0).any():
            raise RuntimeError("FFNO returned non-positive or non-finite populations")
        return populations.permute(1, 2, 3, 0).numpy()
