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

from ffno.service.fsdp_runtime import (LOG10_POPULATION_LIMIT, PRECISIONS, Z_METRES_PER_MODEL_UNIT, VELOCITY_M_S_PER_MODEL_UNIT,
                               check_precision, linear_populations)
from ffno.models.ffno_model import depth_weights
from ffno.service import ffno_passes as passes
from ffno.service.ffno_passes import plane_sums, spectral_by_frequency_rows  # noqa: F401  (re-exported)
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
    split in two and queued again; its results are written only once it has succeeded."""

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

    def run(self, total, step, work):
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
                        limit = self.memory_limits.get(key) if context is not None else None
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
                        if not _is_out_of_memory(exception):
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

        threads = [threading.Thread(target=worker, args=(device, slot))
                   for device in self.replicas for slot in range(self.streams)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if failures:
            raise failures[0]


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

    def prepare_vertical_boxes(self, z):
        # HeightSpectralConv selects its period from the tallest column of the entire
        # cube. Selecting it separately per row batch would change the operator.
        self.vertical_boxes = {
            id(replica): [block.vertical.box(z[None]) for block in replica.blocks]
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
        self.prepare_vertical_boxes(z)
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
