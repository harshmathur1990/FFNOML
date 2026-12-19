"""Whole-cube FFNO prediction and streaming derivatives from host RAM for small GPUs.

Not tiling: every operation of FFNO3D is either local or factorizes, so it can be batched without changing the operator.

    kernel-1 layers (lift, gates, post, pw, mlp, head)   any batch
    2D FFT and spectral multiply                         depth planes: each plane is already independent; the
                                                         multiply also over k_y rows, each frequency's own mixing
    vertical branch (HeightSpectralConv)                 rows of columns: it acts on each column alone
    GroupNorm over the volume                            streaming, height-weighted sum and sum of squares, applied in
                                                         a second pass

Hidden states stay in host RAM (22 GB each for 504 x 504 x 452, four at a time), and batches go through the GPUs that are
visible. There is no FSDP and no collective, and the checkpoint's own layers do the work.
Streaming derivatives are implemented in ffno/service/batched_derivatives.py.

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

from ffno.distributed_inference import chunked_fuse_branches
from ffno.service.fsdp_runtime import (LOG10_POPULATION_LIMIT, PRECISIONS, Z_METRES_PER_MODEL_UNIT, VELOCITY_M_S_PER_MODEL_UNIT,
                               check_precision, linear_populations)
from ffno.models.ffno_model import _to_spacing_value, depth_weights, spectral_wavenumbers
from ffno.train_utils import get_checkpoint_io_metadata, get_checkpoint_normalization, load_checkpoint


SPECTRAL_WEIGHT_BYTES = 2 ** 30   # the largest per-frequency weight tensor, C x C x rows x Wf float32, made at once


def spectral_by_frequency_rows(spec, x, dx, dy, weight_bytes=SPECTRAL_WEIGHT_BYTES):
    """SpectralConv2dFull.forward with mix_spectrum over blocks of k_y rows: each frequency's channel mixing depends on
    that frequency alone, so this is the same operator, without the C x C x H x Wf weights of the whole plane at once
    (4.7 GB each at 504 x 504 and C = 96, more than a 16 GB GPU holds with their temporaries)."""
    _, channels, _, height, width = x.shape
    dx, dy = _to_spacing_value(dx, x), _to_spacing_value(dy, x)
    x = x * spec.input_gate(x)
    x_ft = torch.fft.rfft2(x, dim=(-2, -1))
    k_feat = spec.k_features(*spectral_wavenumbers(height, width, dx, dy, x.device))
    rows = max(1, int(weight_bytes // (4 * channels * channels * x_ft.shape[-1])))
    out = torch.empty_like(x_ft)
    for y0 in range(0, height, rows):
        out[..., y0:y0 + rows, :] = spec.mix_spectrum(x_ft[..., y0:y0 + rows, :], k_feat[y0:y0 + rows])
    del x_ft
    return spec.post(torch.fft.irfft2(out, s=(height, width), dim=(-2, -1)))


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


def plane_sums(values):
    """values [G, ...] summed over all but the first axis, in double: each plane (the last two axes) in float32, the
    plane sums in double, as accurate as float64 throughout for planes of up to 10^6 points."""
    return values.sum(dim=(-2, -1)).double().flatten(1).sum(dim=1)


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


def to_host(destination, value):
    """destination[...] = value, a device tensor: on a GPU worker through its pinned staging."""
    staging = getattr(_WORKER, "staging", None)
    if staging is None or value.device.type != "cuda":
        destination.copy_(value)
        return
    buffer = staging.take(value.shape, value.dtype)
    buffer.copy_(value, non_blocking=True)
    torch.cuda.current_stream(value.device).synchronize()
    destination.copy_(buffer)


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
        self.weights = None                    # depth_weights of the cube being predicted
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

    # ------------------------------------------------ streaming pieces

    def _map_depth(self, out, source, layer, post=None):
        """`out[:, a:b] = layer(replica)(source[:, a:b])` for a layer that acts on each point separately."""
        def work(replica, device, a, b):
            y = layer(replica)(to_device(source[:, a:b], device)[None])
            if post is not None:
                y = post(y)
            to_host(out[:, a:b], y[0])
        self.pool.run(source.shape[1], self.chunk_depth, work)
        return out

    def _groupnorm(self, values, norm, post=None):
        """`norm(values)` in place, with `norm`'s statistics over all of `values` (C, D, H, W): as `DistributedGroupNorm`,
        with the sums accumulated in double precision. `post` (the replica, the tensor) follows on the same batches. The
        statistics weight each level by `self.weights` (depth_weights, (D, H, W)), as DepthWeightedGroupNorm does."""
        weights = self.weights
        channels, depth = values.shape[:2]
        groups = norm(next(iter(self.pool.replicas.values()))).num_groups
        per_group = channels // groups
        totals = torch.zeros(groups, dtype=torch.float64)
        squares = torch.zeros(groups, dtype=torch.float64)
        lock = threading.Lock()

        def accumulate(replica, device, a, b):
            # float32 products, summed over each plane in float32 and the plane sums in double: float64 arithmetic on
            # the whole batch costs a T4 (1/32 of its float32 rate) more than the copies
            v = to_device(values[:, a:b], device).reshape(groups, per_group, b - a, *values.shape[2:])
            wv = v * to_device(weights[a:b], device)
            total = plane_sums(wv).cpu()
            square = plane_sums(wv * v).cpu()
            with lock:
                totals.add_(total)
                squares.add_(square)

        self.pool.run(depth, self.chunk_depth, accumulate)
        count = float(per_group * weights.double().sum())
        mean = totals / count
        variance = (squares / count - mean * mean).clamp_min(0.0)

        def apply(replica, device, a, b):
            module = norm(replica)
            shape = (groups, per_group, b - a, *values.shape[2:])
            view = (groups, 1, 1, 1, 1)
            m = mean.float().view(view).to(device)
            inverse = torch.rsqrt(variance.float() + module.eps).view(view).to(device)
            y = ((to_device(values[:, a:b], device).reshape(shape) - m) * inverse).reshape(channels, b - a, *values.shape[2:])
            if module.affine:
                y = y * module.weight.view(-1, 1, 1, 1) + module.bias.view(-1, 1, 1, 1)
            if post is not None:
                y = post(replica, y)
            to_host(values[:, a:b], y)

        self.pool.run(depth, self.chunk_depth, apply)
        return values

    def _new_hidden(self, shape):
        return torch.empty(self.width, *shape, dtype=torch.float32)

    # ------------------------------------------------ one block

    def _block(self, x, z, dx, dy, index):
        shape = x.shape[1:]
        depth, rows, _ = shape
        block = lambda replica: replica.blocks[index]
        act = lambda replica, y: block(replica).act(y)

        def spectral(replica, device, a, b):
            to_host(spec[:, a:b], spectral_by_frequency_rows(block(replica).spec, to_device(x[:, a:b], device)[None], dx, dy)[0])

        spec = self._new_hidden(shape)
        self.pool.run(depth, self.chunk_depth, spectral)
        self._groupnorm(spec, lambda replica: block(replica).norm_spec, act)

        def vertical_columns(replica, device, a, b):
            y = block(replica).vertical(to_device(x[:, :, a:b], device)[None], to_device(z[:, a:b], device)[None],
                                        box=self.vertical_boxes[id(replica)][index], shared=self.vertical_shared)
            to_host(vert[:, :, a:b], y[0])

        vert = self._new_hidden(shape)
        self.pool.run(rows, self.chunk_rows, vertical_columns)
        self._groupnorm(vert, lambda replica: block(replica).norm_vert, act)

        def fusion(replica, device, a, b):
            y = chunked_fuse_branches(block(replica), to_device(x[:, a:b], device)[None],
                                      to_device(spec[:, a:b], device)[None], to_device(vert[:, a:b], device)[None],
                                      chunk_depth=b - a, normalize=False)
            to_host(fused[:, a:b], y[0])

        fused = self._new_hidden(shape)
        self.pool.run(depth, self.chunk_depth, fusion)
        del spec, vert
        self._groupnorm(fused, lambda replica: block(replica).norm_fuse, act)
        template = next(iter(self.pool.replicas.values())).blocks[index]
        x.add_(fused, alpha=float(template.res_fused.item()))
        del fused

        pointwise = self._map_depth(self._new_hidden(shape), x, lambda replica: block(replica).pw)
        self._groupnorm(pointwise, lambda replica: block(replica).norm_pw)
        x.add_(pointwise, alpha=float(template.res_pw.item()))
        del pointwise

        mlp = self._map_depth(self._new_hidden(shape), x, lambda replica: block(replica).mlp)
        self._groupnorm(mlp, lambda replica: block(replica).norm_mlp)
        x.add_(mlp, alpha=float(template.res_mlp.item()))
        del mlp
        return x

    # ------------------------------------------------ whole model

    def predict_log10(self, features, z_scale, dx, dy):
        """log10 populations (levels, D, H, W) from features in the training's units: (6, D, H, W) with log10 T, velocities
        in km/s, log10 ne, log10 rho, and z in Mm, (D, H, W)."""
        started = time.time()
        features = torch.as_tensor(np.asarray(features, dtype=np.float32))
        z = torch.as_tensor(np.asarray(z_scale, dtype=np.float32))
        if features.ndim != 4 or features.shape[0] != 6 or features.shape[1:] != z.shape:
            raise ValueError(f"expected features (6,D,H,W) and z (D,H,W), got {tuple(features.shape)}, {tuple(z.shape)}")
        if not (torch.isfinite(features).all() and torch.isfinite(z).all()):
            raise ValueError("FFNO request contains NaN or Inf")
        dx, dy = float(dx), float(dy)
        depth, rows, columns = z.shape
        shape = (depth, rows, columns)
        self.pool.splits = 0
        normalized = (features - self.mean_x) / self.std_x
        self.weights = depth_weights(z[None, None])[0, 0]
        self.prepare_vertical_boxes(z)

        x = self._new_hidden(shape)
        self._map_depth(x, normalized, lambda replica: replica.lift[0])
        inputs = normalized                    # the level-fraction head takes rho, T and ne from them
        self._groupnorm(x, lambda replica: replica.lift[1], lambda replica, y: replica.lift[2](y))
        self.log(f"BATCHED lift done {time.time() - started:.0f} s")
        for index in range(self.n_blocks):
            self._block(x, z, dx, dy, index)
            self.log(f"BATCHED block {index + 1}/{self.n_blocks} done {time.time() - started:.0f} s")

        output = torch.empty(self.levels, *shape, dtype=torch.float32)

        def head(replica, device, a, b):
            y = replica.proj2(replica.act(replica.proj1(to_device(x[:, a:b], device)[None])))
            y = replica.head_output(y, to_device(inputs[:, a:b], device)[None])[0]
            to_host(output[:, a:b], y * self.std_y.to(device) + self.mean_y.to(device))

        self.pool.run(depth, self.chunk_depth, head)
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
