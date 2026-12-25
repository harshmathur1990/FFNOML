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
import ctypes
import math
import mmap
import os
import queue
import threading
import time
import warnings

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
    """host (any strides) on device without waiting for the copy, on a GPU worker: a pinned field's view in one strided
    DMA, anything else through the worker's pinned staging."""
    if host.device == torch.device(device):
        return host                 # a device field's batch (FFNO_BATCHED_DEVICE_FIELDS): the passes never write it
    staging = getattr(_WORKER, "staging", None)
    if staging is None or torch.device(device).type != "cuda":
        return host.to(device)
    plan = HOST.rows(host)
    if plan is not None:
        rows, width, pitch = plan
        result = torch.empty(host.shape, dtype=host.dtype, device=device)
        HOST.copy(result.data_ptr(), width, host.data_ptr(), pitch, width, rows, _HOST_TO_DEVICE,
                  torch.cuda.current_stream(device))
        return result
    buffer = staging.take(host.shape, host.dtype)
    buffer.copy_(host)
    return buffer.to(device, non_blocking=True)


def to_host_many(pairs, small=()):
    """destination[...] = value for every (destination, device value) of `pairs` (into a pinned field by DMA, else
    through staging), and host copies of the small device tensors `small` (returned), with one wait for the device.

    On a GPU worker the DMAs into pinned fields run on the worker's copy-out stream and are not waited for: the worker
    goes on to its next batch's copies in and kernels while they finish (the copy engines of each direction and the
    kernels then work at once). Every wait of the pool (end of a run, before retrying a batch) includes that stream."""
    staging = getattr(_WORKER, "staging", None)
    devices = [v.device for _, v in pairs] + [s.device for s in small]
    if staging is None or not any(d.type == "cuda" for d in devices):
        for destination, value in pairs:
            destination.copy_(value)
        return [s.cpu() for s in small]
    stream = torch.cuda.current_stream(devices[0])
    # Every device allocation (dtype conversions, contiguous copies, the temporaries of copies into staging) before the
    # first write into a host field: a batch that runs out of memory is retried, and a VJP batch adds to cotangents it
    # reads from those fields. Staging buffers are disposable, so the staged copies go first, the direct DMAs last.
    staged, direct, on_device = [], [], []  # direct: values kept alive until their DMA into a pinned field has finished
    for destination, value in pairs:
        if destination.device == value.device:
            on_device.append((destination, value))      # a device field (FFNO_BATCHED_DEVICE_FIELDS)
            continue
        plan = HOST.rows(destination) if value.device.type == "cuda" else None
        if plan is None:
            staged.append((destination, value))
        else:
            direct.append((destination, value.to(destination.dtype).contiguous(), plan))
    buffers = [staging.take(v.shape, v.dtype) for _, v in staged] + [staging.take(s.shape, s.dtype) for s in small]
    for buffer, value in zip(buffers, [v for _, v in staged] + list(small)):
        buffer.copy_(value, non_blocking=True)
    for destination, value in on_device:
        destination.copy_(value)
    out = getattr(_WORKER, "out", None)
    if direct and out is not None:
        ready = torch.cuda.Event()
        ready.record(stream)
        out.wait_event(ready)
    for destination, value, (rows, width, pitch) in direct:
        HOST.copy(destination.data_ptr(), pitch, value.data_ptr(), width, width, rows, _DEVICE_TO_HOST, out or stream)
        if out is not None:
            value.record_stream(out)        # its memory is not handed out again before the DMA has read it
    stream.synchronize()
    for (destination, _), buffer in zip(staged, buffers):
        destination.copy_(buffer)
    return [b.clone() for b in buffers[len(staged):]]


def _cpu_list(text):
    """The CPUs of a sysfs cpulist ("0-7,64-71")."""
    cpus = set()
    for part in text.strip().split(","):
        if part:
            first, _, last = part.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def _cpu_nodes():
    """The NUMA nodes with CPUs (not a GPU's memory exposed as a node), from sysfs; empty if unknown."""
    try:
        with open("/sys/devices/system/node/online") as f:
            nodes = sorted(_cpu_list(f.read()))
        found = []
        for node in nodes:
            with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
                if f.read().strip():
                    found.append(node)
        return found
    except (OSError, ValueError):
        return []


_MPOL_PREFERRED, _MPOL_INTERLEAVE = 1, 3


def _mbind(address, size, nodes, mode):
    """Best effort: the NUMA policy of the untouched pages of [address, address + size), page aligned (mbind)."""
    number = {"x86_64": 237, "aarch64": 235}.get(os.uname().machine)
    if number is None or not nodes or size <= 0:
        return
    mask = (ctypes.c_ulong * (max(nodes) // 64 + 1))()
    for node in nodes:
        mask[node // 64] |= 1 << (node % 64)
    ctypes.CDLL(None).syscall(ctypes.c_long(number), ctypes.c_void_p(address), ctypes.c_ulong(size), ctypes.c_int(mode),
                              mask, ctypes.c_ulong(len(mask) * 64 + 1), ctypes.c_uint(0))


def interleave_process_memory():
    """Best effort: the pages this thread and the threads it starts later fault in are interleaved over the NUMA nodes
    with CPUs (set_mempolicy), so whole-request arrays are not all on one node: rearranging a 0.7 GB request with every
    page on one node of a Betzy node (8 NUMA nodes) takes twice as long. Call it first, before torch starts its CPU
    threads. Explicit placements (the pinned host fields) keep their own. Returns the nodes, or [] if unchanged."""
    number = {"x86_64": 238, "aarch64": 237}.get(os.uname().machine)
    nodes = _cpu_nodes()
    if number is None or len(nodes) < 2:
        return []
    mask = (ctypes.c_ulong * (max(nodes) // 64 + 1))()
    for node in nodes:
        mask[node // 64] |= 1 << (node % 64)
    code = ctypes.CDLL(None).syscall(ctypes.c_long(number), ctypes.c_int(_MPOL_INTERLEAVE), mask,
                                     ctypes.c_ulong(len(mask) * 64 + 1))
    return nodes if code == 0 else []


def gpu_node(device):
    """The NUMA node of a GPU, from sysfs; None for the CPU or if unknown."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    try:
        properties = torch.cuda.get_device_properties(device)
        address = f"{properties.pci_domain_id:04x}:{properties.pci_bus_id:02x}:{properties.pci_device_id:02x}.0"
        with open(f"/sys/bus/pci/devices/{address}/numa_node") as f:
            node = int(f.read())
        return node if node >= 0 else None
    except (AttributeError, OSError, ValueError):
        return None


def owner(start, total, step, owners):
    """Which of `owners` GPUs runs the batch of a pass over [0, total) in steps of `step` that begins at `start`: equal
    runs of consecutive batches (_GPUPool.run), and the host fields' pages of those indices on that GPU's NUMA node
    (_HostFields)."""
    return (start // step) * owners // -(-total // step)


def _memory_limit():
    """Bytes of RAM this process may use: the node's, or the lowest limit of its cgroup and the cgroup's ancestors (a
    Slurm job's memory), cgroup v2 or v1."""
    limit = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    try:
        with open("/proc/self/cgroup") as f:
            lines = [line.strip().split(":", 2) for line in f if line.strip()]
    except OSError:
        return limit
    for _, controllers, path in lines:
        if controllers == "":
            root, name = "/sys/fs/cgroup", "memory.max"
        elif "memory" in controllers.split(","):
            root, name = "/sys/fs/cgroup/memory", "memory.limit_in_bytes"
        else:
            continue
        parts = [p for p in path.split("/") if p]
        for depth in range(len(parts) + 1):
            try:
                with open(os.path.join(root, *parts[:depth], name)) as f:
                    limit = min(limit, int(f.read()))
            except (OSError, ValueError):
                pass
    return limit


def _use_count(tensor):
    return torch._C._storage_Use_Count(tensor.untyped_storage()._cdata)


_HOST_TO_DEVICE, _DEVICE_TO_HOST = 1, 2


class _HostFields:
    """Page-locked host RAM for the streamed passes' hidden fields, so the GPUs copy batches straight from and into the
    fields (strided 2D DMA) instead of through a CPU copy into staging: with fast GPUs the CPU copy, not the PCIe link,
    is the limit (four Betzy A100s at 7-10 GB/s each through staging; four T4s at 6 GB/s each staged, 13 direct).

    A field is an anonymous mapping, registered with CUDA once. Its pages are on the NUMA node of the GPU that copies
    them in the depth passes (place: a [C, D, ...] field's depth batches run on fixed GPUs, see owner), else
    interleaved over the nodes with CPUs; a GPU copies from its own node at ~26 GB/s, from the others' at ~15 (Betzy).
    Registering: a new block costs ~0.5 s per GB (faulting its pages in, pinning them), so blocks are
    kept for the whole service. A block nothing else references is free and is handed out again for a field of its
    size (or up to a quarter smaller). Free blocks are released only when the pool would exceed its budget,
    FFNO_BATCHED_PINNED_GB (default half of the RAM this process may use, shared by the node's torchrun ranks); a field
    that does not fit even then is pageable, copied through staging, as is every field with FFNO_BATCHED_PINNED=0,
    without a CUDA runtime, on ROCm, or with a torch lacking the storage use count that tells a free block (a private
    API). After a block fails to register, new fields are pageable (the blocks already registered stay in use)."""

    MAX_PITCH = 2 ** 31 - 1

    def __init__(self):
        # blocks: pointer -> (tensor, its storage's use count when nothing else references it)
        self.lock, self.blocks, self.cudart, self.registering = threading.Lock(), {}, None, True
        # NVIDIA builds only (torch.version.cuda is None under ROCm, whose GPUs keep the staged copies)
        if (os.environ.get("FFNO_BATCHED_PINNED", "1").strip() not in ("", "0") and torch.cuda.is_available()
                and torch.version.cuda):
            try:
                _use_count(torch.empty(1))
                self.cudart = ctypes.CDLL(f"libcudart.so.{torch.version.cuda.split('.')[0]}")
            except (AttributeError, RuntimeError, TypeError, OSError):
                return
            self.cudart.cudaMemcpy2DAsync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                                      ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int,
                                                      ctypes.c_void_p]
        self.nodes = _cpu_nodes()
        self.layout = None      # (depth batch, the depth passes' GPUs' NUMA nodes): place
        budget = os.environ.get("FFNO_BATCHED_PINNED_GB", "").strip()
        ranks = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        self.budget = float(budget) * 1e9 if budget else _memory_limit() / 2 / ranks

    def empty(self, *shape):
        """An uninitialized float32 host field."""
        if self.cudart is None:
            return torch.empty(*shape)
        size = math.prod(shape) * 4
        with self.lock:
            free = sorted((self.blocks[p][0].numel() * 4, p) for p, (tensor, idle) in self.blocks.items()
                          if _use_count(tensor) == idle)
            for bytes_, pointer in free:
                if size <= bytes_ <= size * 5 // 4:
                    return self.blocks[pointer][0][:size // 4].view(shape)
            held = sum(tensor.numel() * 4 for tensor, _ in self.blocks.values())
            while free and held + size > self.budget:
                bytes_, pointer = free.pop()
                if torch.cuda.cudart().cudaHostUnregister(pointer) != 0:
                    continue        # still registered: its mapping must stay
                del self.blocks[pointer]
                held -= bytes_
            if held + size > self.budget or not self.registering:
                return torch.empty(*shape)
            tensor = torch.frombuffer(mmap.mmap(-1, size), dtype=torch.float32)
            self._place(tensor.data_ptr(), shape)
            tensor.zero_()      # faults the pages in on torch's CPU threads; registering then only pins them
            code = torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), size, 0)
            if code != 0:
                self.registering = False
                warnings.warn(f"cudaHostRegister of a {size / 1e9:.1f} GB host field failed ({code}): this field and "
                              "every new one pageable")
                return tensor.view(shape)
            self.blocks[tensor.data_ptr()] = (tensor, _use_count(tensor))
            return tensor.view(shape)

    def place(self, step, nodes):
        """Put a new field's depth batches (of `step`) on the NUMA nodes of the GPUs that run them, `nodes` in the
        pool's device order; interleaved if a node is unknown or all are the same."""
        self.layout = (step, list(nodes)) if None not in nodes and len(set(nodes)) > 1 else None

    def _place(self, address, shape):
        size, page = math.prod(shape) * 4, mmap.PAGESIZE
        if self.layout is None or len(shape) != 4:
            _mbind(address, size, self.nodes, _MPOL_INTERLEAVE)
            return
        step, nodes = self.layout
        channels, depth, plane = shape[0], shape[1], shape[2] * shape[3] * 4
        starts = [d for d in range(0, depth, step)]
        groups = []     # (first depth, node) where the owner changes
        for d in starts:
            node = nodes[owner(d, depth, step, len(nodes))]
            if not groups or groups[-1][1] != node:
                groups.append((d, node))
        for c in range(channels):
            for i, (d, node) in enumerate(groups):
                end = groups[i + 1][0] if i + 1 < len(groups) else depth
                first = (c * depth + d) * plane // page * page
                last = (c * depth + end) * plane // page * page if (c, end) != (channels - 1, depth) else size
                _mbind(address + first, last - first, [node], _MPOL_PREFERRED)

    def __del__(self):
        # a mapping must not be unmapped while registered: a later one at its address would fail to register (at
        # interpreter exit the CUDA runtime may be gone already, and the process's mappings with it)
        for pointer in list(getattr(self, "blocks", {})):
            try:
                torch.cuda.cudart().cudaHostUnregister(pointer)
            except Exception:
                pass

    def rows(self, view):
        """(rows, width, pitch) in bytes of `view` as equal rows of contiguous bytes in a pinned field, else None."""
        if self.cudart is None or view.numel() == 0 or view.untyped_storage().data_ptr() not in self.blocks:
            return None
        size = view.element_size()
        dims = [(n, s) for n, s in zip(view.shape, view.stride()) if n != 1]
        width, i = size, len(dims)
        while i and dims[i - 1][1] * size == width:
            width *= dims[i - 1][0]
            i -= 1
        if not i:
            return (1, width, width) if width <= self.MAX_PITCH else None
        rows, pitch = dims[i - 1]
        for n, s in reversed(dims[:i - 1]):
            if s != pitch * rows:
                return None
            rows *= n
        return (rows, width, pitch * size) if pitch * size <= self.MAX_PITCH else None

    def copy(self, destination, destination_pitch, source, source_pitch, width, rows, kind, stream):
        """cudaMemcpy2DAsync on `stream`."""
        code = self.cudart.cudaMemcpy2DAsync(destination, destination_pitch, source, source_pitch, width, rows, kind,
                                             ctypes.c_void_p(stream.cuda_stream))
        if code != 0:
            raise RuntimeError(f"cudaMemcpy2DAsync failed with CUDA error {code}")


HOST = _HostFields()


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
        # each GPU its own equal run of consecutive batches (owner: the host fields' pages of a depth pass's batches are
        # on its NUMA node), and a GPU whose queue is empty takes from the others
        devices = list(self.replicas)
        queues = {device: queue.Queue() for device in devices}
        for start in range(0, total, step):
            queues[devices[owner(start, total, step, len(devices))]].put((start, min(start + step, total)))
        lock = threading.Lock()
        pending = [sum(q.qsize() for q in queues.values())]
        # the work queued on each GPU's current stream before the run (device fields: uploads, zeroed or accumulated
        # cotangents) comes before the workers' streams read it
        queued = {device: torch.cuda.current_stream(device).record_event() for device in devices
                  if torch.device(device).type == "cuda"}

        def take(device):
            for source in [device] + [d for d in devices if d != device]:
                try:
                    return queues[source].get_nowait()
                except queue.Empty:
                    pass
            return None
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
            finally:
                # no copy into or out of a host field outlives the run (the pool hands out fields nothing references)
                if (device, slot) in self.slots:
                    for stream in self.slots[device, slot][::2]:
                        try:
                            stream.synchronize()
                        except RuntimeError:
                            pass

        def serve(device, slot):
            replica = self.replicas[device]
            gpu = torch.device(device).type == "cuda"
            if gpu and (device, slot) not in self.slots:
                # (compute stream, staging, copy-out stream: to_host_many)
                self.slots[device, slot] = (torch.cuda.Stream(device), _Staging(), torch.cuda.Stream(device))
            stream, _WORKER.staging, _WORKER.out = self.slots[device, slot] if gpu else (None, None, None)
            if gpu:
                stream.wait_event(queued[device])

            def wait():
                stream.synchronize()
                _WORKER.out.synchronize()
            # grad and autocast modes are per thread
            with torch.no_grad(), precision_context(device, self.precision), \
                    (torch.cuda.stream(stream) if gpu else contextlib.nullcontext()):
                while True:
                    with lock:
                        if failures or pending[0] == 0:
                            return
                    task = take(device)
                    if task is None:
                        time.sleep(0.01)
                        continue
                    a, b = task
                    tasks = queues[device]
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
                            stream.synchronize()      # the staged inputs of its last batch are free
                            _WORKER.staging.next = 0
                        work(replica, device, a, b)
                    except RuntimeError as exception:
                        if not _is_out_of_memory(exception) or ordered:
                            with lock:
                                failures.append(exception)
                            return
                        del exception
                        if gpu:
                            # the failed batch's copies into host fields finish before another worker takes its range
                            wait()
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
        # FFNO_BATCHED_DEVICE_FIELDS=1: the hidden fields in the memory of the one GPU (a rank of a multi-rank service
        # holds its x-slab there), not in host RAM; block checkpoints and the kept VJP forward pass stay in host RAM
        self.field_device = None
        if os.environ.get("FFNO_BATCHED_DEVICE_FIELDS", "0").strip() not in ("", "0"):
            if len(self.devices) != 1 or torch.device(self.devices[0]).type != "cuda":
                raise ValueError("FFNO_BATCHED_DEVICE_FIELDS needs one CUDA device per backend")
            self.field_device = torch.device(self.devices[0])
        # FFNO_BATCHED_STREAMS: worker threads (CUDA streams) per GPU
        self.pool = _GPUPool(model, self.devices, precision, int(os.environ.get("FFNO_BATCHED_STREAMS", "2")))
        HOST.place(self.chunk_depth, [gpu_node(device) for device in self.devices])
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
        from ffno.service.batched_derivatives import _Stream, _Value, _placed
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
        output = passes.network(_Stream(self, 'forward'), _Value(_placed(self, (features - self.mean_x) / self.std_x)),
                                _Value(_placed(self, z[None])), _Value(_placed(self, depth_weights(z[None, None])[0])),
                                float(dx), float(dy), linear=False, after_block=done).data.cpu()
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
