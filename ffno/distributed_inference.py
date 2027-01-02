import os

import torch
import torch.autograd.forward_ad as fwAD
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn as nn
import torch.nn.functional as F

import distributed_bridge.partition as _bridge_partition

from ffno.models.ffno_model import SpectralConv2dFull as SpectralConv2dFull3D
from ffno.models.ffno_model import FFNOBlock3dBalanced, HeightSpectralConv, depth_weights, as_reduced_input, at_least_float32, float32_mlp, spectral_wavenumbers

try:
    from ffno.config import DEBUG_DIST_INFERENCE
except Exception:
    DEBUG_DIST_INFERENCE = False


def is_dist():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    return dist.get_rank() if is_dist() else 0


def get_world_size():
    return dist.get_world_size() if is_dist() else 1


def debug_dist_inference_enabled():
    return bool(DEBUG_DIST_INFERENCE)


def debug_progress(progress_label, message):
    if (
        debug_dist_inference_enabled()
        and get_rank() == 0
        and progress_label is not None
    ):
        print(f"[{progress_label}] {message}", flush=True)


# The batched mode of the FSDP route: a step whose working tensors on the rank's slab would not fit in this fraction of
# the device's free memory runs over the slab a few levels (or, the height operator, rows) at a time; one that fits runs
# in one pass. FREE_MEMORY_BYTES, when set, stands in for the device's free memory (tests).
DEVICE_MEMORY_FRACTION = 0.7
FREE_MEMORY_BYTES = None

# Give the caching allocator's unused blocks back to the device after the large steps, so a small GPU (a 16 GB T4)
# fits the next one. On a large GPU this only costs a cudaMalloc and cudaFree per block on every layer (~half of an
# FFNO service call's wall time on a GH200), so the FFNO service turns it off: free_device_memory counts the cache as
# free, and the passes are sized the same either way.
RELEASE_CACHE = True


def release_cache(x):
    if RELEASE_CACHE and x.is_cuda:
        torch.cuda.empty_cache()


def free_device_memory(device):
    """Bytes the caching allocator can still hand out on device (free memory plus its own unused cache); None, no
    limit, off the GPU, except on the CPU ranks of the FFNO service (FFNO_FSDP_DEVICE=cpu): this rank's share of the
    host's available memory, at most FFNO_FSDP_CPU_MEMORY_GB when that is set."""
    if FREE_MEMORY_BYTES is not None:
        return FREE_MEMORY_BYTES
    if device.type == "cpu" and os.environ.get("FFNO_FSDP_DEVICE") == "cpu":
        with open("/proc/meminfo") as meminfo:
            available = next(int(line.split()[1]) * 1024 for line in meminfo if line.startswith("MemAvailable:"))
        share = available // int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        cap = os.environ.get("FFNO_FSDP_CPU_MEMORY_GB")
        return share if cap is None else min(share, int(float(cap) * 2**30))
    if device.type != "cuda":
        return None
    free, _ = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def depth_chunk(x, copies):
    """Levels of x [B, C, D, H, W] per pass of a step that holds `copies` tensors of the size of its input: all D
    when they fit in DEVICE_MEMORY_FRACTION of the free device memory. A step with a collective in every pass takes
    the smallest over the ranks (DistributedSpectralConv2dFull._layout)."""
    depth = x.shape[2]
    chunk = depth
    free = free_device_memory(x.device)
    if free is not None:
        # bfloat16 slabs still pass through float32 working tensors (FFTs, normalisation statistics)
        per_level = copies * x[:, :, :1].numel() * max(x.element_size(), 4)
        chunk = int(max(1, min(depth, DEVICE_MEMORY_FRACTION * free // per_level)))
    return chunk


def depth_spans(depth, chunk):
    return [(a, min(a + chunk, depth)) for a in range(0, depth, chunk)]


def block_depth_weights(block, z_scale):
    """depth_weights for the block's GroupNorms (DepthWeightedGroupNorm)."""
    return depth_weights(z_scale)


def partition_range(n, rank=None, world_size=None):
    """distributed_bridge.partition_range, by default for this rank of the default process group."""
    rank = get_rank() if rank is None else rank
    world_size = get_world_size() if world_size is None else world_size
    return _bridge_partition.partition_range(n, rank, world_size)


def partition_sizes(n, world_size=None):
    """distributed_bridge.partition_sizes, by default for the default process group."""
    return _bridge_partition.partition_sizes(n, get_world_size() if world_size is None else world_size)


def _to_spacing_value(spacing):
    if isinstance(spacing, (float, int)):
        return float(spacing)
    if torch.is_tensor(spacing):
        if spacing.numel() != 1:
            raise ValueError("spacing must be scalar.")
        # .item() waits for the device; every spectral pass of a forward gets the same tensor, so it is read once
        value = getattr(spacing, "_spacing_value", None)
        if value is None:
            value = float(spacing.detach().item())
            spacing._spacing_value = value
        return value
    raise TypeError(f"Unsupported spacing type: {type(spacing)}")


def _dual_parts(tensor):
    """(primal, tangent) of a forward-mode AD dual tensor; the tangent is None for an ordinary tensor."""
    unpacked = fwAD.unpack_dual(tensor)
    return unpacked.primal, unpacked.tangent


def _linear_collective(operation, tensor):
    """Apply a linear communication step to a dual tensor: to its primal and to its tangent separately.

    The collectives and the halo exchange are autograd Functions without forward-mode rules; being linear, the
    tangent goes through the same exchange. Every rank holds a dual during a JVP, so the calls stay matched.
    """
    primal, tangent = _dual_parts(tensor)
    if tangent is None:
        return operation(tensor)
    return fwAD.make_dual(operation(primal), operation(tangent))


def _as_dist_tensor(tensor):
    if tensor.is_complex():
        return torch.view_as_real(tensor)
    return tensor


def _empty_dist_tensor(shape, *, device, dtype):
    tensor = torch.empty(shape, device=device, dtype=dtype)
    return tensor, _as_dist_tensor(tensor)


def _p2p_exchange(inputs, outputs):
    """Send inputs[r] to rank r and receive outputs[r] from it, point to point."""
    rank = get_rank()
    operations = []
    for peer, (send, receive) in enumerate(zip(inputs, outputs)):
        if peer == rank:
            receive.copy_(send)
        else:
            operations += [dist.P2POp(dist.isend, send, peer), dist.P2POp(dist.irecv, receive, peer)]
    if operations:
        for request in dist.batch_isend_irecv(operations):
            request.wait()


class _P2PAllToAll(torch.autograd.Function):
    """all_to_all for gloo (the CPU service ranks), whose own all_to_all needs pieces of equal size and the slabs are
    not; its backward is the reverse exchange."""

    @staticmethod
    def forward(ctx, output_shapes, *inputs):
        ctx.input_shapes = [value.shape for value in inputs]
        ctx.output_shapes = list(output_shapes)
        outputs = [torch.empty(shape, device=inputs[0].device, dtype=inputs[0].dtype) for shape in output_shapes]
        _p2p_exchange([value.contiguous() for value in inputs], outputs)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grads):
        reference = next(g for g in grads if g is not None)
        grads = [torch.zeros(o, dtype=reference.dtype, device=reference.device) if g is None else g.contiguous()
                 for g, o in zip(grads, ctx.output_shapes)]
        grad_inputs = [torch.empty(shape, device=reference.device, dtype=reference.dtype) for shape in ctx.input_shapes]
        _p2p_exchange(grads, grad_inputs)
        return (None, *grad_inputs)


def _all_to_all_tensor_list(input_list, output_shapes, concat_dim=None):
    if not is_dist():
        return input_list[0] if concat_dim is not None else [input_list[0]]

    world_size = get_world_size()

    parts = [_dual_parts(value) for value in input_list]
    if any(tangent is not None for _, tangent in parts):
        primals = [primal for primal, _ in parts]
        tangents = [torch.zeros_like(primal) if tangent is None else tangent for primal, tangent in parts]
        out_primal = _all_to_all_tensor_list(primals, output_shapes, concat_dim)
        out_tangent = _all_to_all_tensor_list(tangents, output_shapes, concat_dim)
        if concat_dim is not None:
            return fwAD.make_dual(out_primal, out_tangent)
        return [fwAD.make_dual(p, t) for p, t in zip(out_primal, out_tangent)]

    if len(input_list) != world_size or len(output_shapes) != world_size:
        raise ValueError(
            f"Expected {world_size} tensors/shapes, got "
            f"{len(input_list)} tensors and {len(output_shapes)} shapes."
        )

    # The previous hand-written P2P ring was correct in no-grad prediction but
    # severed autograd at every distributed FFT transpose.  The functional
    # collective supplies the reverse all-to-all needed by the FFNO VJP.
    reference = input_list[0]
    is_complex = reference.is_complex()
    input_dist = [
        (_as_dist_tensor(value.contiguous()) if is_complex else value.contiguous())
        for value in input_list
    ]
    output_dist = []
    for shape in output_shapes:
        real_shape = tuple(int(s) for s in shape) + ((2,) if is_complex else ())
        output_dist.append(torch.empty(
            real_shape,
            device=reference.device,
            dtype=reference.real.dtype if is_complex else reference.dtype,
        ))
    if dist.get_backend() == "gloo":
        received = list(_P2PAllToAll.apply([value.shape for value in output_dist], *input_dist))
    else:
        received = list(dist_nn.all_to_all(output_dist, input_dist))
    output_list = (
        [torch.view_as_complex(value) for value in received]
        if is_complex
        else received
    )

    if concat_dim is not None:
        out = torch.cat(output_list, dim=concat_dim)
        del output_list
        return out
    return output_list


class DistributedGroupNorm(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.num_groups = source.num_groups
        self.num_channels = source.num_channels
        self.eps = source.eps
        self.affine = source.affine
        if source.affine:
            self.weight = source.weight
            self.bias = source.bias
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x, w=None):
        """w: depth_weights [B, 1, D, H, W] of the local slab for a DepthWeightedGroupNorm, whose
        statistics weight each level by the height it stands for; None for a plain GroupNorm."""
        if not is_dist() and w is None:
            return F.group_norm(
                x,
                self.num_groups,
                self.weight,
                self.bias,
                self.eps,
            )

        b, c = x.shape[:2]
        if c != self.num_channels:
            raise ValueError(f"Expected {self.num_channels} channels, got {c}")

        group = lambda t: t.reshape(b, self.num_groups, c // self.num_groups, *t.shape[2:])   # noqa: E731
        reduce_dims = tuple(range(2, x.ndim + 1))
        spans = depth_spans(x.shape[2], depth_chunk(x, 3))        # the batched mode: statistics, then values, by levels
        local_sum = local_sq = local_count = 0
        for a, z in spans:
            xg = at_least_float32(group(x[:, :, a:z]))            # statistics in float32 for a bfloat16 model too
            if w is None:
                local_sum = local_sum + xg.sum(dim=reduce_dims, keepdim=True)
                local_sq = local_sq + (xg * xg).sum(dim=reduce_dims, keepdim=True)
                local_count = local_count + xg[0, 0].numel()
            else:
                wg = w[:, :, a:z].unsqueeze(1)                      # [B, 1, 1, levels, H, W]
                local_sum = local_sum + (wg * xg).sum(dim=reduce_dims, keepdim=True)
                local_sq = local_sq + (wg * xg * xg).sum(dim=reduce_dims, keepdim=True)
                local_count = local_count + wg.sum(dim=reduce_dims, keepdim=True) * xg.shape[2]
        if w is None:
            local_count = torch.tensor(local_count, device=x.device, dtype=torch.promote_types(x.dtype, torch.float32))

        if is_dist():
            # one all-reduce for the three statistics (a JVP: primal and tangent; a VJP's backward: one more)
            reduce_sum = lambda t: dist_nn.all_reduce(t, op=dist.ReduceOp.SUM)
            statistics = torch.stack([local_sum, local_sq, local_count.expand_as(local_sum)])
            local_sum, local_sq, local_count = _linear_collective(reduce_sum, statistics).unbind(0)

        mean = local_sum / local_count
        var = local_sq / local_count - mean * mean
        inverse = torch.rsqrt(var.clamp_min(0.0) + self.eps)

        def normalized(part):
            y = ((at_least_float32(group(part)) - mean) * inverse).reshape_as(part)
            if self.affine:
                y = y * at_least_float32(self.weight).view(1, -1, *([1] * (x.ndim - 2)))
                y = y + at_least_float32(self.bias).view(1, -1, *([1] * (x.ndim - 2)))
            return as_reduced_input(y, part)

        if len(spans) == 1:
            return normalized(x)
        return torch.cat([normalized(x[:, :, a:z]) for a, z in spans], dim=2)


class ChunkedHeightSpectralConv(nn.Module):
    """HeightSpectralConv on the local H slab, a few rows of columns at a time when its mode spectra ([B, C, M, rows,
    W], several of them at once) would not fit in the free device memory. The operator acts on each column alone, so the
    chunks give the same result. budget (bytes for the spectra) overrides the free memory.

    The periodic length comes from the tallest column over every rank, as on one device. It and whether the slab's
    columns share their heights are read once per heights tensor (_height_layout); every block gets the same one."""

    def __init__(self, source, budget=None):
        super().__init__()
        self.source = source
        self.budget = budget
        self.progress_label = None

    def forward(self, x, z_scale):
        span, shared = _height_layout(z_scale)
        if z_scale.ndim == 4:
            z_scale = z_scale.unsqueeze(1)
        b, c, _, h, w = x.shape
        box = self.source.box_for_span(span)
        modes = box[1].numel()                                     # more than source.modes for columns over L / 2
        per_row = 8 * b * c * modes * w * x.element_size()        # the mode spectra are in the model's dtype
        budget = self.budget
        if budget is None:
            free = free_device_memory(x.device)
            # the chunks' outputs and their concatenation take two slabs of their own
            budget = float("inf") if free is None else DEVICE_MEMORY_FRACTION * free - 2 * x.numel() * x.element_size()
        rows = max(1, int(min(h, budget // per_row)))
        if rows >= h:
            return self.source(x, z_scale, box=box, shared=shared)
        debug_progress(self.progress_label, f"{h} rows in chunks of {rows}")
        return torch.cat([self.source(x[:, :, :, i:i + rows], z_scale[:, :, :, i:i + rows], box=box, shared=shared)
                          for i in range(0, h, rows)], dim=3)


def _height_layout(z_scale):
    """(span, shared) of heights z_scale [B, D, H, W] or [B, 1, D, H, W]: the tallest column's span over every rank,
    and whether the local columns all have the same heights relative to their lowest level, from one all_reduce and one
    host read. Cached on the tensor; the model hands every block the same one."""
    layout = getattr(z_scale, "_height_layout", None)
    if layout is None:
        with torch.no_grad():
            z = fwAD.unpack_dual(z_scale).primal.detach()
            z = z.unsqueeze(1) if z.ndim == 4 else z
            span = (z.amax(dim=-3) - z.amin(dim=-3)).max().float()
            if is_dist():
                dist.all_reduce(span, op=dist.ReduceOp.MAX)
            z = z - z.amin(dim=2, keepdim=True)
            shared = (z == z[..., :1, :1]).all() & (z == z[:1]).all()
            span, shared = torch.stack([span, shared.float()]).tolist()
        layout = (span, bool(shared))
        z_scale._height_layout = layout
    return layout


class DepthChunkedPointwise(nn.Module):
    """A block's path that acts on each cell alone (pw, mlp), over the local slab a few levels at a time when its working
    tensors, `copies` of its input's size, would not fit in the free device memory."""

    def __init__(self, source, copies=5):
        super().__init__()
        self.source = source
        self.copies = copies

    def forward(self, x):
        spans = depth_spans(x.shape[2], depth_chunk(x, self.copies))
        if len(spans) == 1:
            return self.source(x)
        return torch.cat([self.source(x[:, :, a:z]) for a, z in spans], dim=2)


def chunked_fuse_branches(block, x, spec, vert, chunk_depth=32, normalize=True):
    """
    Inference-only version of FFNOBlock3dBalanced._fuse_branches, over depth in chunks: the gate and the fusion act on
    each cell alone, but their concatenations with 3*width and 2*width channels exceed a 16 GB T4 on full 384^3 slabs.
    """
    depth = x.shape[2]
    fused = None                                   # filled in place, so no chunk list and concatenation on top of it

    for d0 in range(0, depth, chunk_depth):
        d1 = min(d0 + chunk_depth, depth)
        x_h, spec_h, vert_h = x[:, :, d0:d1], spec[:, :, d0:d1], vert[:, :, d0:d1]

        gates = block.branch_gate(torch.cat([x_h, spec_h, vert_h], dim=1))
        spec_gate, vert_gate = gates.chunk(2, dim=1)
        spec_mix = spec_h * spec_gate
        vert_mix = vert_h * vert_gate
        del gates, spec_gate, vert_gate, x_h, spec_h, vert_h

        fused_h = block.fuse(torch.cat([spec_mix, vert_mix], dim=1))
        fused_h = fused_h + 0.5 * (spec_mix + vert_mix)
        if fused is None:
            fused = fused_h.new_empty(fused_h.shape[0], fused_h.shape[1], depth, *fused_h.shape[3:])
        fused[:, :, d0:d1] = fused_h
        del spec_mix, vert_mix, fused_h

        release_cache(x)

    if normalize:
        fused = block.act(block.norm_fuse(fused))
    return fused


class DistributedSpectralConv2dFull(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.progress_label = None

    def _progress(self, message):
        debug_progress(self.progress_label, message)

    def forward(self, x, dx, dy):
        return self._spans(x, dx, dy, core_only=False)

    def core(self, x, dx, dy):
        """The source's core (SpectralConv2dFull.core) on the gated slab x, the transposes over the ranks."""
        return self._spans(x, dx, dy, core_only=True)

    def _spans(self, x, dx, dy, core_only):
        if not is_dist():
            return self.source.core(x, dx, dy) if core_only else self.source(x, dx, dy)
        h_chunks, chunk = self._layout(x)
        # each level is transformed and mixed on its own: the batched mode runs the transposes a few levels at a time
        spans = depth_spans(x.shape[2], chunk)
        if len(spans) == 1:
            return self._levels(x, dx, dy, h_chunks, core_only)
        self._progress(f"{x.shape[2]} levels in {len(spans)} passes")
        return torch.cat([self._levels(x[:, :, a:z], dx, dy, h_chunks, core_only) for a, z in spans], dim=2)

    @staticmethod
    def _layout(x):
        """Every rank's H slab size and the levels per pass (the smallest depth_chunk over the ranks), from one
        all_gather and one host read: each read of a device value waits for the queued work."""
        local = torch.tensor([x.shape[3], depth_chunk(x, 8)], device=x.device, dtype=torch.int64)
        gathered = [torch.empty_like(local) for _ in range(get_world_size())]
        dist.all_gather(gathered, local)
        layout = torch.stack(gathered).tolist()
        return [h for h, _ in layout], min(levels for _, levels in layout)

    def _levels(self, x, dx, dy, h_chunks, core_only=False):
        b, c, d, h_local, w = x.shape
        rank = get_rank()
        world_size = get_world_size()
        h_global = sum(h_chunks)

        dx = _to_spacing_value(dx)
        dy = _to_spacing_value(dy)

        # Create the cuBLAS handle before the large spectral work buffers fill
        # the device. Otherwise the small freq_mlp call can fail at cublasCreate.
        if torch.cuda.is_available() and x.is_cuda:
            _ = float32_mlp(self.source.freq_mlp, torch.zeros(1, 4, device=x.device, dtype=torch.float32))

        if not core_only:
            self._progress("input gate")
            x = self.source.gated(x)

        self._progress("rfft over W")
        dtype = x.dtype                                     # no bfloat16 FFT: the spectra are complex64
        x_w = torch.fft.rfft(at_least_float32(x), dim=-1)
        wf = x_w.shape[-1]
        wf_chunks = partition_sizes(wf, world_size)
        wf_start, wf_stop = partition_range(wf, rank, world_size)
        wf_local = wf_stop - wf_start

        self._progress("all-to-all H -> frequency slabs")
        to_wf_owner = [chunk.contiguous() for chunk in torch.split(x_w, wf_chunks, dim=-1)]
        from_h_owner_shapes = [
            (b, c, d, h_chunks[src], wf_local)
            for src in range(world_size)
        ]
        x_w = _all_to_all_tensor_list(
            to_wf_owner,
            from_h_owner_shapes,
            concat_dim=3,
        )
        del to_wf_owner

        self._progress("fft over H")
        x_ft = torch.fft.fft(x_w, dim=-2)
        del x_w
        release_cache(x)

        k_h, k_w = spectral_wavenumbers(h_global, w, dx, dy, x.device)
        k_h, k_w = k_h[:, wf_start:wf_stop], k_w[:, wf_start:wf_stop]

        self._progress("spectral channel mix")
        out = self.source.mix_spectrum(x_ft, self.source.k_features(k_h, k_w))
        del x_ft, k_h, k_w
        self._progress("ifft over H")
        out = torch.fft.ifft(out, dim=-2)

        self._progress("all-to-all frequency -> H slabs")
        out_channels = out.shape[1]
        to_h_owner = [chunk.contiguous() for chunk in torch.split(out, h_chunks, dim=3)]
        del out
        release_cache(x)
        from_wf_owner_shapes = [
            (b, out_channels, d, h_local, wf_chunks[src])
            for src in range(world_size)
        ]
        out_w = _all_to_all_tensor_list(
            to_h_owner,
            from_wf_owner_shapes,
            concat_dim=-1,
        )
        del to_h_owner

        self._progress("irfft over W")
        y = torch.fft.irfft(out_w, n=w, dim=-1).to(dtype)
        del out_w
        if not core_only:
            self._progress("post mix")
            y = self.source.post(y)
        self._progress("done")
        return y


def _replace_modules(parent):
    for name, child in list(parent.named_children()):
        if isinstance(child, SpectralConv2dFull3D):
            setattr(parent, name, DistributedSpectralConv2dFull(child))
            continue

        if isinstance(child, HeightSpectralConv):
            setattr(parent, name, ChunkedHeightSpectralConv(child))
            continue

        if isinstance(child, FFNOBlock3dBalanced):
            child.pw = DepthChunkedPointwise(child.pw)
            child.mlp = DepthChunkedPointwise(child.mlp)

        if isinstance(child, nn.GroupNorm):
            setattr(parent, name, DistributedGroupNorm(child))
            continue

        _replace_modules(child)


def enable_distributed_inference(model):
    """The FSDP route's modules, for a model split over the ranks in H slabs. The GroupNorms
    take the slab's depth_weights (block_depth_weights). In the batched mode, the spectral branch, the GroupNorms and the
    pointwise paths run over a few levels at a time, and HeightSpectralConv over a few rows, whenever a step would not fit
    in the device's free memory in one pass (depth_chunk)."""
    _replace_modules(model)
    return model
