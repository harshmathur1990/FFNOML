"""FFNO3D as passes, the one definition of the network the services run.

A pass is every local layer between two GroupNorms: a function of a batch of its input fields (and of the statistics
of the normalization it applies) that returns its output fields and the moment sums of the next normalization. The
moments' algebra (_statistics) runs between passes on small tensors in double. Each GroupNorm weights levels by
depth_weights, as DepthWeightedGroupNorm does; a block is six passes:

    spectral   x -> spec, moments(spec)                         depth planes (the 2D FFT needs whole planes)
    vertical   x, z -> vert, moments(vert)                      columns (HeightSpectralConv acts on each column)
    fusion     x, norm(spec), norm(vert) -> fused, moments
    pointwise  x1 = x + a*act(norm(fused)); pw(x1), moments
    mlp        x2 = x1 + b*norm(pw); mlp(x2), moments
    residual   x3 = x2 + c*norm(mlp)

An executor that keeps the fields in host RAM (run.recompute) stores neither pw nor mlp: the next pass recomputes them
from x1 and x2, which it reads anyway (four fewer field transfers per block, the same values).

An executor runs them (`run` below): the streamed one (batched_derivatives._Stream) over batches of host fields, with
its own forward-mode and reverse-mode bookkeeping; the eager one (Eager) on whole tensors, where autograd and
forward-mode AD apply directly. `run` provides:

    segment(function, fields, smalls, channels, axis, collective) -> (outputs, reductions)
    small(function, *inputs) -> outputs
    template            a model instance (constants: groups, eps, residual weights)
    width, levels       hidden and output channels
    std_y, mean_y       the output normalization, (levels, 1, 1, 1)
    spectral_core(module, x, dx, dy), vertical_core(replica, index, x, z)    the cores of the two global operators
                                                                            on a batch

Both global operators are post(core(gated(x))): the gate and post are pointwise, the core is linear and non-local
(SpectralConv2dFull.core, HeightSpectralConv.core). The passes apply the gate and post themselves and leave the core to
the executor.

`function(replica, fields, smalls)` receives batches [1, C, D, H, W] of the fields (the weights and heights [1, 1, ...])
and the smalls on the batch's device; `replica` is the model on that device.
"""
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from ffno.models.ffno_model import _to_spacing_value, as_reduced_input, at_least_float32, spectral_wavenumbers

LOG10_POPULATION_LIMIT = 37.0

# the products linear in each operand: convolutions (input, weight; the bias belongs to the primal only), matrix products
# and einsum
_CONVOLUTIONS = {F.conv1d, F.conv2d, F.conv3d, torch.conv1d, torch.conv2d, torch.conv3d}
_PRODUCTS = {torch.matmul, torch.Tensor.matmul, torch.Tensor.__matmul__, torch.mm, torch.bmm, torch.Tensor.mm,
             torch.Tensor.bmm}


class split_dual_products(TorchFunctionMode):
    """Forward-mode AD of the network's products with one dual operand (the frozen weights, the mesh matrices and the
    spectral gates carry no tangent): the product of the primal and the product of the tangent, the layer's own call
    twice. PyTorch's rule for a convolution or matrix product makes three products there, not two (the frozen operand's
    term too), a third of a JVP's linear work. Anything else, or two dual operands, goes to PyTorch's rule. Thread-local:
    enter it in the thread that runs the passes."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in _CONVOLUTIONS:
            (x, weight, *rest), bias = args, kwargs.pop("bias", None)
            if rest:
                bias, rest = rest[0], rest[1:]
            p, t = _dual(x)
            if t is not None and _dual(weight)[1] is None and (bias is None or _dual(bias)[1] is None):
                return fwAD.make_dual(func(p, weight, bias, *rest, **kwargs), func(t, weight, None, *rest, **kwargs))
            return func(x, weight, bias, *rest, **kwargs)
        if func in _PRODUCTS and len(args) == 2 and not kwargs:
            (a, at), (b, bt) = _dual(args[0]), _dual(args[1])
            if (at is None) != (bt is None):
                return fwAD.make_dual(func(a, b), func(at, b) if bt is None else func(a, bt))
        elif func is torch.einsum and isinstance(args[0], str):
            operands = args[1:] if len(args) > 2 or not isinstance(args[1], (list, tuple)) else tuple(args[1])
            parts = [_dual(o) for o in operands]
            duals = [i for i, (_, t) in enumerate(parts) if t is not None]
            if len(duals) == 1:
                primals = [p for p, _ in parts]
                tangents = list(primals)
                tangents[duals[0]] = parts[duals[0]][1]
                return fwAD.make_dual(torch.einsum(args[0], *primals), torch.einsum(args[0], *tangents))
        return func(*args, **kwargs)


def _dual(value):
    if not isinstance(value, torch.Tensor):
        return value, None
    unpacked = fwAD.unpack_dual(value)
    return unpacked.primal, unpacked.tangent


def linear_populations(log10_populations):
    """10^log10 n, within what the service's float32 can hold. Far from its training data the FFNO can predict 10^45; synthesis then scales such a cell's levels to what rho holds."""
    return torch.pow(10.0, log10_populations.clamp(-LOG10_POPULATION_LIMIT, LOG10_POPULATION_LIMIT))


def plane_sums(values):
    """values [G, ...] summed over all but the first axis, in double: each plane (the last two axes) in float32, the
    plane sums in double, as accurate as float64 throughout for planes of up to 10^6 points."""
    return values.sum(dim=(-2, -1)).double().flatten(1).sum(dim=1)


def moments(values, weights, groups):
    """Height-weighted sums of a batch [1, C, ...] and of its squares per group, and of the level weights [1, 1, ...]:
    float32 products, summed per plane in float32 and over the planes in double (plane_sums)."""
    v = at_least_float32(values).reshape(groups, -1, *values.shape[2:])
    wv = v * weights[0]
    return plane_sums(wv), plane_sums(wv * v), plane_sums(weights[0])


def _statistics(module, channels):
    """The GroupNorm `module`'s per-channel mean and scale (times its weight) from the sums of `moments`, in double."""
    per_group, eps = channels // module.num_groups, module.eps
    weight = module.weight.detach().double().cpu() if module.affine else None

    def statistics(total, squares, count):
        count = count * per_group
        mean = total / count
        scale = torch.rsqrt((squares / count - mean.square()).clamp_min(0) + eps)
        mean, scale = mean.repeat_interleave(per_group), scale.repeat_interleave(per_group)
        return mean, scale if weight is None else scale * weight.to(scale.device)
    return statistics


def normalized(module, x, mean, scale):
    """The GroupNorm with the statistics of _statistics: (x - mean) * scale + bias, in two kernels; in float32 and the
    result in x's dtype, as DepthWeightedGroupNorm for a bfloat16 model."""
    mean, scale = mean.view(1, -1, 1, 1, 1), scale.view(1, -1, 1, 1, 1)
    if module.affine:
        y = torch.addcmul(at_least_float32(module.bias).view(1, -1, 1, 1, 1), at_least_float32(x) - mean, scale)
    else:
        y = (at_least_float32(x) - mean) * scale
    return as_reduced_input(y, x)


def _norm(run, module, sums):
    return run.small(_statistics(module, run.width), *sums)


def lift(run, x, weights):
    """The lift (pointwise layer, GroupNorm, GELU) of the normalized features x."""
    template = run.template
    groups = template.lift[1].num_groups

    def project(r, f, _):
        y = r.lift[0](f[0].to(r.lift[0].weight.dtype))      # the features stay float32 for the head
        return (y,), moments(y, f[1], groups)
    (y,), sums = run.segment(project, (x, weights), channels=(run.width,))
    statistics = _norm(run, template.lift[1], sums)

    def activate(r, f, c):
        return (r.lift[2](normalized(r.lift[1], f[0], *c)),), ()
    (x,), _ = run.segment(activate, (y,), statistics, channels=(run.width,))
    return x


def block(run, x, z, weights, dx, dy, index, *, kept=None, keep=None):
    """Block `index` in six passes (see the module docstring). kept: the block's core outputs at this point,
    {'spectral': u_s, 'vertical': u_v} fields of the run (a linearisation): the cores then act on tangents only
    (kept_core). keep: a dict that receives those fields from this run."""
    template = run.template.blocks[index]
    layer = lambda r: r.blocks[index]
    width = (run.width,)
    groups = lambda name: getattr(template, name).num_groups
    norm = lambda name, sums: _norm(run, getattr(template, name), sums)
    alpha = {name: float(getattr(template, name).item()) for name in ('res_fused', 'res_pw', 'res_mlp')}
    kept = kept or {}
    channels = width * 2 if keep is not None else width

    def outputs(y, u):
        return (y, u) if keep is not None else (y,)

    def spectral(r, f, _):
        spec = layer(r).spec
        core = lambda g: run.spectral_core(spec, g, dx, dy)
        g = spec.gated(f[0])
        u = core(g) if len(f) == 2 else kept_core(f[2], g, core)
        y = spec.post(u)
        return outputs(y, u), moments(y, f[1], groups('norm_spec'))
    fields = (x, weights) + ((kept['spectral'],) if 'spectral' in kept else ())
    (spec, *u), sums = run.segment(spectral, fields, channels=channels, collective=True)
    if keep is not None:
        keep['spectral'] = u[0]
    spec_statistics = norm('norm_spec', sums)

    def vertical(r, f, _):
        operator = layer(r).vertical
        core = lambda g: run.vertical_core(r, index, g, f[1])
        g = operator.gated(f[0], f[1][:, 0])
        u = core(g) if len(f) == 3 else kept_core(f[3], g, core)
        y = operator.post(u)
        return outputs(y, u), moments(y, f[2], groups('norm_vert'))
    fields = (x, z, weights) + ((kept['vertical'],) if 'vertical' in kept else ())
    (vert, *u), sums = run.segment(vertical, fields, channels=channels, axis=2)
    if keep is not None:
        keep['vertical'] = u[0]
    del u
    vert_statistics = norm('norm_vert', sums)

    def fusion(r, f, c):
        b = layer(r)
        x = f[0]
        s = b.act(normalized(b.norm_spec, f[1], *c[:2]))
        v = b.act(normalized(b.norm_vert, f[2], *c[2:]))
        sg, vg = b.branch_gate(torch.cat((x, s, v), 1)).chunk(2, 1)
        s, v = s * sg, v * vg
        y = b.fuse(torch.cat((s, v), 1)) + 0.5 * (s + v)
        return (y,), moments(y, f[3], groups('norm_fuse'))
    (fused,), sums = run.segment(fusion, (x, spec, vert, weights), (*spec_statistics, *vert_statistics), channels=width)
    del spec, vert
    fused_statistics = norm('norm_fuse', sums)

    # pw = pw(x1) and hidden = mlp(x2) are pointwise layers of the pass's own input: an executor that keeps fields in
    # host RAM (run.recompute) recomputes them from x1 and x2 instead of storing and reading them back, four fewer
    # field transfers per block; the same layers on the same inputs, so the same values.
    recompute = getattr(run, 'recompute', False)

    def pointwise(r, f, c):
        b = layer(r)
        x = torch.add(f[0], b.act(normalized(b.norm_fuse, f[1], *c)), alpha=alpha['res_fused'])
        y = b.pw(x)
        return ((x,) if recompute else (x, y)), moments(y, f[2], groups('norm_pw'))
    (x, *pw), sums = run.segment(pointwise, (x, fused, weights), fused_statistics,
                                 channels=width if recompute else width * 2)
    del fused
    pw_statistics = norm('norm_pw', sums)

    def mlp(r, f, c):
        b = layer(r)
        x = torch.add(f[0], normalized(b.norm_pw, b.pw(f[0]) if recompute else f[1], *c), alpha=alpha['res_pw'])
        y = b.mlp(x)
        return ((x,) if recompute else (x, y)), moments(y, f[-1], groups('norm_mlp'))
    (x, *hidden), sums = run.segment(mlp, (x, *pw, weights), pw_statistics, channels=width if recompute else width * 2)
    del pw
    mlp_statistics = norm('norm_mlp', sums)

    def residual(r, f, c):
        b = layer(r)
        y = b.mlp(f[0]) if recompute else f[1]
        return (torch.add(f[0], normalized(b.norm_mlp, y, *c), alpha=alpha['res_mlp']),), ()
    (x,), _ = run.segment(residual, (x, *hidden), mlp_statistics, channels=width)
    return x


def head(run, x, features, *, linear=True):
    """Populations from the last hidden field and the normalized features: linear [m^-3], or log10 (linear=False)."""
    def project(r, f, _):
        x, inputs = f
        log = r.head_output(r._proj2(r.act(r.proj1(x))), inputs) * run.std_y.to(x.device)[None] + run.mean_y.to(x.device)[None]
        return ((linear_populations(log) if linear else log),), ()
    (y,), _ = run.segment(project, (x, features), channels=(run.levels,))
    return y


def kept_core(kept, gated, core):
    """A core's output at a kept linearisation point (the heights constant): the kept primal output; for a JVP, the core
    (linear) applied to the gated input's tangent alone; for a VJP, the core's adjoint applied to the output's
    cotangent in the backward pass (_KeptCore)."""
    if torch.is_grad_enabled() and gated.requires_grad:
        return _KeptCore.apply(gated, kept, core)
    _, tangent = _dual(gated)
    return kept if tangent is None else fwAD.make_dual(kept, core(tangent))


class _KeptCore(torch.autograd.Function):
    """kept, with the gradient of core(gated): the core is linear, so its adjoint is autograd's backward through the
    core at any input; it runs at zeros of the gated input's shape, in the backward pass only."""

    @staticmethod
    def forward(ctx, gated, kept, core):
        ctx.core, ctx.like = core, torch.empty_like(gated, device="meta")
        return kept.view_as(kept)

    @staticmethod
    def backward(ctx, cotangent):
        with torch.enable_grad():
            zeros = torch.zeros_like(ctx.like, device=cotangent.device).requires_grad_(True)
            (gradient,) = torch.autograd.grad(ctx.core(zeros), zeros, cotangent)
        return gradient, None, None


def network(run, features, z, weights, dx, dy, *, linear=True, after_block=None, run_block=None, kept=None, keep=None):
    """The whole FFNO3D: lift, blocks and head; after_block(index, x) after each block (logging, checkpoints);
    run_block, with block's arguments, in place of block (activation checkpointing). kept: each block's kept core
    outputs (block's kept); keep: a list that receives each block's (block's keep)."""
    x = lift(run, features, weights)
    for index in range(len(run.template.blocks)):
        found = {} if keep is not None else None
        x = (run_block or block)(run, x, z, weights, dx, dy, index, kept=kept[index] if kept else None, keep=found)
        if keep is not None:
            keep.append(found)
        if after_block is not None:
            after_block(index, x)
    return head(run, x, features, linear=linear)


def spectral_by_frequency_rows(spec, x, dx, dy, weight_bytes=2 ** 30):
    """SpectralConv2dFull.forward with its core as spectral_core_by_frequency_rows."""
    return spec.post(spectral_core_by_frequency_rows(spec, spec.gated(x), dx, dy, weight_bytes))


def spectral_core_by_frequency_rows(spec, x, dx, dy, weight_bytes=2 ** 30):
    """SpectralConv2dFull.core with mix_spectrum over blocks of k_y rows: each frequency's channel mixing depends on
    that frequency alone, so this is the same operator, without the C x C x H x Wf weights of the whole plane at once
    (4.7 GB each at 504 x 504 and C = 96, more than a 16 GB GPU holds with their temporaries)."""
    _, channels, _, height, width = x.shape
    dx, dy = _to_spacing_value(dx, x), _to_spacing_value(dy, x)
    x_ft = torch.fft.rfft2(x, dim=(-2, -1))
    k_feat = spec.k_features(*spectral_wavenumbers(height, width, dx, dy, x.device))
    rows = max(1, int(weight_bytes // (4 * channels * channels * x_ft.shape[-1])))
    out = torch.empty_like(x_ft)
    for y0 in range(0, height, rows):
        out[..., y0:y0 + rows, :] = spec.mix_spectrum(x_ft[..., y0:y0 + rows, :], k_feat[y0:y0 + rows])
    del x_ft
    return torch.fft.irfft2(out, s=(height, width), dim=(-2, -1))


class Eager:
    """The passes on whole tensors of one process: autograd and forward-mode AD go through it as through FFNO3D.forward.
    `model` is the network (frozen) and `z` the heights [1, 1, D, H, W]. Options for a slab of a map split over ranks:
    reduce (a differentiable sum of a pass's moment sums over the ranks, the tuple at once), spectral_core (the distributed 2D operator's core), span (the tallest
    column's height span over every rank) and chunk(axis, fields), the levels (axis 1) or rows (axis 2) a pass takes
    at a time, None for all; a pass with a collective must take the same on every rank."""

    def __init__(self, model, z, std_y, mean_y, *, reduce=None, spectral_core=None, span=None, shared=None, chunk=None):
        self.model = self.template = model
        self.width = model.lift[0].out_channels
        self.levels = sum(model.species_levels)
        self.std_y, self.mean_y = std_y, mean_y
        self.reduce, self.chunk = reduce, chunk
        self.spectral_core = spectral_core or spectral_core_by_frequency_rows
        heights = z[:, 0].detach()
        if span is None:
            span = float((heights.amax(dim=1) - heights.amin(dim=1)).max())
        if shared is None:
            relative = heights - heights.amin(dim=1, keepdim=True)
            shared = bool((relative == relative[:, :, :1, :1]).all())
        self.boxes = [b.vertical.box_for_span(span) for b in model.blocks]
        self.shared = shared

    def vertical_core(self, replica, index, x, z):
        return replica.blocks[index].vertical.core(x, z[:, 0], box=self.boxes[index], shared=self.shared)

    def segment(self, function, fields, smalls=(), channels=(), axis=1, collective=False):
        smalls = tuple(s.float() for s in smalls)    # the statistics in float32, as the streamed executor sends them
        size = fields[0].shape[axis + 1]
        step = None if self.chunk is None else self.chunk(axis, fields)
        if step is None or step >= size:
            outputs, reductions = function(self.model, fields, smalls)
        else:
            parts = [function(self.model, [f.narrow(axis + 1, a, min(step, size - a)) for f in fields], smalls)
                     for a in range(0, size, step)]
            outputs = tuple(torch.cat([p[0][i] for p in parts], dim=axis + 1) for i in range(len(parts[0][0])))
            reductions = tuple(sum(p[1][i] for p in parts) for i in range(len(parts[0][1])))
            del parts
        if self.reduce is not None:
            reductions = self.reduce(tuple(reductions))
        return outputs, reductions

    def small(self, function, *inputs):
        return function(*inputs)
