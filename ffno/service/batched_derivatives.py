"""Streaming JVP/VJP of the whole-cube batched FFNO operator.

GPU graphs exist for one depth/column batch only. Reverse mode checkpoints block
inputs in host RAM (or a configured scratch directory) and rematerializes one block.
Volume normalization includes derivatives of its global, height-weighted moments.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import threading

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD

from ffno.service.batched_backend import on_devices, plane_sums, spectral_by_frequency_rows, to_device, to_host_many
from ffno.service.fsdp_runtime import linear_populations, Z_METRES_PER_MODEL_UNIT, VELOCITY_M_S_PER_MODEL_UNIT
from ffno.models.ffno_model import depth_weights

# Forward-mode AD has one process-wide dual level, and torch.func.jvp opens and closes it per call (in order: two threads
# in torch.func.jvp at once fail). A streamed JVP opens the level once for the whole request instead (jvp_si); every
# GPU worker thread then makes its batch's duals at that level and reads their tangents back, concurrently and without
# a lock: a batch's tensors carry only their own tangents.


@dataclass(eq=False)
class _Value:
    data: torch.Tensor
    dot: torch.Tensor | None = None
    # reverse mode: no cotangent (fixed heights); the batch graphs then keep the height operator's shared quadrature
    constant: bool = False


@dataclass(eq=False)
class _Small:
    """A small CPU tensor in double, such as a normalization's moments, with its tangent (JVP)."""
    data: torch.Tensor
    dot: torch.Tensor | None = None


class _Stream:
    """The operator as passes over the host fields, one per stretch between the global normalizations: each pass reads
    its inputs once, runs every local layer of the stretch on the batch and returns the moment sums of the next
    normalization, which is applied by the next pass. The moments' algebra runs on the CPU between passes (small)."""

    def __init__(self, backend, mode, level=None):
        # level: the dual level a JVP stream's batches use (jvp_si opens it)
        if mode == 'jvp' and level is None:
            raise ValueError('a JVP stream needs the dual level of its request (torch.autograd.forward_ad.dual_level)')
        self.backend, self.mode, self.tape, self.level = backend, mode, [], level

    def segment(self, function, fields, smalls=(), channels=(), axis=1):
        """One pass: `function(replica, fields, smalls) -> (outputs, reductions)` on batches of the host `fields` (sliced
        along `axis`, each [1, ...] on the device) with the `smalls` on every device. outputs: [1, channels[i], ...] tensors,
        stored in host fields; reductions: small tensors summed over the batches in double. Returns both as _Value/_Small."""
        backend, jvp = self.backend, self.mode == 'jvp'
        base = fields[0].data.shape[1:]
        outputs = [_Value(torch.empty(c, *base), torch.empty(c, *base) if jvp else None) for c in channels]
        totals, lock = [], threading.Lock()
        if jvp:
            for s in smalls:
                if s.dot is None:
                    s.dot = torch.zeros_like(s.data)
        constants = on_devices(*(s.data for s in smalls), *((s.dot for s in smalls) if jvp else ()))
        step = backend.chunk_depth if axis == 1 else backend.chunk_rows

        def selection(a, b):
            sl = [slice(None)] * 4
            sl[axis] = slice(a, b)
            return tuple(sl)

        def accumulate(sums):
            with lock:
                if not totals:
                    totals.extend(torch.zeros_like(s, dtype=torch.float64) for s in sums)
                for total, s in zip(totals, sums):
                    total.add_(s)

        def forward(replica, device, a, b):
            sl = selection(a, b)
            xs = [to_device(f.data[sl], device)[None] for f in fields]
            cs = list(constants(device))
            if jvp:
                # Fields without a tangent (fixed heights) enter as constants, not as zero-tangent duals: a dual height
                # makes HeightSpectralConv build per-column Fourier weights instead of the shared column's.
                xs = [x if f.dot is None else fwAD.make_dual(x, to_device(f.dot[sl], device)[None], level=self.level)
                      for x, f in zip(xs, fields)]
                # the per-device constants are shared by the threads: duals of private copies
                cs = [fwAD.make_dual(c.clone(), d, level=self.level) for c, d in zip(cs[:len(smalls)], cs[len(smalls):])]
            ys, rs = function(replica, xs, cs)
            pairs, sums = [], []
            for out, y in zip(outputs, ys):
                if jvp:
                    y, t = fwAD.unpack_dual(y, level=self.level)
                    pairs.append((out.dot[sl], torch.zeros_like(y[0]) if t is None else t[0]))
                pairs.append((out.data[sl], y[0]))
            for r in rs:
                if jvp:
                    r, t = fwAD.unpack_dual(r, level=self.level)
                    sums += [r, torch.zeros_like(r) if t is None else t]
                else:
                    sums.append(r)
            accumulate([s.double() for s in to_host_many(pairs, sums)])

        backend.pool.run(base[axis - 1], step, forward)
        reductions = ([_Small(totals[i], totals[i + 1]) for i in range(0, len(totals), 2)] if jvp
                      else [_Small(t) for t in totals])
        if self.mode == 'vjp':
            def reverse(bars):
                output_bars = [bars.get(o) for o in outputs]
                reduction_bars = [bars.get(r) for r in reductions]
                seeds = on_devices(*(r for r in reduction_bars if r is not None))
                moving = [f for f in fields if not f.constant]
                new = {f: f not in bars for f in moving}
                for f in moving:
                    if new[f]:
                        bars[f] = torch.empty_like(f.data)
                small_totals = [torch.zeros_like(s.data) for s in smalls]

                def work(replica, device, a, b):
                    sl = selection(a, b)
                    with torch.enable_grad():
                        xs = [to_device(f.data[sl], device)[None].detach().requires_grad_(not f.constant) for f in fields]
                        cs = [c.detach().requires_grad_(True) for c in constants(device)]
                        ys, rs = function(replica, xs, cs)
                        targets, gradients = [], []
                        for y, bar in zip(ys, output_bars):
                            if bar is not None and y.requires_grad:
                                targets.append(y)
                                gradients.append(to_device(bar[sl], device)[None])
                        reduction_seeds = iter(seeds(device))
                        for r, bar in zip(rs, reduction_bars):
                            if bar is not None:
                                seed = next(reduction_seeds)
                                if r.requires_grad:
                                    targets.append(r)
                                    gradients.append(seed.to(r.dtype))
                        varying = [x for x in xs if x.requires_grad] + cs
                        found = (torch.autograd.grad(targets, varying, gradients, allow_unused=True) if targets
                                 else [None] * len(varying))
                    found = iter(found)
                    # Every write after the whole batch has succeeded (OOM subdivision); a field's earlier cotangent is
                    # added on the device.
                    pairs = []
                    for f, x in zip(fields, xs):
                        if f.constant:
                            continue
                        g = next(found)
                        if new[f]:
                            pairs.append((bars[f][sl], torch.zeros_like(x[0]) if g is None else g[0]))
                        elif g is not None:
                            pairs.append((bars[f][sl], g[0] + to_device(bars[f][sl], device)))
                    small = [torch.zeros_like(c) if g is None else g for c, g in zip(cs, found)]
                    small = to_host_many(pairs, small)
                    with lock:
                        for total, s in zip(small_totals, small):
                            total.add_(s.double())

                backend.pool.run(base[axis - 1], step, work)
                for s, total in zip(smalls, small_totals):
                    bars[s] = bars[s] + total if s in bars else total
            self.tape.append((outputs + reductions, reverse))
        return outputs, reductions

    def small(self, function, *inputs):
        """`function(*inputs)` of small CPU tensors (double), between passes."""
        if self.mode == 'jvp':
            outputs = function(*(s.data if s.dot is None else fwAD.make_dual(s.data, s.dot, level=self.level)
                                 for s in inputs))
            results = []
            for y in outputs:
                y, t = fwAD.unpack_dual(y, level=self.level)
                results.append(_Small(y.detach(), torch.zeros_like(y) if t is None else t.detach()))
            return results
        results = [_Small(y.detach()) for y in function(*(s.data for s in inputs))]
        if self.mode == 'vjp':
            def reverse(bars):
                with torch.enable_grad():
                    xs = [s.data.detach().requires_grad_(True) for s in inputs]
                    ys = [(y, bars[r]) for y, r in zip(function(*xs), results) if r in bars and y.requires_grad]
                    found = torch.autograd.grad([y for y, _ in ys], xs, [b for _, b in ys], allow_unused=True)
                for s, g in zip(inputs, found):
                    if g is not None:
                        bars[s] = bars[s] + g if s in bars else g
            self.tape.append((results, reverse))
        return results

    def local(self, function, *parents, axis=1, channels=None):
        """A pointwise/depth-plane or independent-column operation, one output."""
        channels = parents[0].data.shape[0] if channels is None else channels
        (value,), _ = self.segment(lambda r, xs, _: ((function(r, *xs),), ()), parents, channels=(channels,), axis=axis)
        return value

    def backward(self, output, seed, inputs):
        bars = {output: seed}
        while self.tape:
            results, reverse = self.tape.pop()
            if any(r in bars for r in results):
                reverse(bars)
            for r in results:
                bars.pop(r, None)
        return tuple(bars[value] if value in bars else torch.zeros_like(value.data) for value in inputs)


def _moments(values, weights, groups):
    """Height-weighted sums of a batch [1, C, ...] and of its squares per group, and of the level weights [1, 1, ...]:
    float32 products, summed per plane in float32 and over the planes in double (plane_sums)."""
    v = values.reshape(groups, -1, *values.shape[2:])
    wv = v * weights[0]
    return plane_sums(wv), plane_sums(wv * v), plane_sums(weights[0])


def _statistics(module, channels):
    """The GroupNorm `module`'s per-channel mean and scale (times its weight) from the sums of _moments, in double."""
    per_group, eps = channels // module.num_groups, module.eps
    weight = module.weight.detach().double().cpu() if module.affine else None

    def statistics(total, squares, count):
        count = count * per_group
        mean = total / count
        scale = torch.rsqrt((squares / count - mean.square()).clamp_min(0) + eps)
        mean, scale = mean.repeat_interleave(per_group), scale.repeat_interleave(per_group)
        return mean, scale if weight is None else scale * weight
    return statistics


def _normalized(module, x, mean, scale):
    """The GroupNorm with the statistics of _statistics: (x - mean) * scale + bias, in two kernels."""
    mean, scale = mean.view(1, -1, 1, 1, 1), scale.view(1, -1, 1, 1, 1)
    if module.affine:
        return torch.addcmul(module.bias.view(1, -1, 1, 1, 1), x - mean, scale)
    return (x - mean) * scale


def _norm(stream, module, sums, channels):
    return stream.small(_statistics(module, channels), *sums)


def _lift(stream, x, weights):
    b = stream.backend
    template = next(iter(b.pool.replicas.values()))
    groups = template.lift[1].num_groups

    def lift(r, f, _):
        y = r.lift[0](f[0])
        return (y,), _moments(y, f[1], groups)
    (y,), sums = stream.segment(lift, (x, weights), channels=(b.width,))
    statistics = _norm(stream, template.lift[1], sums, b.width)
    (x,), _ = stream.segment(lambda r, f, c: ((r.lift[2](_normalized(r.lift[1], f[0], *c)),), ()), (y,), statistics,
                             channels=(b.width,))
    return x


def _block(stream, x, z, weights, dx, dy, index):
    """One block in six passes: spectral, vertical (columns), branch fusion, the fused residual with the pointwise layer,
    the pointwise residual with the MLP, and the MLP residual; each applies the normalization of the one before."""
    b = stream.backend
    template = next(iter(b.pool.replicas.values())).blocks[index]
    block = lambda r: r.blocks[index]
    width = (b.width,)
    groups = lambda name: getattr(template, name).num_groups
    norm = lambda name, sums: _norm(stream, getattr(template, name), sums, b.width)
    alpha = {name: float(getattr(template, name).item()) for name in ('res_fused', 'res_pw', 'res_mlp')}

    def spectral(r, f, _):
        y = spectral_by_frequency_rows(block(r).spec, f[0], dx, dy)
        return (y,), _moments(y, f[1], groups('norm_spec'))
    (spec,), sums = stream.segment(spectral, (x, weights), channels=width)
    spec_statistics = norm('norm_spec', sums)

    def vertical(r, f, _):
        y = block(r).vertical(f[0], f[1][:, 0], box=b.vertical_boxes[id(r)][index], shared=b.vertical_shared)
        return (y,), _moments(y, f[2], groups('norm_vert'))
    (vert,), sums = stream.segment(vertical, (x, z, weights), channels=width, axis=2)
    vert_statistics = norm('norm_vert', sums)

    def fusion(r, f, c):
        layer = block(r)
        x = f[0]
        s = layer.act(_normalized(layer.norm_spec, f[1], *c[:2]))
        v = layer.act(_normalized(layer.norm_vert, f[2], *c[2:]))
        sg, vg = layer.branch_gate(torch.cat((x, s, v), 1)).chunk(2, 1)
        s, v = s * sg, v * vg
        y = layer.fuse(torch.cat((s, v), 1)) + 0.5 * (s + v)
        return (y,), _moments(y, f[3], groups('norm_fuse'))
    (fused,), sums = stream.segment(fusion, (x, spec, vert, weights), (*spec_statistics, *vert_statistics), channels=width)
    del spec, vert
    fused_statistics = norm('norm_fuse', sums)

    def pointwise(r, f, c):
        layer = block(r)
        x = torch.add(f[0], layer.act(_normalized(layer.norm_fuse, f[1], *c)), alpha=alpha['res_fused'])
        y = layer.pw(x)
        return (x, y), _moments(y, f[2], groups('norm_pw'))
    (x, pw), sums = stream.segment(pointwise, (x, fused, weights), fused_statistics, channels=width * 2)
    del fused
    pw_statistics = norm('norm_pw', sums)

    def mlp(r, f, c):
        layer = block(r)
        x = torch.add(f[0], _normalized(layer.norm_pw, f[1], *c), alpha=alpha['res_pw'])
        y = layer.mlp(x)
        return (x, y), _moments(y, f[2], groups('norm_mlp'))
    (x, hidden), sums = stream.segment(mlp, (x, pw, weights), pw_statistics, channels=width * 2)
    del pw
    mlp_statistics = norm('norm_mlp', sums)

    def residual(r, f, c):
        return (torch.add(f[0], _normalized(block(r).norm_mlp, f[1], *c), alpha=alpha['res_mlp']),), ()
    (x,), _ = stream.segment(residual, (x, hidden), mlp_statistics, channels=width)
    return x


def _head(stream,x,features):
    b=stream.backend
    def head(r,x,inputs):
        y=r.proj2(r.act(r.proj1(x)))
        log=r.head_output(y,inputs)*b.std_y.to(x.device)[None]+b.mean_y.to(x.device)[None]
        return linear_populations(log)
    return stream.local(head,x,features,channels=b.levels)


class _Checkpoints:
    """Block-boundary storage, optionally on a filesystem with sufficient scratch capacity."""
    def __init__(self,directory):
        self.directory=tempfile.TemporaryDirectory(prefix='ffno-ad-',dir=directory) if directory else None
        self.values=[]
    def save(self,tensor):
        if self.directory:
            path=Path(self.directory.name)/f'{len(self.values)}.npy'
            np.save(path,tensor.numpy(),allow_pickle=False)
            self.values.append(path)
        else:
            self.values.append(tensor)
    def load(self,index):
        value=self.values[index]
        return torch.from_numpy(np.load(value,allow_pickle=False)) if isinstance(value,Path) else value
    def close(self):
        self.values.clear()
        if self.directory:
            self.directory.cleanup()


def _inputs(backend,features,z_m):
    x=torch.as_tensor(np.array(features,dtype=np.float32))
    z=torch.as_tensor(np.array(z_m,dtype=np.float32))/Z_METRES_PER_MODEL_UNIT
    if x.ndim!=4 or x.shape[0]!=6 or tuple(x.shape[1:])!=tuple(z.shape):
        raise ValueError('expected SI features (6,D,H,W) and heights (D,H,W)')
    if not torch.isfinite(x).all() or not torch.isfinite(z).all() or not (x[0]>0).all():
        raise ValueError('non-finite inputs or non-positive temperature')
    normalized=x.clone()
    normalized[0]=normalized[0].log10()
    normalized[1:4]/=VELOCITY_M_S_PER_MODEL_UNIT
    normalized=(normalized-backend.mean_x)/backend.std_x
    backend.prepare_vertical_boxes(z)
    return x,normalized,z


def jvp_si(backend,features,z_m,dx,dy,direction):
    """Fixed-height, SI-feature directional derivative; no finite differences."""
    original,normalized,z=_inputs(backend,features,z_m)
    direction=torch.as_tensor(np.asarray(direction,dtype=np.float32)).clone()
    if direction.shape!=original.shape or not torch.isfinite(direction).all():
        raise ValueError('invalid SI feature tangent')
    direction[0]/=original[0]*np.log(10.0)
    direction[1:4]/=VELOCITY_M_S_PER_MODEL_UNIT
    direction/=backend.std_x
    features=_Value(normalized,direction)
    heights=_Value(z[None])
    weights=_Value(depth_weights(z[None,None])[0])
    with fwAD.dual_level() as level:
        stream=_Stream(backend,'jvp',level)
        x=_lift(stream,features,weights)
        for index in range(backend.n_blocks):
            x=_block(stream,x,heights,weights,float(dx),float(dy),index)
            backend.log(f'BATCHED JVP block {index+1}/{backend.n_blocks}')
        result=_head(stream,x,features).dot.permute(1,2,3,0).numpy()
    if not np.isfinite(result).all():
        raise RuntimeError('non-finite batched JVP')
    return result


class _ForwardCache:
    """The forward pass of the last VJP: its exact inputs, block boundaries and last block output. An LM iteration takes
    all its VJPs at one atmosphere, so each later VJP skips the forward pass. Holds n_blocks + 1 hidden fields."""
    def __init__(self,features,z_m,dx,dy,checkpoints,last):
        self.features,self.z_m,self.spacing=np.array(features,dtype=np.float32),np.array(z_m,dtype=np.float32),(dx,dy)
        self.checkpoints,self.last=checkpoints,last
    def matches(self,features,z_m,dx,dy):
        return (self.spacing==(dx,dy) and np.array_equal(self.features,np.asarray(features,dtype=np.float32))
                and np.array_equal(self.z_m,np.asarray(z_m,dtype=np.float32)))
    def close(self):
        self.checkpoints.close();self.last=None


def forget_forward(backend):
    """Release the cached VJP forward pass (FFNO_BATCHED_VJP_CACHE=1, the default)."""
    cache=getattr(backend,'_vjp_forward',None)
    if cache is not None:
        cache.close()
    backend._vjp_forward=None


def vjp_si(backend,features,z_m,dx,dy,seed,*,checkpoint_directory=None,fixed_heights=False):
    """SI-feature and SI-height cotangents, with block checkpoint recomputation. fixed_heights: the caller discards the
    height cotangent (population mesh), so heights and level weights are constants and the height cotangent is zero.
    The forward pass (block boundaries, in host RAM) is kept for the next VJP at identical inputs unless
    FFNO_BATCHED_VJP_CACHE=0; boundaries in a checkpoint directory are removed after every request, as before."""
    keep=os.environ.get('FFNO_BATCHED_VJP_CACHE','1')!='0' and not checkpoint_directory
    cache=getattr(backend,'_vjp_forward',None)
    reuse=keep and cache is not None and cache.matches(features,z_m,float(dx),float(dy))
    if not reuse:
        forget_forward(backend)
    features_in=features
    checkpoints=cache.checkpoints if reuse else _Checkpoints(checkpoint_directory)
    try:
        original,normalized,z=_inputs(backend,features,z_m)
        seed=torch.as_tensor(np.asarray(seed,dtype=np.float32))
        if seed.shape!=(*z.shape,backend.levels) or not torch.isfinite(seed).all():
            raise ValueError('invalid population cotangent')
        features=_Value(normalized);heights=_Value(z[None],constant=fixed_heights)
        weights=_Value(depth_weights(z[None,None])[0],constant=fixed_heights)
        if reuse:
            x=_Value(cache.last)
            backend.log('BATCHED VJP forward pass reused (same inputs as the previous VJP)')
        else:
            stream=_Stream(backend,'forward')
            x=_lift(stream,features,weights)
            for index in range(backend.n_blocks):
                checkpoints.save(x.data)
                x=_block(stream,x,heights,weights,float(dx),float(dy),index)
            if keep:
                backend._vjp_forward=_ForwardCache(features_in,z_m,float(dx),float(dy),checkpoints,x.data)
                x=_Value(x.data)
        stream=_Stream(backend,'vjp')
        y=_head(stream,x,features)
        xb,feature_bar=stream.backward(y,seed.permute(3,0,1,2),(x,features))
        del y,x,stream
        zb=torch.zeros_like(heights.data);wb=torch.zeros_like(weights.data)
        for index in reversed(range(backend.n_blocks)):
            stream=_Stream(backend,'vjp');x=_Value(checkpoints.load(index))
            y=_block(stream,x,heights,weights,float(dx),float(dy),index)
            xb,zd,wd=stream.backward(y,xb,(x,heights,weights))
            zb.add_(zd);wb.add_(wd)
            del x,y,stream,zd,wd
            backend.log(f'BATCHED VJP block {index+1}/{backend.n_blocks}')
        stream=_Stream(backend,'vjp');y=_lift(stream,features,weights)
        fb,wd=stream.backward(y,xb,(features,weights));feature_bar.add_(fb);wb.add_(wd)
        if fixed_heights:
            zb=torch.zeros_like(z)
        else:
            # This small CPU graph only differentiates the level weights, never hidden activations.
            with torch.enable_grad():
                zz=z.detach().requires_grad_(True)
                zw=torch.autograd.grad(depth_weights(zz[None,None])[0],zz,wb)[0]
            zb=(zb[0]+zw)/Z_METRES_PER_MODEL_UNIT
        feature_bar/=backend.std_x
        feature_bar[0]/=original[0]*np.log(10.0)
        feature_bar[1:4]/=VELOCITY_M_S_PER_MODEL_UNIT
        if not torch.isfinite(feature_bar).all() or not torch.isfinite(zb).all():
            raise RuntimeError('non-finite batched VJP')
        return {'features':feature_bar.numpy(),'z_scale':zb.numpy()}
    except BaseException:
        forget_forward(backend)
        raise
    finally:
        held=getattr(backend,'_vjp_forward',None)
        if held is None or held.checkpoints is not checkpoints:
            checkpoints.close()
