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

from ffno.service.batched_backend import on_devices, plane_sums, spectral_by_frequency_rows, to_device, to_host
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


class _Stream:
    def __init__(self, backend, mode, level=None):
        # level: the dual level a JVP stream's batches use (jvp_si opens it)
        if mode == 'jvp' and level is None:
            raise ValueError('a JVP stream needs the dual level of its request (torch.autograd.forward_ad.dual_level)')
        self.backend, self.mode, self.tape, self.level = backend, mode, [], level

    def local(self, function, *parents, axis=1, channels=None):
        """A pointwise/depth-plane or independent-column operation, with batch-local AD."""
        backend = self.backend
        shape = list(parents[0].data.shape)
        if channels is not None:
            shape[0] = channels
        value = _Value(torch.empty(shape), torch.empty(shape) if self.mode == 'jvp' else None)
        step = backend.chunk_depth if axis == 1 else backend.chunk_rows

        def selection(a, b):
            sl = [slice(None)] * 4
            sl[axis] = slice(a, b)
            return tuple(sl)

        def forward(replica, device, a, b):
            sl = selection(a, b)
            inputs = tuple(to_device(p.data[sl], device)[None] for p in parents)
            if self.mode == 'jvp':
                # Parents without a tangent (fixed heights) enter as constants, not as zero-tangent duals: a dual height
                # makes HeightSpectralConv build per-column Fourier weights instead of the shared column's.
                moving = [i for i, p in enumerate(parents) if p.dot is not None]
                dots = tuple(to_device(parents[i].dot[sl], device)[None] for i in moving)
                duals = list(inputs)
                for i, dot in zip(moving, dots):
                    duals[i] = fwAD.make_dual(inputs[i], dot, level=self.level)
                result, tangent = fwAD.unpack_dual(function(replica, *duals), level=self.level)
                tangent = torch.zeros_like(result) if tangent is None else tangent
                result, tangent = result[0].detach(), tangent[0].detach()
                to_host(value.dot[sl], tangent)
            else:
                result = function(replica, *inputs)[0].detach()
            to_host(value.data[sl], result)

        backend.pool.run(shape[axis], step, forward)
        if self.mode == 'vjp':
            def reverse(seed):
                gradients = [torch.empty_like(p.data) for p in parents]
                def work(replica, device, a, b):
                    sl = selection(a, b)
                    with torch.enable_grad():
                        inputs = tuple(to_device(p.data[sl], device)[None].detach().requires_grad_(not p.constant)
                                       for p in parents)
                        result = function(replica, *inputs)
                        varying = [x for p, x in zip(parents, inputs) if not p.constant]
                        found = iter(torch.autograd.grad(result, varying, to_device(seed[sl], device)[None],
                                                         allow_unused=True))
                        bars = [None if p.constant else next(found) for p in parents]
                    # No writes until the complete batch succeeds, so OOM subdivision is safe.
                    for gradient, bar in zip(gradients, bars):
                        if bar is None:
                            gradient[sl] = 0
                        else:
                            to_host(gradient[sl], bar[0].detach())
                backend.pool.run(shape[axis], step, work)
                return gradients
            self.tape.append((value, parents, reverse))
        return value

    def add(self, left, right, alpha):
        # Streaming this addition avoids a whole-volume temporary beyond the result.
        return self.local(lambda _, x, y: x + alpha * y, left, right)

    def norm(self, source, weights, module):
        """Height-weighted global moments and their exact streaming linearization."""
        backend = self.backend
        template = module(next(iter(backend.pool.replicas.values())))
        groups = template.num_groups
        channels, depth, rows, columns = source.data.shape
        per_group = channels // groups
        sums = torch.zeros(2, groups, dtype=torch.float64)
        sums_dot = torch.zeros_like(sums)
        lock = threading.Lock()

        def accumulate(replica, device, a, b):
            # float32 products, summed per plane in float32 and over the planes in double (plane_sums)
            v = to_device(source.data[:, a:b], device).reshape(groups, per_group, b-a, rows, columns)
            w = to_device(weights.data[:, a:b], device)
            total = torch.stack((plane_sums(v*w), plane_sums(v*v*w))).cpu()
            if self.mode == 'jvp':
                vd = to_device(source.dot[:, a:b], device).reshape_as(v)
                wd = 0 if weights.dot is None else to_device(weights.dot[:, a:b], device)
                total_dot = torch.stack((plane_sums(vd*w+v*wd), plane_sums(2*v*vd*w+v*v*wd))).cpu()
            with lock:
                sums.add_(total)
                if self.mode == 'jvp':
                    sums_dot.add_(total_dot)
        backend.pool.run(depth, backend.chunk_depth, accumulate)
        count = per_group * weights.data.double().sum()
        mean = sums[0] / count
        raw_var = sums[1] / count - mean.square()
        variance = raw_var.clamp_min(0)
        if self.mode == 'jvp':
            cd = 0 if weights.dot is None else per_group * weights.dot.double().sum()
            md = (sums_dot[0]-mean*cd)/count
            vd = ((sums_dot[1]-(sums[1]/count)*cd)/count - 2*mean*md)*(raw_var >= 0)
        result = _Value(torch.empty_like(source.data), torch.empty_like(source.data) if self.mode == 'jvp' else None)
        moments = on_devices(mean, variance, *((md, vd) if self.mode == 'jvp' else ()))

        def apply(replica, x, m, v):
            norm = module(replica)
            y = ((x.reshape(1, groups, per_group, *x.shape[2:])-m.reshape(1,groups,1,1,1,1))
                 * torch.rsqrt(v.reshape(1,groups,1,1,1,1)+norm.eps)).reshape_as(x)
            if norm.affine:
                y = y*norm.weight[None,:,None,None,None]+norm.bias[None,:,None,None,None]
            return y

        def forward(replica, device, a, b):
            constants = moments(device)
            args = (to_device(source.data[:,a:b], device)[None], *constants[:2])
            if self.mode == 'jvp':
                dots = (to_device(source.dot[:,a:b], device)[None], *constants[2:])
                # the batch is the thread's own; the per-device moments are shared: duals of private copies
                duals = [fwAD.make_dual(args[0], dots[0], level=self.level)]
                duals += [fwAD.make_dual(c.clone(), d, level=self.level) for c, d in zip(args[1:], dots[1:])]
                y, yd = fwAD.unpack_dual(apply(replica, *duals), level=self.level)
                y, yd = y.detach(), yd.detach()
                to_host(result.dot[:,a:b], yd[0])
            else:
                y = apply(replica,*args)
            to_host(result.data[:,a:b], y[0].detach())
        backend.pool.run(depth, backend.chunk_depth, forward)

        if self.mode == 'vjp':
            def reverse(seed):
                gradient = torch.empty_like(source.data)
                moment_bar = torch.zeros(2, groups, dtype=torch.float64)
                def direct(replica, device, a, b):
                    with torch.enable_grad():
                        args = (to_device(source.data[:,a:b], device)[None].detach().requires_grad_(True),
                                *(c.detach().requires_grad_(True) for c in moments(device)[:2]))
                        bars = torch.autograd.grad(apply(replica,*args),args,to_device(seed[:,a:b], device)[None])
                    xb, mb, vb = (v.detach() for v in bars)
                    mb, vb = mb.cpu(), vb.cpu()
                    to_host(gradient[:,a:b], xb[0])
                    with lock:
                        moment_bar[0].add_(mb.double()); moment_bar[1].add_(vb.double())
                backend.pool.run(depth, backend.chunk_depth, direct)
                vb = moment_bar[1]*(raw_var >= 0)
                mb = moment_bar[0]-2*mean*vb
                sb, qb = mb/count, vb/count
                cb = -(mb*sums[0]+vb*sums[1])/count.square()
                weight_bar = torch.empty_like(weights.data)
                cotangents = on_devices(sb.view(groups,1,1,1,1), qb.view(groups,1,1,1,1))
                def indirect(replica, device, a, b):
                    # float32 on the GPU (the moment cotangents are formed in double above)
                    v = to_device(source.data[:,a:b], device).reshape(groups,per_group,b-a,rows,columns)
                    w = to_device(weights.data[:,a:b], device)
                    s, q = cotangents(device)
                    correction = (to_device(gradient[:,a:b], device)
                                  + (w*(s+2*v*q)).reshape(channels,b-a,rows,columns))
                    wb = (s*v+q*v*v).sum((0,1))+float(per_group*cb.sum())
                    to_host(gradient[:,a:b], correction)
                    to_host(weight_bar[:,a:b], wb[None])
                backend.pool.run(depth, backend.chunk_depth, indirect)
                return gradient, weight_bar
            self.tape.append((result,(source,weights),reverse))
        return result

    def backward(self, output, seed, inputs):
        bars = {output: seed}
        while self.tape:
            result, parents, reverse = self.tape.pop()
            bar = bars.pop(result, None)
            if bar is None:
                continue
            for parent, gradient in zip(parents, reverse(bar)):
                if parent in bars:
                    bars[parent].add_(gradient)
                else:
                    bars[parent] = gradient
        return tuple(bars[value] if value in bars else torch.zeros_like(value.data) for value in inputs)


def _lift(stream, x, weights):
    b = stream.backend
    y = stream.local(lambda r,x: r.lift[0](x),x,channels=b.width)
    y = stream.norm(y,weights,lambda r:r.lift[1])
    return stream.local(lambda r,x:r.lift[2](x),y)


def _block(stream, x, z, weights, dx, dy, index):
    block = lambda r:r.blocks[index]
    act = lambda r,x:block(r).act(x)
    spec = stream.local(lambda r,x:spectral_by_frequency_rows(block(r).spec,x,dx,dy),x)
    spec = stream.local(act,stream.norm(spec,weights,lambda r:block(r).norm_spec))
    vert = stream.local(lambda r,x,z:block(r).vertical(x,z[:,0],box=stream.backend.vertical_boxes[id(r)][index],
                                                     shared=stream.backend.vertical_shared),x,z,axis=2)
    vert = stream.local(act,stream.norm(vert,weights,lambda r:block(r).norm_vert))
    def fusion(r,x,s,v):
        layer=block(r)
        sg,vg=layer.branch_gate(torch.cat((x,s,v),1)).chunk(2,1)
        s,v=s*sg,v*vg
        return layer.fuse(torch.cat((s,v),1))+0.5*(s+v)
    fused = stream.local(fusion,x,spec,vert)
    fused = stream.local(act,stream.norm(fused,weights,lambda r:block(r).norm_fuse))
    template=block(next(iter(stream.backend.pool.replicas.values())))
    x=stream.add(x,fused,float(template.res_fused.item()))
    pw=stream.local(lambda r,x:block(r).pw(x),x)
    x=stream.add(x,stream.norm(pw,weights,lambda r:block(r).norm_pw),float(template.res_pw.item()))
    mlp=stream.local(lambda r,x:block(r).mlp(x),x)
    return stream.add(x,stream.norm(mlp,weights,lambda r:block(r).norm_mlp),float(template.res_mlp.item()))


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
