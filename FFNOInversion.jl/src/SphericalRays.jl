"""
Sampling the mesh atmosphere along spherical rays (docs/spherical-geometry/implementation.md §6).

A ray's samples (`ray_samples!`) are recomputed per call into a per-thread `RayWorkspace`, with their interpolation
weights: four columns (bilinear in the box coordinates of the cell centres, periodic) times two heights (linear in z
between mesh shells; a sample on a shell has vertical weight 1). The weights depend on the geometry and the fixed
mesh only, never on the state, so they carry no derivative terms (§6.1). Positive fields are interpolated in their
log, from log copies made once per state. Field arrays are (nz, nx, ny), heights ascending; populations add a level
axis (nz, nx, ny, levels).
"""

"""
One ray's samples and their interpolation weights, reused across rays (`empty!` keeps the capacity, so no allocation
once the longest ray has been seen). For sample i: the four columns `ix[i][c]`, `iy[i][c]` (wrapped into the box) with
weights `wh[i][c]`, the lower shell `k[i]` and vertical weight `wz[i]` toward shell k + 1, and `n[i]` = n̂ in the local
box basis (x̂, ŷ, r̂) at the sample (unwrapped). `wrapped` is set when any sample's columns lie outside the box.
"""
mutable struct RayWorkspace
    samples::RaySamples
    ix::Vector{NTuple{4,Int}}
    iy::Vector{NTuple{4,Int}}
    wh::Vector{NTuple{4,Float64}}
    k::Vector{Int}
    wz::Vector{Float64}
    n::Vector{Vec3}
    wrapped::Bool
end
RayWorkspace() = RayWorkspace(RaySamples(), NTuple{4,Int}[], NTuple{4,Int}[], NTuple{4,Float64}[], Int[], Float64[],
    Vec3[], false)
Base.length(w::RayWorkspace) = length(w.samples)

"""
    ray_geometry!(w, box, ray, z; max_step_m) -> w

The samples of `ray` through the mesh of ascending heights `z` [m] and every sample's weights and local line of
sight. Masked rays (miss, off-limb) give no samples.
"""
function ray_geometry!(w::RayWorkspace, box::SphericalBox, r::SolarRay, z::AbstractVector; max_step_m::Real,
                       radii::AbstractVector=shell_radii(z, box.rsun_m))
    ray_samples!(w.samples, r, radii; rsun=box.rsun_m, max_step_m)
    n = length(w.samples); nz = length(z)
    resize!(w.ix, n); resize!(w.iy, n); resize!(w.wh, n); resize!(w.k, n); resize!(w.wz, n); resize!(w.n, n)
    w.wrapped = false
    @inbounds for i in 1:n
        s = w.samples.s[i]; x, y, zs = box_coordinates(box, ray_point(r, s))
        # bilinear on cell centres: cell i at x = (i − (nx + 1)/2) dx
        fx = x / box.dx_m + (box.nx + 1) / 2; fy = y / box.dy_m + (box.ny + 1) / 2
        i0 = floor(Int, fx); j0 = floor(Int, fy); ax = fx - i0; ay = fy - j0
        w.wrapped |= i0 < 1 || i0 + 1 > box.nx || j0 < 1 || j0 + 1 > box.ny
        i1 = mod1(i0 + 1, box.nx); j1 = mod1(j0 + 1, box.ny); i0 = mod1(i0, box.nx); j0 = mod1(j0, box.ny)
        w.ix[i] = (i0, i1, i0, i1); w.iy[i] = (j0, j0, j1, j1)
        w.wh[i] = ((1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay)
        # vertical: a shell sample sits exactly on its shell
        shell = w.samples.shell[i]
        if shell > 0
            w.k[i] = min(shell, nz - 1); w.wz[i] = shell == nz ? 1.0 : 0.0
        else
            k = w.samples.lower[i]; w.k[i] = k; w.wz[i] = clamp((zs - z[k]) / (z[k+1] - z[k]), 0.0, 1.0)
        end
        xh, yh, rh = box_basis(box, x, y)
        w.n[i] = (_dot(r.n, xh), _dot(r.n, yh), _dot(r.n, rh))
    end
    w
end

"""
    localize_ray!(w, lookup) -> w

Re-indexes the samples' columns from the box (ix, iy) to a work unit's own columns (§7): `lookup[ix, iy]` is the
column's index in the unit's arrays (nz, ncells, 1), and every sample's row index becomes 1. The unit holds every column
its rays' stencils touch, so a zero is an error.
"""
function localize_ray!(w::RayWorkspace, lookup::AbstractMatrix{<:Integer})
    @inbounds for i in 1:length(w)
        ix = w.ix[i]; iy = w.iy[i]
        c = (Int(lookup[ix[1], iy[1]]), Int(lookup[ix[2], iy[2]]), Int(lookup[ix[3], iy[3]]), Int(lookup[ix[4], iy[4]]))
        c[1] > 0 && c[2] > 0 && c[3] > 0 && c[4] > 0 || throw(ArgumentError("a ray left its work unit's columns"))
        w.ix[i] = c; w.iy[i] = (1, 1, 1, 1)
    end
    w
end

"""Value at sample i of a field (nz, nx, ny [, level]) with the sample's eight weights."""
@inline function _sample(f::AbstractArray, w::RayWorkspace, i, l...)
    k = w.k[i]; a = 1 - w.wz[i]; b = w.wz[i]; ix = w.ix[i]; iy = w.iy[i]; wh = w.wh[i]; v = 0.0
    @inbounds for c in 1:4
        v += wh[c] * (a * f[k, ix[c], iy[c], l...] + b * f[k+1, ix[c], iy[c], l...])
    end
    v
end
"""Adds `g` × the eight weights of sample i into `fbar` (the transpose of `_sample`)."""
@inline function _scatter!(fbar::AbstractArray, w::RayWorkspace, i, g, l...)
    k = w.k[i]; a = 1 - w.wz[i]; b = w.wz[i]; ix = w.ix[i]; iy = w.iy[i]; wh = w.wh[i]
    @inbounds for c in 1:4
        fbar[k, ix[c], iy[c], l...] += wh[c] * a * g; fbar[k+1, ix[c], iy[c], l...] += wh[c] * b * g
    end
    fbar
end

"""
    sample_linear!(out, f, w[, l]) / sample_log!(out, logf, w[, l])

Field values at the ray samples: linear interpolation of `f`, or exp of the interpolated log copy `logf` (positive
fields, §6.1). `l` selects a population level.
"""
function sample_linear!(out::AbstractVector, f::AbstractArray, w::RayWorkspace, l...)
    @inbounds for i in 1:length(w); out[i] = _sample(f, w, i, l...); end
    out
end
function sample_log!(out::AbstractVector, logf::AbstractArray, w::RayWorkspace, l...)
    @inbounds for i in 1:length(w); out[i] = exp(_sample(logf, w, i, l...)); end
    out
end
"""Line-of-sight velocity n̂·v at the samples, positive toward the observer (as `los_velocity`)."""
function sample_los_velocity!(out::AbstractVector, vx, vy, vz, w::RayWorkspace)
    @inbounds for i in 1:length(w)
        n = w.n[i]; out[i] = n[1] * _sample(vx, w, i) + n[2] * _sample(vy, w, i) + n[3] * _sample(vz, w, i)
    end
    out
end

# Tangents (JVP): the same weights on the mesh tangents (§6.1)
sample_linear_jvp!(out::AbstractVector, fdot::AbstractArray, w::RayWorkspace, l...) = sample_linear!(out, fdot, w, l...)
"""δf = f Σ w δf_k/f_k: `values` are the sampled f, `relative` = δf/f on the mesh (δ ln f)."""
function sample_log_jvp!(out::AbstractVector, values::AbstractVector, relative::AbstractArray, w::RayWorkspace, l...)
    @inbounds for i in 1:length(w); out[i] = values[i] * _sample(relative, w, i, l...); end
    out
end
sample_los_velocity_jvp!(out::AbstractVector, vxd, vyd, vzd, w::RayWorkspace) = sample_los_velocity!(out, vxd, vyd, vzd, w)

# Cotangents (VJP): scattered with the same weights, in sample order
"""f̄_k += w_k ḡ."""
function sample_linear_vjp!(fbar::AbstractArray, gbar::AbstractVector, w::RayWorkspace, l...)
    @inbounds for i in 1:length(w); _scatter!(fbar, w, i, gbar[i], l...); end
    fbar
end
"""(ln f)‾_k += w_k f ḡ: the cotangent of the log copy; f̄_k = (ln f)‾_k / f_k (§6.1)."""
function sample_log_vjp!(logbar::AbstractArray, values::AbstractVector, gbar::AbstractVector, w::RayWorkspace, l...)
    @inbounds for i in 1:length(w); _scatter!(logbar, w, i, values[i] * gbar[i], l...); end
    logbar
end
function sample_los_velocity_vjp!(vxbar, vybar, vzbar, gbar::AbstractVector, w::RayWorkspace)
    @inbounds for i in 1:length(w)
        n = w.n[i]; g = gbar[i]
        _scatter!(vxbar, w, i, n[1] * g); _scatter!(vybar, w, i, n[2] * g); _scatter!(vzbar, w, i, n[3] * g)
    end
    vxbar, vybar, vzbar
end
