const NODE_INTERPOLATIONS = (:linear, :hermite)

"""Control values on vertical nodes of one native coordinate kind.

`nodes` may be given in either monotonic order and are in the unit of `kind`
(`:z_m` metres, `:log10tau500` dex or `:log10m` dex of kg m^-2). Expanding onto a grid of another kind
throws: node positions are never reinterpreted in another coordinate. On a grid whose columns have their own observer
directions (`ColumnFrame`) nodes in optical depth or column mass are along the line of sight (`_node_shift`).
"""
struct NodeField{T<:AbstractFloat,A<:AbstractArray{T,3}}
    values::A                 # (nnode,ncx,ncy)
    nodes::Vector{T}
    kind::Symbol
    interpolation::Symbol     # in depth: :linear, or :hermite (STiC's cubic, `_hermite_column!`)
    function NodeField(values::A, nodes::AbstractVector{T}, kind::Symbol=:log10tau500,
                       interpolation::Symbol=:linear) where {T<:AbstractFloat,A<:AbstractArray{T,3}}
        unit = vertical_unit(kind)
        interpolation in NODE_INTERPOLATIONS || throw(ArgumentError(
            "node interpolation $interpolation is not one of $(join(NODE_INTERPOLATIONS, ", "))"))
        size(values,1) == length(nodes) || throw(DimensionMismatch("node depth axis mismatch"))
        all(isfinite, values) || throw(ArgumentError("node values must be finite"))
        all(isfinite, nodes) || throw(ArgumentError("node positions [$unit] must be finite"))
        d = diff(nodes)
        (all(>(zero(T)), d) || all(<(zero(T)), d)) || throw(ArgumentError("node positions [$unit] must be strictly monotonic"))
        new{T,A}(values, collect(nodes), kind, interpolation)
    end
end

function _check_node_kind(field::NodeField, grid::Grid3D)
    kind = vertical_coordinate(grid)
    field.kind === kind || throw(ArgumentError(
        "nodes are on :$(field.kind) [$(vertical_unit(field.kind))] but the grid's native coordinate is :$kind [$(vertical_unit(kind))]"))
    nothing
end

function _bracket(grid, x)
    n = length(grid)
    if grid[end] > grid[1]
        xx = clamp(x, grid[1], grid[end])
        hi = clamp(searchsortedfirst(grid, xx), 2, n)
        lo = hi - 1
        return lo, hi, (xx-grid[lo])/(grid[hi]-grid[lo])
    end
    # descending (z nodes, top first): in the reversed order the first node ≥ x is n − m + 1, m the last node ≥ x (the
    # nodes ≥ x are a prefix); no reversed copy, the same weights as before
    xx = clamp(x, grid[end], grid[1])
    m = 0
    @inbounds for j in 1:n; grid[j] >= xx && (m = j); end
    hi = clamp(n - m + 1, 2, n); lo = hi - 1
    ilo, ihi = n-hi+1, n-lo+1
    return ilo, ihi, (x-grid[ilo])/(grid[ihi]-grid[ilo])
end

"""Trilinearly expand `(node,control-x,control-y)` values to `(nz,nx,ny)`."""
function expand_nodes(field::NodeField{T}, grid::Grid3D{T}) where T
    _check_node_kind(field, grid)
    field.interpolation === :hermite && return _expand_hermite(field, grid, eachindex(grid.x), eachindex(grid.y))
    nnode, ncx, ncy = size(field.values)
    depth = native_depth(grid)
    out = Array{T}(undef, length(depth), length(grid.x), length(grid.y))
    cx = ncx == 1 ? T[zero(T)] : collect(range(zero(T), one(T), length=ncx))
    cy = ncy == 1 ? T[zero(T)] : collect(range(zero(T), one(T), length=ncy))
    xn = length(grid.x) == 1 ? T[zero(T)] : collect(range(zero(T), one(T), length=length(grid.x)))
    yn = length(grid.y) == 1 ? T[zero(T)] : collect(range(zero(T), one(T), length=length(grid.y)))
    shift = _node_shift(grid)
    for iz in eachindex(depth), ix in eachindex(xn), iy in eachindex(yn)
        z0,z1,wz = _bracket(field.nodes, depth[iz] - T(_shift_at(shift, ix, iy)))
        x0,x1,wx = ncx == 1 ? (1,1,zero(T)) : _bracket(cx, xn[ix])
        y0,y1,wy = ncy == 1 ? (1,1,zero(T)) : _bracket(cy, yn[iy])
        v0 = (1-wx)*((1-wy)*field.values[z0,x0,y0] + wy*field.values[z0,x0,y1]) + wx*((1-wy)*field.values[z0,x1,y0] + wy*field.values[z0,x1,y1])
        v1 = (1-wx)*((1-wy)*field.values[z1,x0,y0] + wy*field.values[z1,x0,y1]) + wx*((1-wy)*field.values[z1,x1,y0] + wy*field.values[z1,x1,y1])
        out[iz,ix,iy] = (1-wz)*v0 + wz*v1
    end
    out
end

"""Expand node maps directly onto one MPI-owned tile using global normalized coordinates."""
function expand_nodes(field::NodeField{T},grid::Grid3D{T},tile::Tile2D) where T
    expand_nodes!(Array{T}(undef,length(native_depth(grid)),length(tile.xrange),length(tile.yrange)),field,grid,tile)
end
"""`expand_nodes` onto the tile into `out` (nz, lx, ly): only node-sized scratch is allocated."""
function expand_nodes!(out::AbstractArray{T,3},field::NodeField{T},grid::Grid3D{T},tile::Tile2D) where T
    _check_node_kind(field,grid)
    field.interpolation===:hermite && return _expand_hermite!(out,field,grid,tile.xrange,tile.yrange)
    nnode,ncx,ncy=size(field.values); depth=native_depth(grid); nz=length(depth)
    size(out)==(nz,length(tile.xrange),length(tile.yrange)) || throw(DimensionMismatch("expanded field size differs from the tile"))
    _expand_linear!(out,field.values,field.nodes,depth,ncx,ncy,length(grid.x),length(grid.y),tile.xrange,tile.yrange,_node_shift(grid))
end
"""Pixel `i` of `n` on the unit interval: `collect(range(0, 1, length=n))[i]` without the array (0 for one pixel)."""
_unit_coordinate(::Type{T},n,i) where T = n==1 ? zero(T) : range(zero(T),one(T),length=n)[i]
# a function barrier: the node values' array type is a parameter of NodeField. The control-map and pixel coordinates are
# not materialized (no allocation per call): `_unit_bracket` and `_unit_coordinate` give the collected vectors' values.
# Column by column, depth innermost (the output's memory order): the horizontal brackets once per column, not per level.
function _expand_linear!(out::AbstractArray{T,3},values,nodes,depth,ncx,ncy,nxg,nyg,xrange,yrange,shift) where T
    for (jj,iy) in enumerate(yrange)
        y0,y1,wy=ncy==1 ? (1,1,zero(T)) : _unit_bracket(T,ncy,_unit_coordinate(T,nyg,iy))
        for (ii,ix) in enumerate(xrange)
            x0,x1,wx=ncx==1 ? (1,1,zero(T)) : _unit_bracket(T,ncx,_unit_coordinate(T,nxg,ix))
            s=T(_shift_at(shift,ix,iy))
            for iz in eachindex(depth)
                z0,z1,wz=_bracket(nodes,depth[iz]-s)
                v0=(1-wx)*((1-wy)*values[z0,x0,y0]+wy*values[z0,x0,y1])+wx*((1-wy)*values[z0,x1,y0]+wy*values[z0,x1,y1])
                v1=(1-wx)*((1-wy)*values[z1,x0,y0]+wy*values[z1,x0,y1])+wx*((1-wy)*values[z1,x1,y0]+wy*values[z1,x1,y1])
                out[iz,ii,jj]=(1-wz)*v0+wz*v1
            end
        end
    end
    out
end

# ---- STiC's construction (depth_interpolation = 2, depth_model = 0): the node values are the model ----
# STiC (src/interpol.h, hermpol with extrapolate = false; src/depthmodel.cc, mdepth::expand) interpolates each pixel's
# node values with a piecewise cubic Hermite in depth and holds the end values beyond the outer nodes. The derivative at
# a node is the weighted harmonic mean of the two neighbouring slopes (zero at a local extremum, so no overshoot), and
# zero at the first two and at the last node: STiC starts the slope sweep at zero, which also zeroes the second node's
# derivative. Two nodes are linear, as in STiC (nodes2depth). Horizontally the control maps are bilinear to each pixel
# first, then each pixel is expanded in depth.

"""STiC's node derivatives `d` of ascending `x`, values `y`; with `partials`, also ∂d[j]/∂y[j-1], ∂y[j], ∂y[j+1]."""
function _hermite_derivatives!(d, partials, x, y)
    n = length(x); fill!(d, zero(eltype(d))); partials === nothing || fill!(partials, zero(eltype(partials)))
    for j in 3:n-1
        odx = x[j] - x[j-1]; dx = x[j+1] - x[j]
        s1 = (y[j] - y[j-1]) / odx; s2 = (y[j+1] - y[j]) / dx
        s1 * s2 > 0 || continue
        lam = (1 + dx / (dx + odx)) / 3
        D = lam * s2 + (1 - lam) * s1
        d[j] = s1 * s2 / D
        if partials !== nothing
            g1 = lam * s2^2 / D^2; g2 = (1 - lam) * s1^2 / D^2          # ∂d/∂s1, ∂d/∂s2
            partials[1, j] = -g1 / odx; partials[2, j] = g1 / odx - g2 / dx; partials[3, j] = g2 / dx
        end
    end
    d
end

"""Interval `k` (x[k-1] <= xx < x[k]) and the Hermite basis at `xx`; `k = 0` above the first node, `n + 1` at or past the last."""
function _hermite_basis(x, xx)
    n = length(x)
    xx < x[1] && return 0, zero(xx), zero(xx), zero(xx), zero(xx), zero(xx)
    xx >= x[n] && return n + 1, zero(xx), zero(xx), zero(xx), zero(xx), zero(xx)
    k = clamp(searchsortedlast(x, xx) + 1, 2, n)
    h = x[k] - x[k-1]; u = (xx - x[k-1]) / h; uu = u * u
    k, h, 1 - 3uu + 2uu * u, 3uu - 2uu * u, uu * u - 2uu + u, uu * u - uu
end

"""Expand one pixel's node values `y` (on ascending `x`) onto `depth` into `out`."""
function _hermite_column!(out, d, x, y, depth)
    n = length(x)
    _hermite_derivatives!(d, nothing, x, y)
    for (iz, xx) in enumerate(depth)
        k, h, h00, h01, h10, h11 = _hermite_basis(x, xx)
        out[iz] = k == 0 ? y[1] : k == n + 1 ? y[n] :
            n == 2 ? y[1] + (y[2] - y[1]) * (xx - x[1]) / (x[2] - x[1]) :
            h00 * y[k-1] + h01 * y[k] + h * (h10 * d[k-1] + h11 * d[k])
    end
    out
end

"""Pullback of `_hermite_column!`: add ∂(Σ cot·out)/∂y to `ybar` (`dbar`: length(x) of scratch)."""
function _hermite_column_vjp!(ybar, d, partials, x, y, depth, cot, dbar=similar(ybar, length(x)))
    n = length(x)
    _hermite_derivatives!(d, partials, x, y)
    fill!(dbar, zero(eltype(dbar)))
    for (iz, xx) in enumerate(depth)
        c = cot[iz]; c == 0 && continue
        k, h, h00, h01, h10, h11 = _hermite_basis(x, xx)
        if k == 0
            ybar[1] += c
        elseif k == n + 1
            ybar[n] += c
        elseif n == 2
            w = (xx - x[1]) / (x[2] - x[1]); ybar[1] += c * (1 - w); ybar[2] += c * w
        else
            ybar[k-1] += c * h00; ybar[k] += c * h01
            dbar[k-1] += c * h * h10; dbar[k] += c * h * h11
        end
    end
    for j in 3:n-1
        dbar[j] == 0 && continue
        ybar[j-1] += dbar[j] * partials[1, j]; ybar[j] += dbar[j] * partials[2, j]; ybar[j+1] += dbar[j] * partials[3, j]
    end
    ybar
end

# bilinear control-map weights of pixel (ix, iy): corners (x0, x1, y0, y1) and weights (wx, wy)
function _pixel_weights(field::NodeField{T}, grid::Grid3D{T}, ix, iy) where T
    _, ncx, ncy = size(field.values)
    xn = length(grid.x) == 1 ? zero(T) : T(ix - 1) / T(length(grid.x) - 1)
    yn = length(grid.y) == 1 ? zero(T) : T(iy - 1) / T(length(grid.y) - 1)
    x0, x1, wx = ncx == 1 ? (1, 1, zero(T)) : _unit_bracket(T, ncx, xn)
    y0, y1, wy = ncy == 1 ? (1, 1, zero(T)) : _unit_bracket(T, ncy, yn)
    x0, x1, y0, y1, wx, wy
end

# `_bracket(collect(range(0, 1, length=n)), x)` without the array (called for every column)
function _unit_bracket(::Type{T}, n, x) where T
    g = range(zero(T), one(T), length=n)
    xx = clamp(x, g[1], g[end])
    hi = clamp(_searchsortedfirst_values(g, xx), 2, n)
    lo = hi - 1
    lo, hi, (xx-g[lo])/(g[hi]-g[lo])
end
# `searchsortedfirst` by bisection on the values g[i] themselves, as for the collected vector (a range's own method
# computes the index arithmetically and can differ at a node)
function _searchsortedfirst_values(g, x)
    lo, hi = 0, length(g) + 1
    while hi - lo > 1
        m = (lo + hi) >>> 1
        g[m] < x ? (lo = m) : (hi = m)
    end
    hi
end

_ascending(field::NodeField) = sortperm(field.nodes)

_expand_hermite(field::NodeField{T}, grid::Grid3D{T}, xrange, yrange) where T =
    _expand_hermite!(Array{T}(undef, length(native_depth(grid)), length(xrange), length(yrange)), field, grid, xrange, yrange)
function _expand_hermite!(out, field::NodeField{T}, grid::Grid3D{T}, xrange, yrange) where T
    depth = native_depth(grid); perm = _ascending(field); own = field.nodes[perm]; x = copy(own); v = field.values
    shift = _node_shift(grid)
    y = Vector{T}(undef, length(x)); d = similar(y)
    for (jj, iy) in enumerate(yrange), (ii, ix) in enumerate(xrange)
        x0, x1, y0, y1, wx, wy = _pixel_weights(field, grid, ix, iy); x .= own .+ _shift_at(shift, ix, iy)
        for (k, p) in enumerate(perm)
            y[k] = (1-wx)*((1-wy)*v[p,x0,y0] + wy*v[p,x0,y1]) + wx*((1-wy)*v[p,x1,y0] + wy*v[p,x1,y1])
        end
        @views _hermite_column!(out[:, ii, jj], d, x, y, depth)
    end
    out
end

"""Pullback of `_expand_hermite` onto the control map `node_cotangent` (rank-local, not reduced)."""
function _hermite_expansion_vjp_local!(node_cotangent, atmosphere_cotangent, field::NodeField{T}, grid::Grid3D{T},
                                       xrange, yrange) where T
    depth = native_depth(grid); perm = _ascending(field); own = field.nodes[perm]; x = copy(own); v = field.values
    shift = _node_shift(grid); n = length(x)
    y = Vector{T}(undef, n); d = similar(y); ybar = similar(y); dbar = similar(y); partials = zeros(T, 3, n)
    for (jj, iy) in enumerate(yrange), (ii, ix) in enumerate(xrange)
        x0, x1, y0, y1, wx, wy = _pixel_weights(field, grid, ix, iy); x .= own .+ _shift_at(shift, ix, iy)
        for (k, p) in enumerate(perm)
            y[k] = (1-wx)*((1-wy)*v[p,x0,y0] + wy*v[p,x0,y1]) + wx*((1-wy)*v[p,x1,y0] + wy*v[p,x1,y1])
        end
        fill!(ybar, zero(T))
        @views _hermite_column_vjp!(ybar, d, partials, x, y, depth, atmosphere_cotangent[:, ii, jj], dbar)
        for (k, p) in enumerate(perm)
            b = ybar[k]
            node_cotangent[p,x0,y0] += b*(1-wx)*(1-wy); node_cotangent[p,x0,y1] += b*(1-wx)*wy
            node_cotangent[p,x1,y0] += b*wx*(1-wy);     node_cotangent[p,x1,y1] += b*wx*wy
        end
    end
    node_cotangent
end
