"""
The mesh atmosphere of spherical views (docs/views.md): every field the synthesis reads,
on one height grid shared by all columns, so that spherical rays can sample it (`SphericalRays.jl`). Heights ascend;
fields are (nz, nx, ny), populations (nz, nx, ny, levels).

Two sources:
  * HSE columns (log τ500, or columns with their own heights): the fixed population mesh of `MeshPopulationModel`. T, v,
    nₑ and ρ are its FFNO features, with the corona and the deep extension as built today; vturb and B are interpolated
    like the velocities and held above and below a column; P = P_EOS(T, ρ) from the same HSEMHS table everywhere (the
    rule both extensions use, and the one HSE ties P and ρ by inside the columns); the populations stay on the mesh.
  * A native height grid shared by every column: the atmosphere itself, nothing extended.
Hydrogen fields (`h_neutral`, `h_proton`) need no extension on a shared grid. On columns with their own heights there is
no rule for them above or below a column, so that combination is refused.

The Cartesian path does not use this file: `MeshPopulationModel` and its maps are unchanged.
"""

struct SphericalMeshAtmosphere{H,B,P}
    z::Vector{Float64}
    temperature::Array{Float64,3}
    vx::Array{Float64,3}
    vy::Array{Float64,3}
    vz::Array{Float64,3}
    vturb::Array{Float64,3}
    pgas::Array{Float64,3}
    rho::Array{Float64,3}
    ne::Array{Float64,3}
    h_neutral::H                  # nothing, or (nz, nx, ny)
    h_proton::H
    magnetic::B                   # nothing, or (Bx, By, Bz)
    populations::P                # nothing, (nz, nx, ny, levels), or one such array per species (a Dict)
    # log copies, made once per state, for log interpolation along rays (§6.1)
    log_temperature::Array{Float64,3}
    log_pgas::Array{Float64,3}
    log_rho::Array{Float64,3}
    log_ne::Array{Float64,3}
    log_h_neutral::H
    log_h_proton::H
    log_populations::P
end

function SphericalMeshAtmosphere(z, T, vx, vy, vz, vturb, pgas, rho, ne; h_neutral=nothing, h_proton=nothing,
                                 magnetic=nothing, populations=nothing)
    issorted(z; lt=<=) || throw(ArgumentError("mesh heights must be strictly ascending"))
    for (name, f) in ((:temperature, T), (:pgas, pgas), (:rho, rho), (:ne, ne), (:h_neutral, h_neutral),
                      (:h_proton, h_proton))
        f === nothing || all(>(0), f) || throw(ArgumentError("mesh $name must be positive for log interpolation"))
    end
    for (_, f) in _population_pairs(something(populations, Dict{Symbol,Array{Float64,4}}()))
        all(>(0), f) || throw(ArgumentError("mesh populations must be positive for log interpolation"))
    end
    lg(f) = f === nothing ? nothing : _threaded_map(log, f)
    SphericalMeshAtmosphere(Float64.(z), T, vx, vy, vz, vturb, pgas, rho, ne, h_neutral, h_proton, magnetic, populations,
        lg(T), lg(pgas), lg(rho), lg(ne), lg(h_neutral), lg(h_proton), _map_populations(lg, populations))
end

"""`f.(a)` as a Float64 array, element by element on all threads (the same values as the broadcast)."""
function _threaded_map(f, a::AbstractArray)
    out = Array{Float64}(undef, size(a))
    Threads.@threads for i in eachindex(out, a)
        @inbounds out[i] = f(a[i])
    end
    out
end

"""`f` applied to populations: nothing, one array, or each species' array of a Dict."""
_map_populations(f, ::Nothing) = nothing
_map_populations(f, p::AbstractArray) = f(p)
_map_populations(f, p::AbstractDict) = Dict(k => f(v) for (k, v) in p)

const _SPHERICAL_HYDROGEN_REFUSAL = "spherical views: this atmosphere gives neutral hydrogen and protons on columns with " *
    "their own heights. The population mesh extends each column above its top (corona) and below its bottom, and there " *
    "is no rule for given hydrogen there. Give the atmosphere on a native height grid shared by every column, or " *
    "without hydrogen populations"

"""`f` as Float64 with its first axis ascending in height (reversed unless `up`), on all threads over the columns."""
function _threaded_ascending(f::AbstractArray, up::Bool)
    out = Array{Float64}(undef, size(f)); nz = size(f, 1); rest = CartesianIndices(axes(f)[2:end])
    Threads.@threads for I in rest
        @inbounds for k in 1:nz; out[k, I] = f[up ? k : nz + 1 - k, I]; end
    end
    out
end

# descending mesh order (MeshPopulationModel: top first) ↔ ascending heights
_ascending(a::AbstractArray) = reverse(a; dims=1)
_ascending(::Nothing) = nothing

"""
    spherical_mesh_atmosphere(atmosphere, populations=nothing) -> SphericalMeshAtmosphere

From an atmosphere on a native height grid shared by every column (`z_m`, no per-column heights). It needs P, ρ and
nₑ, as the synthesis does. `populations`: nothing, (nz, nx, ny, levels), or one such array per species (a Dict).
"""
function spherical_mesh_atmosphere(a::Atmosphere3D, populations=nothing)
    vertical_coordinate(a.grid) === :z_m && !a.column_heights || throw(ArgumentError(
        "spherical views: this atmosphere's columns have their own heights; they are sampled on the population mesh " *
        "(spherical_mesh_atmosphere(model, atmosphere))"))
    a.pgas === nothing || a.rho === nothing || a.ne === nothing ? throw(ArgumentError(
        "spherical views need the atmosphere's pgas, rho and ne")) : nothing
    z = Float64.(native_depth(a.grid)); up = issorted(z)
    up || issorted(z; rev=true) || throw(ArgumentError("the height axis must be monotone"))
    o(f) = f === nothing ? nothing : _threaded_ascending(f, up)
    B = a.magnetic_field === nothing ? nothing : (o(a.magnetic_field.Bx), o(a.magnetic_field.By), o(a.magnetic_field.Bz))
    SphericalMeshAtmosphere(up ? z : reverse(z), o(a.temperature), o(a.vx), o(a.vy), o(a.vz), o(a.vturb), o(a.pgas),
        o(a.rho), o(a.ne); h_neutral=o(a.h_neutral), h_proton=o(a.h_proton), magnetic=B,
        populations=_map_populations(o, populations))
end

"""Interpolation rows held above and below a column (vturb, then Bx, By, Bz when present): (C, nz)."""
_held_column_variables(a::Atmosphere3D, x, y) =
    _held_column_variables!(Matrix{Float64}(undef, a.magnetic_field === nothing ? 1 : 4, size(a.temperature, 1)), a, x, y)
function _held_column_variables!(v, a::Atmosphere3D, x, y)
    B = a.magnetic_field; nz = size(a.temperature, 1)
    for k in 1:nz
        v[1, k] = a.vturb[k, x, y]
        B === nothing || (v[2, k] = B.Bx[k, x, y]; v[3, k] = B.By[k, x, y]; v[4, k] = B.Bz[k, x, y])
    end
    v
end

"""Held variables of one column at the mesh heights (C, nmesh): interpolated inside the column as the features are
(linear, or the natural cubic spline), the end values above the top and below the bottom."""
function _mesh_column_held!(out, model, zc, v)
    cubic = model.interpolation === :cubic; M = cubic ? _spline_second(zc, v) : nothing; nz = length(zc); k = 1
    for m in eachindex(model.mesh)
        kind, k, w = _mesh_locate(zc, model.mesh[m], k)
        for c in axes(v, 1)
            out[c, m] = kind === :top ? v[c, 1] : kind === :deep ? v[c, nz] :
                cubic ? _spline_value(zc, v, M, c, k, w) : (1 - w) * v[c, k] + w * v[c, k+1]
        end
    end
    out
end

"""Tangent of `_mesh_column_held!`: column tangents `vd` (C, nz) and height tangents `zd` (nz)."""
function _mesh_column_held_jvp!(out, model, zc, v, vd, zd)
    cubic = model.interpolation === :cubic; nz = length(zc); k = 1; D = Differential{1}
    if cubic
        M = _spline_second(zc, v); Md = _spline_second_tangent(zc, v, M, zd, vd)
        Zj = [D(zc[i], (zd[i],)) for i in 1:nz]; Vj = [D(v[c, i], (vd[c, i],)) for c in axes(v, 1), i in 1:nz]
        Mj = [D(M[c, i], (Md[c, i],)) for c in axes(v, 1), i in 1:nz]
    end
    for m in eachindex(model.mesh)
        kind, k, w = _mesh_locate(zc, model.mesh[m], k)
        wd = kind === :inside ? ((1 - w) * zd[k] + w * zd[k+1]) / (zc[k] - zc[k+1]) : 0.0
        for c in axes(v, 1)
            out[c, m] = kind === :top ? vd[c, 1] : kind === :deep ? vd[c, nz] :
                cubic ? only(_spline_value(Zj, Vj, Mj, c, k, D(w, (wd,))).partials) :
                (1 - w) * vd[c, k] + w * vd[c, k+1] + wd * (v[c, k+1] - v[c, k])
        end
    end
    out
end

"""Transpose of `_mesh_column_held!`: mesh cotangents `ob` (C, nmesh) to column cotangents `vb` (C, nz) and height
cotangents `zb` (nz), both accumulated."""
function _mesh_column_held_vjp!(vb, zb, model, zc, v, ob)
    cubic = model.interpolation === :cubic; nz = length(zc); k = 1; inside = Tuple{Int,Float64,Vector{Float64}}[]
    for m in eachindex(model.mesh)
        kind, k, w = _mesh_locate(zc, model.mesh[m], k)
        if kind === :top
            for c in axes(v, 1); vb[c, 1] += ob[c, m]; end
        elseif kind === :deep
            for c in axes(v, 1); vb[c, nz] += ob[c, m]; end
        elseif cubic
            push!(inside, (k, w, ob[:, m]))
        else
            w_bar = 0.0
            for c in axes(v, 1)
                vb[c, k] += ob[c, m] * (1 - w); vb[c, k+1] += ob[c, m] * w; w_bar += ob[c, m] * (v[c, k+1] - v[c, k])
            end
            d = zc[k] - zc[k+1]; zb[k] += w_bar * (1 - w) / d; zb[k+1] += w_bar * w / d
        end
    end
    isempty(inside) || _spline_vjp!(vb, zb, zc, v, _spline_second(zc, v), inside)
    vb, zb
end

"""ln P with ln ρ(ln T, ln P) = ln ρ, and ∂ln P/∂ln T = −ρ_T/ρ_P, ∂ln P/∂ln ρ = 1/ρ_P at that point (HSEMHS table)."""
function _mesh_pressure(eos, lnT, lnrho)
    lnP = _mesh_lnP(eos, lnT, lnrho)
    _, _, _, rT, rP, _, _, _, _, _ = WittBifrostEOS.state_d(eos, lnT, lnP)
    isfinite(rT) && isfinite(rP) && rP > 0 ||
        throw(NonFiniteFeaturesError("spherical mesh: EOS table has no state at T=$(exp(lnT)) K"))
    lnP, -rT / rP, 1 / rP
end

"""
    spherical_mesh_atmosphere(model::MeshPopulationModel, atmosphere; levels) -> SphericalMeshAtmosphere

On the fixed population mesh from HSE columns (see the file header). The populations are the mesh prediction (the
cached one when the features are unchanged). An adaptive mesh is refused: it changes with the state and breaks the
gradient.
"""
function spherical_mesh_atmosphere(model::MeshPopulationModel, a::Atmosphere3D; levels::Integer)
    model.adaptive === nothing || throw(ArgumentError(
        "spherical views need a fixed population mesh ([population.mesh] refinement = \"fixed\"); an adaptive mesh " *
        "changes with the state"))
    a.h_neutral === nothing && a.h_proton === nothing || throw(ArgumentError(_SPHERICAL_HYDROGEN_REFUSAL))
    a.z === nothing && throw(ArgumentError("spherical views need the equilibrium heights z"))
    f = _mesh_features(model, a); pm = _mesh_populations(model, a, f, Float64, levels)
    nm = length(model.mesh); _, nx, ny = size(a.temperature)
    held = _mesh_held(model, a); pgas = similar(f, nm, nx, ny)
    Threads.@threads for I in CartesianIndices((nx, ny))
        x, y = Tuple(I)
        for m in 1:nm; pgas[m, x, y] = exp(_mesh_pressure(model.eos, log(f[1, m, x, y]), f[6, m, x, y] * _LN10)[1]); end
    end
    c(i) = _ascending(f[i, :, :, :])
    B = size(held, 1) == 4 ? (_ascending(held[2, :, :, :]), _ascending(held[3, :, :, :]), _ascending(held[4, :, :, :])) :
        nothing
    SphericalMeshAtmosphere(reverse(Float64.(model.mesh)), c(1), c(2), c(3), c(4), _ascending(held[1, :, :, :]),
        _ascending(pgas), exp10.(c(6)), exp10.(c(5)); magnetic=B, populations=_ascending(Float64.(pm)))
end

function _mesh_held(model, a)
    nz, nx, ny = size(a.temperature); C = a.magnetic_field === nothing ? 1 : 4
    held = Array{Float64}(undef, C, length(model.mesh), nx, ny)
    Threads.@threads for I in CartesianIndices((nx, ny))
        x, y = Tuple(I)
        _mesh_column_held!(@view(held[:, :, x, y]), model, Float64.(@view a.z[:, x, y]), _held_column_variables(a, x, y))
    end
    held
end

"""
    spherical_mesh_jvp(model, atmosphere, feature_dot, z_dot, vturb_dot, B_dot; levels) -> NamedTuple

Tangents of the mesh atmosphere's fields (ascending, as `SphericalMeshAtmosphere`) for column tangents of the FFNO
features `feature_dot` (6, nz, nx, ny: T, vx, vy, vz, log10 nₑ, log10 ρ), the heights `z_dot`, vturb and B
(`B_dot` = (Bx, By, Bz) tangents, or nothing).
"""
function spherical_mesh_jvp(model::MeshPopulationModel, a::Atmosphere3D, feature_dot, z_dot, vturb_dot, B_dot;
                            levels::Integer)
    f = _mesh_features(model, a); pm = _mesh_populations(model, a, f, Float64, levels)
    nm = length(model.mesh); nz, nx, ny = size(a.temperature); C = a.magnetic_field === nothing ? 1 : 4
    fm_dot = zeros(6, nm, nx, ny); held_dot = zeros(C, nm, nx, ny); pgas_dot = zeros(nm, nx, ny)
    Threads.@threads for I in CartesianIndices((nx, ny))
        x, y = Tuple(I); zc = Float64.(@view a.z[:, x, y]); zd = Float64.(@view z_dot[:, x, y])
        _mesh_column_geometry_jvp!(@view(fm_dot[:, :, x, y]), model, a, x, y, @view(f[:, :, x, y]),
            @view(feature_dot[:, :, x, y]), zd)
        vd = Matrix{Float64}(undef, C, nz)
        for k in 1:nz
            vd[1, k] = vturb_dot[k, x, y]
            C == 4 && (vd[2, k] = B_dot[1][k, x, y]; vd[3, k] = B_dot[2][k, x, y]; vd[4, k] = B_dot[3][k, x, y])
        end
        _mesh_column_held_jvp!(@view(held_dot[:, :, x, y]), model, zc, _held_column_variables(a, x, y), vd, zd)
        for m in 1:nm
            lnP, pT, pr = _mesh_pressure(model.eos, log(f[1, m, x, y]), f[6, m, x, y] * _LN10)
            pgas_dot[m, x, y] = exp(lnP) * (pT * fm_dot[1, m, x, y] / f[1, m, x, y] + pr * _LN10 * fm_dot[6, m, x, y])
        end
    end
    pm_dot = zeros(nm, nx, ny, levels)
    population_jvp!(pm_dot, model.inner, _mesh_atmosphere(model, a, f), fm_dot)
    c(i) = _ascending(fm_dot[i, :, :, :])
    (temperature=c(1), vx=c(2), vy=c(3), vz=c(4), vturb=_ascending(held_dot[1, :, :, :]), pgas=_ascending(pgas_dot),
     rho=_ascending(_LN10 .* exp10.(f[6, :, :, :]) .* fm_dot[6, :, :, :]),
     ne=_ascending(_LN10 .* exp10.(f[5, :, :, :]) .* fm_dot[5, :, :, :]),
     magnetic=C == 4 ? ntuple(i -> _ascending(held_dot[i+1, :, :, :]), 3) : nothing, populations=_ascending(pm_dot))
end

"""
    spherical_mesh_vjp(model, atmosphere, bar; levels) -> (feature_bar, z_bar, vturb_bar, B_bar)

Transpose of `spherical_mesh_jvp`: cotangents of the mesh atmosphere's fields (a NamedTuple with the fields of
`spherical_mesh_jvp`, ascending; `magnetic` may be nothing) to the column cotangents.
"""
function spherical_mesh_vjp(model::MeshPopulationModel, a::Atmosphere3D, bar; levels::Integer)
    f = _mesh_features(model, a); pm = _mesh_populations(model, a, f, Float64, levels)
    nm = length(model.mesh); nz, nx, ny = size(a.temperature); C = a.magnetic_field === nothing ? 1 : 4
    d(x) = _ascending(x)     # ascending ↔ mesh order is its own inverse
    # the populations' cotangent through the FFNO on the mesh (mesh heights fixed)
    fm_bar = zeros(6, nm, nx, ny); zm_bar = zeros(nm, nx, ny)
    population_vjp_fixed_heights!(fm_bar, zm_bar, model.inner, _mesh_atmosphere(model, a, f), d(bar.populations))
    # the fields' own cotangents, in feature units (T, v, log10 nₑ, log10 ρ), and P = P_EOS(T, ρ)
    T̄ = d(bar.temperature); vx̄ = d(bar.vx); vȳ = d(bar.vy); vz̄ = d(bar.vz); n̄ = d(bar.ne); ρ̄ = d(bar.rho)
    P̄ = d(bar.pgas)
    for y in 1:ny, x in 1:nx, m in 1:nm
        lnP, pT, pr = _mesh_pressure(model.eos, log(f[1, m, x, y]), f[6, m, x, y] * _LN10); g = P̄[m, x, y] * exp(lnP)
        fm_bar[1, m, x, y] += T̄[m, x, y] + g * pT / f[1, m, x, y]
        fm_bar[2, m, x, y] += vx̄[m, x, y]; fm_bar[3, m, x, y] += vȳ[m, x, y]; fm_bar[4, m, x, y] += vz̄[m, x, y]
        fm_bar[5, m, x, y] += n̄[m, x, y] * _LN10 * exp10(f[5, m, x, y])
        fm_bar[6, m, x, y] += ρ̄[m, x, y] * _LN10 * exp10(f[6, m, x, y]) + g * pr * _LN10
    end
    feature_bar = zeros(6, nz, nx, ny); z_bar = zeros(nz, nx, ny); vturb_bar = zeros(nz, nx, ny)
    B_bar = C == 4 ? ntuple(_ -> zeros(nz, nx, ny), 3) : nothing
    held_bar = zeros(C, nm, nx, ny); held_bar[1, :, :, :] .= d(bar.vturb)
    if C == 4
        for i in 1:3; held_bar[i+1, :, :, :] .= d(bar.magnetic[i]); end
    end
    # one scratch per task, reused across its columns
    _each_index(nx * ny, () -> (col=ColumnVJPScratch(model, nz), zc=zeros(nz), vb=zeros(C, nz), zb=zeros(nz),
                                v=zeros(C, nz)); chunk=1) do s, i
        x = mod1(i, nx); y = cld(i, nx); zc = s.zc; zc .= @view a.z[:, x, y]
        _mesh_column_vjp!(@view(feature_bar[:, :, x, y]), @view(z_bar[:, x, y]), model, a, x, y,
            @view(f[:, :, x, y]), @view(fm_bar[:, :, x, y]), s.col)
        vb = fill!(s.vb, 0.0); zb = fill!(s.zb, 0.0)
        _mesh_column_held_vjp!(vb, zb, model, zc, _held_column_variables!(s.v, a, x, y), @view(held_bar[:, :, x, y]))
        for k in 1:nz
            z_bar[k, x, y] += zb[k]; vturb_bar[k, x, y] = vb[1, k]
            if C == 4
                for i in 1:3; B_bar[i][k, x, y] = vb[i+1, k]; end
            end
        end
    end
    feature_bar, z_bar, vturb_bar, B_bar
end
