"""
FFNO populations are predicted on a height mesh, on every axis, unless `[population.mesh] enabled = false`.

The FFNO checkpoints were trained on simulation height grids: one set of heights shared by every column, 12-30 km
spacing through the photosphere and chromosphere and bottoms 1-2.5 Mm below the surface. Its vertical layers are
1-D convolutions over the grid index and its horizontal Fourier layers mix columns at the same index, so the
95-point log-tau column (spacing 30 km to several Mm, a different height at every point of every column) is far
outside that: H n2 is ~100x off in the chromosphere with the simulation's own T, v, ne and rho.

`MeshPopulationModel` maps each column from its log-tau points (HSE heights `z`) onto a mesh, calls the wrapped model
there and interpolates the populations back. The mesh is by default adaptive (`adaptive_population_mesh`: as fine as
the atmosphere's features need, from `bottom_m` to `top_m`), or fixed (`population_mesh`, or `heights_m`):
  * inside the column: log T, log ne, log rho log-linear in z, velocities linear (`interpolation = :cubic`: natural cubic
    splines in z of the same variables, C2, so that a column point crossing a mesh height leaves the objective smooth);
  * above its top: a transition region (ln T linear in z) to `corona_temperature_k` over `corona_transition_m`, then that
    temperature, hydrostatic from the column's top, rho and ne from the HSEMHS EOS table, velocities held; a column already
    hotter keeps its temperature (`corona_temperature_k` = 0: the top values held);
  * below its bottom (log tau500 ~ 1.4, 0.1-0.3 Mm deep): hydrostatic equilibrium with d ln T/d ln P = `nabla`
    (the near-adiabatic convection zone), rho and ne from the HSEMHS EOS table, velocities held;
  * back: populations log-linear in z (`:cubic`: ln n a natural cubic spline in z over the mesh).
The VJP is the transpose of these maps and the JVP their analytic tangent map, including the mesh extensions.
The JVP accepts `z_direction` for motion of the column heights on a fixed population mesh.

"""
struct PopulationMeshConfig{T<:AbstractFloat}
    bottom_m::T
    top_m::T
    spacing_m::T
    uniform_top_m::T
    stretch::T
    max_spacing_m::T
    nabla::T
    corona_temperature_k::T
    corona_transition_m::T
    heights_m::Vector{T}          # an explicit mesh (top first); empty: generated
    adaptive::Bool                # mesh from each atmosphere's features (adaptive_population_mesh)
    min_spacing_m::T
    growth::T
    lnT_step::T
    log_ne_step::T
    log_rho_step::T
    velocity_step_m_s::T
    extend::Bool                  # adaptive: from bottom_m to top_m; false: only between the columns' own lowest and highest point
    interpolation::Symbol         # column <-> mesh inside the column: :linear, or :cubic (natural cubic splines in z)
    function PopulationMeshConfig{T}(bottom_m,top_m,spacing_m,uniform_top_m,stretch,max_spacing_m,nabla,corona_temperature_k,
            corona_transition_m,heights_m=T[],adaptive=false,min_spacing_m=1.0e4,growth=1.2,lnT_step=0.05,log_ne_step=0.1,
            log_rho_step=0.1,velocity_step_m_s=1.0e3,extend=true,interpolation=:linear) where T
        bottom_m<uniform_top_m<=top_m || throw(ArgumentError("population mesh needs bottom_m < uniform_top_m <= top_m"))
        0<spacing_m<=max_spacing_m || throw(ArgumentError("population mesh needs 0 < spacing_m <= max_spacing_m"))
        stretch>=1 || throw(ArgumentError("population mesh stretch must be >= 1"))
        0<nabla<1 || throw(ArgumentError("population mesh nabla must lie in (0, 1)"))
        corona_temperature_k>=0 || throw(ArgumentError("population mesh corona_temperature_k must not be negative"))
        corona_transition_m>0 || throw(ArgumentError("population mesh corona_transition_m must be positive"))
        isempty(heights_m) || (length(heights_m)>=2 && issorted(heights_m;rev=true) && allunique(heights_m)) ||
            throw(ArgumentError("population mesh heights_m must hold at least two distinct heights, top first"))
        isempty(heights_m) || !adaptive || throw(ArgumentError("population mesh: heights_m and refinement = \"adaptive\" exclude each other"))
        0<min_spacing_m<=max_spacing_m || throw(ArgumentError("population mesh needs 0 < min_spacing_m <= max_spacing_m"))
        growth>1 || throw(ArgumentError("population mesh growth must be > 1"))
        min(lnT_step,log_ne_step,log_rho_step,velocity_step_m_s)>0 || throw(ArgumentError("population mesh refinement steps must be positive"))
        interpolation in (:linear,:cubic) || throw(ArgumentError("population mesh interpolation must be :linear or :cubic"))
        new{T}(bottom_m,top_m,spacing_m,uniform_top_m,stretch,max_spacing_m,nabla,corona_temperature_k,corona_transition_m,
            T.(heights_m),adaptive,min_spacing_m,growth,lnT_step,log_ne_step,log_rho_step,velocity_step_m_s,extend,interpolation)
    end
end
"""Defaults inside the range of the training grids (bottoms -1 to -2.5 Mm, spacing 12-30 km stretching to
100-160 km in the corona, tops up to 14.4 Mm). `heights_m` gives the mesh outright; `adaptive = true` builds it from
each atmosphere (`adaptive_population_mesh`) between the same `bottom_m` and `top_m`, with spacings from `min_spacing_m`
to `max_spacing_m`; with `extend = false` only between the columns' own lowest and highest point (no corona or deep
extension). `interpolation = :cubic` maps column <-> mesh with natural cubic splines in z instead of linearly: the
objective then stays smooth when a column point crosses a mesh height (linear: a kink there, where L-BFGS can stall)."""
PopulationMeshConfig(;bottom_m=-1.0e6,top_m=1.4e7,spacing_m=2.0e4,uniform_top_m=4.5e6,stretch=1.01,
    max_spacing_m=1.0e5,nabla=0.13,corona_temperature_k=0.0,corona_transition_m=2.4e5,heights_m=Float64[],adaptive=false,
    min_spacing_m=1.0e4,growth=1.2,lnT_step=0.05,log_ne_step=0.1,log_rho_step=0.1,velocity_step_m_s=1.0e3,extend=true,
    interpolation=:linear)=
    PopulationMeshConfig{Float64}(Float64.((bottom_m,top_m,spacing_m,uniform_top_m,stretch,max_spacing_m,nabla,
        corona_temperature_k,corona_transition_m))...,Float64.(heights_m),Bool(adaptive),
        Float64.((min_spacing_m,growth,lnT_step,log_ne_step,log_rho_step,velocity_step_m_s))...,Bool(extend),
        Symbol(interpolation))

"""Mesh heights [m], top first: `heights_m` when given; otherwise `spacing_m` up to `uniform_top_m`, then growing by
`stretch` per point up to `max_spacing_m`. An adaptive mesh starts as this one and is replaced at each prediction."""
function population_mesh(c::PopulationMeshConfig{T}) where T
    isempty(c.heights_m) || return copy(c.heights_m)
    z=T[c.bottom_m]; dz=c.spacing_m
    while z[end]<c.top_m
        z[end]>=c.uniform_top_m && (dz=min(dz*c.stretch,c.max_spacing_m))
        c.top_m-z[end]<1.5dz ? push!(z,c.top_m) : push!(z,z[end]+dz)
    end
    reverse!(z)
end

mutable struct MeshPopulationModel{M<:AbstractPopulationModel,E,T<:AbstractFloat} <: AbstractPopulationModel
    inner::M
    mesh::Vector{T}
    eos::E
    gravity::T
    nabla::T
    last_features::Any        # mesh features (a kept copy) and populations of the last prediction (reused by the VJP)
    last_populations::Any
    last_version::Int         # the FFNO request key of last_features (`next_inputs_version`)
    native_z::Bool            # also on a native z atmosphere ([population.mesh] enabled = true); columns stay Cartesian
    corona_temperature::Float64
    corona_transition::Float64
    adaptive::Union{Nothing,PopulationMeshConfig}   # set: the mesh follows each atmosphere (adaptive_population_mesh)
    interpolation::Symbol     # column <-> mesh: :linear or :cubic (PopulationMeshConfig)
    # spherical views (SphericalRuntime.jl) read the mesh populations themselves: with `keep_mesh_tangent` the JVP keeps
    # its mesh-population tangent (`mesh_tangent`, counted by `mesh_tangent_count`), and `mesh_population_bar` (the
    # features it belongs to, and a cotangent of the mesh populations) is added to the next VJP's before the FFNO's
    keep_mesh_tangent::Bool
    mesh_tangent::Any
    mesh_tangent_count::Int
    mesh_population_bar::Any
    # the derivative products of one linearization all read one atmosphere: its mesh features, their mesh atmosphere
    # (`_cached_mesh_features`, `_cached_mesh_atmosphere`) and the products' full-map work arrays (`_mesh_buffer`) are
    # kept instead of being rebuilt, gigabytes each on a full map, at every JVP and VJP
    feature_key::Any
    features::Any
    mesh_atmosphere::Any
    buffers::Dict{Any,Any}             # by name (or (name, sizes...)): work arrays and scratch pools
end
function MeshPopulationModel(inner::AbstractPopulationModel,config::PopulationMeshConfig,eos,gravity;native_z::Bool=false,
        log::Bool=true)
    gravity>0 || throw(ArgumentError("population mesh gravity must be positive"))
    log && !config.adaptive && _log_mesh("fixed",population_mesh(config))
    MeshPopulationModel(inner,population_mesh(config),eos,Float64(gravity),config.nabla,nothing,nothing,0,native_z,
        Float64(config.corona_temperature_k),Float64(config.corona_transition_m),config.adaptive ? config : nothing,
        config.interpolation,false,nothing,0,nothing,nothing,nothing,nothing,Dict{Any,Any}())
end

_mesh_active(model,atmosphere)=vertical_coordinate(atmosphere.grid)!==:z_m || model.native_z

"""Inner model of the mesh away from rank 0, where a rank only builds its own columns' mesh features and maps the mesh
populations back to them (`RootDistributedPopulationModel`); the prediction itself stays on rank 0."""
struct MeshFeaturesOnly <: AbstractPopulationModel end
predict_populations!(out,::MeshFeaturesOnly,atmosphere,cache=nothing)=error("population mesh: this rank only builds mesh features")

const _LN10=log(10.0)

"""ln P with ln rho(ln T, ln P) = `lnrho` (Newton on the HSEMHS table)."""
function _mesh_lnP(eos,lnT,lnrho)
    lnP=lnrho+log(1.380649e-23*exp(lnT)/eos.mass_per_H)
    for _ in 1:50
        r,d,_=WittBifrostEOS.lnrho_dY(eos,lnT,lnP)
        isfinite(r)&&isfinite(d)&&d>0 || throw(NonFiniteFeaturesError(
            "population mesh: EOS table has no state at T=$(exp(lnT)) K, rho=$(exp(lnrho))"))
        step=(lnrho-r)/d; lnP+=step
        abs(step)<1e-12 && return lnP
    end
    lnP
end

"""Deep extension below a column bottom (z_b, T_b, rho_b): hydrostatic, ln T = ln T_b + nabla (ln P - ln P_b).
Writes (ln T, log10 ne, log10 rho) at the heights `zs` (decreasing, all below z_b) into `out` (3, length(zs))."""
function _mesh_deep!(out,eos,g,nabla,zb,lnTb,lnrhob,zs)
    lnPb=_mesh_lnP(eos,lnTb,lnrhob); lnP=lnPb; z=zb
    rate(lp)=(r=WittBifrostEOS.state(eos,lnTb+nabla*(lp-lnPb),lp)[1]; isfinite(r) || throw(NonFiniteFeaturesError(
        "population mesh: deep extension left the EOS table")); exp(r)*g/exp(lp))   # d ln P / d depth
    for (m,target) in enumerate(zs)
        while z>target
            h=min(2.0e4,z-target)
            k1=rate(lnP); k2=rate(lnP+h/2*k1); k3=rate(lnP+h/2*k2); k4=rate(lnP+h*k3)
            lnP+=h/6*(k1+2k2+2k3+k4); z-=h
        end
        lnT=lnTb+nabla*(lnP-lnPb); r,n,_,_=WittBifrostEOS.state(eos,lnT,lnP)
        out[1,m]=lnT; out[2,m]=n/_LN10; out[3,m]=r/_LN10
    end
    out
end

"""Corona above a column's top (zt, T_t, rho_t): ln T linear in z from T_t to `Tc` over `transition`, then Tc (a hotter top keeps its T);
hydrostatic from the top. Writes (ln T, log10 ne, log10 rho) at the heights `zs` (decreasing, all above zt) into `out` (3, length(zs)).
Above the EOS table's low-pressure end the last state is held."""
function _mesh_corona!(out,eos,g,zt,lnTt,lnrhot,Tc,transition,zs)
    lnTc=max(log(Tc),lnTt); lnT(z)=lnTt+(lnTc-lnTt)*min((z-zt)/transition,1.0)
    lnP=_mesh_lnP(eos,lnTt,lnrhot); z=zt; held=false
    rate(zz,lp)=(r=WittBifrostEOS.state(eos,lnT(zz),lp)[1]; exp(r)*g/exp(lp))      # -d ln P / dz
    for m in length(zs):-1:1
        target=zs[m]
        while z<target && !held
            h=min(2.0e4,target-z)
            k1=rate(z,lnP); k2=rate(z+h/2,lnP-h/2*k1); k3=rate(z+h/2,lnP-h/2*k2); k4=rate(z+h,lnP-h*k3)
            next=lnP-h/6*(k1+2k2+2k3+k4)
            isfinite(next) ? (lnP=next; z+=h) : (held=true)
        end
        r,n,_,_=WittBifrostEOS.state(eos,lnT(z),lnP)
        out[1,m]=lnT(z); out[2,m]=n/_LN10; out[3,m]=r/_LN10
    end
    out
end

"""Interpolation variables of one log-tau column: (ln T, vx, vy, vz, log10 ne, log10 rho) by point."""
_mesh_column_variables(atmosphere,x,y)=_mesh_column_variables!(Matrix{Float64}(undef,6,size(atmosphere.temperature,1)),
    atmosphere,x,y)
function _mesh_column_variables!(a,atmosphere,x,y)
    nz=size(atmosphere.temperature,1)
    for k in 1:nz
        a[1,k]=log(atmosphere.temperature[k,x,y]); a[2,k]=atmosphere.vx[k,x,y]; a[3,k]=atmosphere.vy[k,x,y]
        a[4,k]=atmosphere.vz[k,x,y]; a[5,k]=log10(atmosphere.ne[k,x,y]); a[6,k]=log10(atmosphere.rho[k,x,y])
    end
    a
end

"""Mesh point m of a column: (:top,), (:inside,k,w) between points k and k+1 at weight w, or (:deep,). Inlined, as is
_spline_value: called with a view of the feature array (the production path) the compiler stopped inlining them in
_mesh_column!, and every mesh point boxed their arguments and results (219 kB per column instead of 35 kB)."""
@inline function _mesh_locate(zc,zeta,k)
    zeta>=zc[1] && return :top,1,0.0
    zeta<zc[end] && return :deep,length(zc),0.0
    while zc[k+1]>zeta; k+=1; end
    :inside,k,(zc[k]-zeta)/(zc[k]-zc[k+1])
end

# Natural cubic splines (`interpolation = :cubic`) through the points (x[i], Y[c,i]), x strictly monotone in either order.
# On [x_k, x_{k+1}] with h = x_{k+1} - x_k, B = (zeta - x_k)/h (the w of _mesh_locate, the u of _mesh_bracket), A = 1 - B:
#   s_c(zeta) = A Y[c,k] + B Y[c,k+1] + ((A^3 - A) M[c,k] + (B^3 - B) M[c,k+1]) h^2/6,
# the second derivatives M from h_{i-1} M_{i-1} + 2(h_{i-1} + h_i) M_i + h_i M_{i+1} = 6(d_i - d_{i-1}),
# d_i = (Y[c,i+1] - Y[c,i])/h_i, M_1 = M_n = 0. Linear in Y, C2 in zeta, and smooth in x also when a knot crosses zeta.

"""Solve the (symmetric, tridiagonal) spline system for `M[:,2:n-1]` from the right-hand sides `R[:,2:n-1]`; M_1 = M_n = 0."""
_spline_solve!(M,x,R)=_spline_solve!(M,x,R,zeros(length(x)),zeros(size(R,1),length(x)))
"""`_spline_solve!` with its work arrays `cp` (n) and `dp` (C, n) given (overwritten)."""
function _spline_solve!(M,x,R,cp,dp)
    n=length(x); C=size(R,1); fill!(M,zero(eltype(M))); n<=2 && return M
    fill!(cp,0.0); fill!(dp,0.0)
    for i in 2:n-1
        lo=x[i]-x[i-1]; hi=x[i+1]-x[i]; den=2(lo+hi)-(i>2 ? lo*cp[i-1] : 0.0)
        for c in 1:C; dp[c,i]=(R[c,i]-(i>2 ? lo*dp[c,i-1] : 0.0))/den; end
        cp[i]=hi/den
    end
    for c in 1:C; M[c,n-1]=dp[c,n-1]; end
    for i in n-2:-1:2, c in 1:C; M[c,i]=dp[c,i]-cp[i]*M[c,i+1]; end
    M
end

"""Second derivatives M (C, n) of the natural cubic splines through Y (C, n) at the knots x."""
_spline_second(x,Y)=(C=size(Y,1); n=length(x); _spline_second!(zeros(C,n),zeros(C,n),zeros(n),zeros(C,n),x,Y))
"""`_spline_second` into `M` (C, n), with work arrays `R` (C, n), `cp` (n), `dp` (C, n)."""
function _spline_second!(M,R,cp,dp,x,Y)
    n=length(x); C=size(Y,1); fill!(R,0.0)
    for i in 2:n-1, c in 1:C
        R[c,i]=6*((Y[c,i+1]-Y[c,i])/(x[i+1]-x[i])-(Y[c,i]-Y[c,i-1])/(x[i]-x[i-1]))
    end
    _spline_solve!(M,x,R,cp,dp)
end

"""Spline c on [x_k, x_{k+1}] at weight B."""
@inline function _spline_value(x,Y,M,c,k,B)
    A=1-B; h=x[k+1]-x[k]
    A*Y[c,k]+B*Y[c,k+1]+((A^3-A)*M[c,k]+(B^3-B)*M[c,k+1])*h^2/6
end

"""d s_c / d zeta on [x_k, x_{k+1}] at weight B."""
function _spline_slope(x,Y,M,c,k,B)
    A=1-B; h=x[k+1]-x[k]
    (Y[c,k+1]-Y[c,k])/h+((3B^2-1)*M[c,k+1]-(3A^2-1)*M[c,k])*h/6
end

"""Transpose of spline evaluations: for the cotangents G[c] of s_c at the points (k, B, G) of `points`, adds the
derivatives in Y to `Ybar` (C, n) and, unless `xbar` is nothing, those in the knots x to `xbar` (n)."""
_spline_vjp!(Ybar,xbar,x,Y,M,points)=(C=size(Y,1); n=length(x);
    _spline_vjp!(Ybar,xbar,x,Y,M,points,zeros(C,n),zeros(C,n),zeros(n),zeros(C,n)))
"""`_spline_vjp!` with its work arrays `Mbar`, `lambda`, `dp` (C, n) and `cp` (n) given (overwritten)."""
function _spline_vjp!(Ybar,xbar,x,Y,M,points,Mbar,lambda,cp,dp)
    n=length(x); C=size(Y,1); fill!(Mbar,0.0)
    for (k,B,G) in points
        A=1-B; h=x[k+1]-x[k]
        for c in 1:C
            g=G[c]; iszero(g) && continue
            Ybar[c,k]+=g*A; Ybar[c,k+1]+=g*B
            Mbar[c,k]+=g*(A^3-A)*h^2/6; Mbar[c,k+1]+=g*(B^3-B)*h^2/6
            if xbar!==nothing                 # A = (x_{k+1} - zeta)/h: dA/dx_k = A/h, dA/dx_{k+1} = B/h; h^2 explicitly
                sA=Y[c,k]-Y[c,k+1]+((3A^2-1)*M[c,k]-(3B^2-1)*M[c,k+1])*h^2/6
                sh=((A^3-A)*M[c,k]+(B^3-B)*M[c,k+1])*h/3
                xbar[k]+=g*(sA*A/h-sh); xbar[k+1]+=g*(sA*B/h+sh)
            end
        end
    end
    n<=2 && return Ybar
    lambda=_spline_solve!(lambda,x,Mbar,cp,dp)          # M = T^-1 R: Rbar = T^-1 Mbar, Tbar = -lambda M'
    for i in 1:n-1
        h=x[i+1]-x[i]; hbar=0.0
        for c in 1:C
            d=(Y[c,i+1]-Y[c,i])/h; dbar=6*(lambda[c,i]-lambda[c,i+1])
            Ybar[c,i+1]+=dbar/h; Ybar[c,i]-=dbar/h
            hbar-=dbar*d/h+2lambda[c,i]*M[c,i]+2lambda[c,i+1]*M[c,i+1]+lambda[c,i]*M[c,i+1]+lambda[c,i+1]*M[c,i]
        end
        xbar===nothing || (xbar[i+1]+=hbar; xbar[i]-=hbar)
    end
    Ybar
end

"""
The scratch of `_mesh_column!` for one task, reused column after column: the column's variables (6, nz), the spline's
work (cubic), the mesh points above and below the column and the extensions' values (3, nmesh).
"""
function MeshColumnScratch(nz::Integer,nm::Integer)
    (a=zeros(6,nz),M=zeros(6,nz),R=zeros(6,nz),cp=zeros(nz),dp=zeros(6,nz),deep=sizehint!(Int[],nm),top=sizehint!(Int[],nm),
     d=zeros(3,nm))
end

"""Mesh features `(6, nmesh)` (T, vx, vy, vz, log10 ne, log10 rho) of column (x, y); `scratch` (`MeshColumnScratch`)
spares its work arrays."""
function _mesh_column!(f,model,atmosphere,x,y,mesh=model.mesh;scratch=nothing)
    zc=@view atmosphere.z[:,x,y]; cubic=model.interpolation===:cubic
    if scratch===nothing
        a=_mesh_column_variables(atmosphere,x,y); M=cubic ? _spline_second(zc,a) : nothing
        deep=Int[]; top=Int[]; dtop=nothing; ddeep=nothing
    else
        a=_mesh_column_variables!(scratch.a,atmosphere,x,y)
        M=cubic ? _spline_second!(scratch.M,scratch.R,scratch.cp,scratch.dp,zc,a) : nothing
        deep=empty!(scratch.deep); top=empty!(scratch.top)
    end
    k=1
    for m in eachindex(mesh)
        kind,k,w=_mesh_locate(zc,mesh[m],k)
        kind===:deep && (push!(deep,m); continue)
        kind===:top && model.corona_temperature>0 && mesh[m]>zc[1] && (push!(top,m); continue)
        for c in 1:6
            f[c,m]=kind===:top ? a[c,1] : cubic ? _spline_value(zc,a,M,c,k,w) : (1-w)*a[c,k]+w*a[c,k+1]
        end
        f[1,m]=exp(f[1,m])
    end
    if !isempty(top)
        d=_mesh_corona!(scratch===nothing ? Matrix{Float64}(undef,3,length(top)) : view(scratch.d,:,1:length(top)),
            model.eos,model.gravity,zc[1],a[1,1],a[6,1]*_LN10,model.corona_temperature,model.corona_transition,view(mesh,top))
        for (i,m) in enumerate(top)
            f[1,m]=exp(d[1,i]); f[2,m]=a[2,1]; f[3,m]=a[3,1]; f[4,m]=a[4,1]; f[5,m]=d[2,i]; f[6,m]=d[3,i]
        end
    end
    if !isempty(deep)
        nz=length(zc); d=_mesh_deep!(scratch===nothing ? Matrix{Float64}(undef,3,length(deep)) : view(scratch.d,:,1:length(deep)),
            model.eos,model.gravity,model.nabla,zc[nz],a[1,nz],a[6,nz]*_LN10,view(mesh,deep))
        for (i,m) in enumerate(deep)
            f[1,m]=exp(d[1,i]); f[2,m]=a[2,nz]; f[3,m]=a[3,nz]; f[4,m]=a[4,nz]; f[5,m]=d[2,i]; f[6,m]=d[3,i]
        end
    end
    f
end

"""The fields of `atmosphere` (those present) that its mesh features are a function of, with the model's constants."""
_feature_inputs(a)=Tuple(x for x in (a.temperature,a.vx,a.vy,a.vz,a.vturb,a.pgas,a.rho,a.ne,a.z,a.logtau500,a.chi500,
    a.h_neutral,a.h_proton) if x!==nothing)
"""`_mesh_features` of `atmosphere`: the last ones while the mesh and every field are unchanged (`isequal`: the same
bits, -0.0 and NaN told apart)."""
function _cached_mesh_features(model,atmosphere)
    key=model.feature_key; inputs=_feature_inputs(atmosphere)
    key!==nothing && isequal(key[1],model.mesh) && length(key[2])==length(inputs) &&
        all(isequal(a,b) for (a,b) in zip(key[2],inputs)) && return model.features
    # one kept array, overwritten for each new state: the caches that take it compare versions, not arrays
    _,nx,ny=size(atmosphere.temperature)
    f=_mesh_features!(_mesh_buffer(model,:features,Float64,6,length(model.mesh),nx,ny),model,atmosphere)
    model.feature_key=_copy_fields!(key,model.mesh,inputs); model.features=f
    f
end
"""`(mesh, inputs)` copied into the arrays of `key` when they fit (the states of an inversion: no new arrays), else new
copies."""
function _copy_fields!(key,mesh,inputs)
    key!==nothing && length(key[1])==length(mesh) && length(key[2])==length(inputs) &&
        all(typeof(a)==typeof(b) && size(a)==size(b) for (a,b) in zip(key[2],inputs)) || return (copy(mesh),map(copy,inputs))
    copyto!(key[1],mesh); foreach(copyto!,key[2],inputs)
    key
end
"""
The FFNO request atmosphere of the mesh features `f` of request key `version` on the grid of `atmosphere` (or a grid):
kept while the version is, overwritten in place for the next (the same mesh and grid), else made.
"""
function _cached_mesh_atmosphere(model,atmosphere,f,version)
    grid=_grid(atmosphere); c=model.mesh_atmosphere
    # the mesh atmosphere's grid is the mesh with the columns' x and y (`_mesh_atmosphere`)
    same=c!==nothing && (c.grid===grid || c.grid.x==grid.x && c.grid.y==grid.y)
    same && c.version==version && return c.atmosphere
    reuse=same && c.mesh==model.mesh && size(c.atmosphere.temperature)==size(f)[2:4]
    m=reuse ? _mesh_atmosphere!(c.atmosphere,f) : _mesh_atmosphere(model,grid,f)
    model.mesh_atmosphere=(version=version,grid=grid,mesh=reuse ? c.mesh : copy(model.mesh),atmosphere=m)
    m
end
"""
Scratch objects of one kind that a model keeps for its threaded column loops (`_each_index`): `_pooled(model, key, make)`
is a `make` for one call's tasks that hands out kept objects, one per task, making new ones only when a call has more
tasks than any before. The column loops then allocate no scratch per call.
"""
mutable struct ScratchPool{S}
    items::Vector{S}
    next::Threads.Atomic{Int}
    lock::ReentrantLock
end
function _pooled(model,key,make)
    pool=get!(()->(first=make(); ScratchPool([first],Threads.Atomic{Int}(0),ReentrantLock())),model.buffers,key)
    _pool_make(pool,make)
end
function _pool_make(pool::ScratchPool{S},make) where S
    pool.next[]=0
    ()->begin
        i=Threads.atomic_add!(pool.next,1)+1
        lock(pool.lock) do
            while length(pool.items)<i; push!(pool.items,make()::S); end
            pool.items[i]
        end
    end
end

"""A kept work array of the model (`zeros` when new): its contents are the caller's to overwrite."""
function _mesh_buffer(model,key,::Type{T},dims...) where T
    b=get(model.buffers,key,nothing)
    b isa Array{T} && size(b)==dims && return b
    model.buffers[key]=zeros(T,dims...)
end

"""A kept, grow-only work vector of the model of at least `n` elements, for scratch lent to transfer plans: a plan keeps
the `Vector` it was lent, not its memory, so this one is resized, never replaced, and the plans of every mesh length
share its single allocation (a replaced vector would stay alive in each cached plan)."""
function _grow_buffer!(model,key,::Type{T},n::Int) where T
    b=get(model.buffers,key,nothing)
    b isa Vector{T} || return (model.buffers[key]=zeros(T,n))
    length(b)<n && resize!(b,n)
    b
end

_mesh_features(model,atmosphere)=_mesh_features!(Array{Float64}(undef,6,length(model.mesh),size(atmosphere.temperature,2),
    size(atmosphere.temperature,3)),model,atmosphere)
"""The mesh features of every column into `f` (6, nmesh, nx, ny); one column scratch per task. A column that leaves the EOS
table is NaN, so that the trial is rejected where the features are checked, on every rank alike."""
function _mesh_features!(f,model,atmosphere)
    nz,nx,ny=size(atmosphere.temperature); nm=length(model.mesh)
    _each_index(nx*ny,_pooled(model,(:column_scratch,nz,nm),()->MeshColumnScratch(nz,nm));chunk=1) do s,i
        x=mod1(i,nx); y=cld(i,nx)
        try
            _mesh_column!(@view(f[:,:,x,y]),model,atmosphere,x,y;scratch=s)
        catch e
            e isa NonFiniteFeaturesError || rethrow()
            f[:,:,x,y].=NaN
        end
    end
    f
end

"""
Adaptive mesh of `atmosphere` [m], top first, from `bottom_m` to `top_m`: fine where some column's features change
fast, coarse where every column is smooth. Each column is sampled every `min_spacing_m`/2 as the network sees it
(interpolated inside the column, the corona and deep extensions outside). On each probe interval the spacing that keeps
the change per mesh step of ln T within `lnT_step`, of log10 nₑ and log10 ρ within `log_ne_step` and `log_rho_step`, and
of each velocity component within `velocity_step_m_s` is taken, the smallest over all columns, clamped to
[`min_spacing_m`, `max_spacing_m`] and graded so that one step is at most `growth` times the next. One mesh serves
every column, as the fixed one does. With `extend = false` the mesh spans only the columns' own heights, from the
lowest bottom to the highest top over all columns: points are added between them, never outside.
"""
function adaptive_population_mesh(model::MeshPopulationModel,atmosphere)
    top,bottom=_adaptive_extent(model.adaptive,atmosphere); probe=_adaptive_probe(model.adaptive,top,bottom)
    _adaptive_mesh(model,top,bottom,probe,_adaptive_need(model,atmosphere,probe))
end

"""Top and bottom of the adaptive mesh: the configured ones, or with `extend = false` those of the columns."""
_adaptive_extent(c,atmosphere)=c.extend ? (Float64(c.top_m),Float64(c.bottom_m)) :
    (Float64(maximum(@view atmosphere.z[1,:,:])),Float64(minimum(@view atmosphere.z[end,:,:])))
_adaptive_probe(c,top,bottom)=collect(range(top,bottom;length=max(2,ceil(Int,2(top-bottom)/c.min_spacing_m)+1)))

"""Spacing each probe interval needs, the smallest over the columns of `atmosphere` (a minimum: any partition of the
columns, reduced with min, gives the same values)."""
function _adaptive_need(model,atmosphere,probe)
    c=model.adaptive; n=length(probe); dz=probe[1]-probe[2]
    nx,ny=size(atmosphere.temperature)[2:3]; columns=vec(CartesianIndices((nx,ny)))
    tasks=map(Iterators.partition(columns,max(1,cld(length(columns),4Threads.nthreads())))) do chunk
        Threads.@spawn begin
            local need=fill(Float64(c.max_spacing_m),n-1); local f=Matrix{Float64}(undef,6,n)
            for I in chunk
                _mesh_column!(f,model,atmosphere,I[1],I[2],probe)
                for i in 1:n-1
                    r=max(abs(log(f[1,i]/f[1,i+1]))/c.lnT_step,abs(f[5,i]-f[5,i+1])/c.log_ne_step,
                        abs(f[6,i]-f[6,i+1])/c.log_rho_step)
                    for v in 2:4; r=max(r,abs(f[v,i]-f[v,i+1])/c.velocity_step_m_s); end
                    r>0 && (need[i]=min(need[i],dz/r))
                end
            end
            need
        end
    end
    reduce((a,b)->min.(a,b),fetch.(tasks))
end

"""The adaptive mesh from the spacing `least` that the probe intervals need."""
function _adaptive_mesh(model,top,bottom,probe,least)
    c=model.adaptive; n=length(probe); dz=probe[1]-probe[2]
    # spacing at the probe heights, linear between them, graded: slope at most growth - 1, so one step is at most
    # growth times its neighbour
    h=clamp.([least[1];min.(least[1:end-1],least[2:end]);least[end]],c.min_spacing_m,c.max_spacing_m)
    a=(c.growth-1)*dz
    for i in 2:n; h[i]=min(h[i],h[i-1]+a); end
    for i in n-1:-1:1; h[i]=min(h[i],h[i+1]+a); end
    spacing(z)=(u=clamp((top-z)/dz,0,n-1); i=min(floor(Int,u),n-2); h[i+1]+(u-i)*(h[i+2]-h[i+1]))
    lowest(z,s)=min(spacing(z),spacing(z-s),minimum(@view(h[clamp(floor(Int,(top-z)/dz)+2,1,n):clamp(ceil(Int,(top-z+s)/dz),1,n)]);init=Inf))
    mesh=[top]
    while true
        z=mesh[end]; step=spacing(z)
        for _ in 1:3; step=lowest(z,step); end                 # the smallest spacing over the step itself
        z-step<=bottom+step/2 && (push!(mesh,bottom); break)
        push!(mesh,z-step)
    end
    eltype(model.mesh).(mesh)
end

"""The mesh for `atmosphere`: the fixed one, or the adaptive one rebuilt for it (dropping the cached prediction when it
changes)."""
function _mesh_for!(model,atmosphere)
    model.adaptive===nothing && return model.mesh
    _set_mesh!(model,adaptive_population_mesh(model,atmosphere))
end

function _set_mesh!(model,mesh;log::Bool=true)
    mesh==model.mesh && return mesh
    model.mesh=mesh; model.last_features=nothing; model.last_populations=nothing
    log && _log_mesh("adaptive",mesh)
    mesh
end

function _log_mesh(kind,mesh)
    d=-diff(mesh)
    println(_LOG_INDENT[],"POPULATION_MESH $kind heights=$(length(mesh)) spacing_km min=$(round(minimum(d)/1e3;digits=1)) ",
        "median=$(round(sort(d)[cld(length(d),2)]/1e3;digits=1)) max=$(round(maximum(d)/1e3;digits=1))")
end

# The prediction on the mesh needs only the global grid (x, y and the view), not the atmosphere: rank 0 runs it from the
# gathered mesh features alone (RootDistributedPopulationModel).
_mesh_atmosphere(model,atmosphere::Atmosphere3D,f)=_mesh_atmosphere(model,atmosphere.grid,f)
"""The fields of the mesh atmosphere `m` (`_mesh_atmosphere`'s) set to those of the features `f`, in place."""
function _mesh_atmosphere!(m,f)
    @views begin
        m.temperature.=f[1,:,:,:]; m.vx.=f[2,:,:,:]; m.vy.=f[3,:,:,:]; m.vz.=f[4,:,:,:]
        m.rho.=exp10.(f[6,:,:,:]); m.ne.=exp10.(f[5,:,:,:])
    end
    m
end
function _mesh_atmosphere(model,grid::Grid3D{T},f) where T
    nm=length(model.mesh); nx,ny=length(grid.x),length(grid.y)
    grid=Grid3D(VerticalAxis(:z_m,T.(model.mesh)),grid.x,grid.y)
    c(i)=T.(f[i,:,:,:]); z=repeat(reshape(T.(model.mesh),nm,1,1),1,nx,ny)
    Atmosphere3D(grid,c(1),c(2),c(3),c(4),zeros(T,nm,nx,ny);rho=T.(exp10.(f[6,:,:,:])),ne=T.(exp10.(f[5,:,:,:])),z=z)
end

_grid(atmosphere::Atmosphere3D)=atmosphere.grid
_grid(grid::Grid3D)=grid

"""
Predict the mesh populations of the features `f` and cache them (`last_features`, a kept copy, `last_populations`);
`atmosphere` may be the global grid alone. The request key is the held features' version when `f` equals them, else a
new one (`next_inputs_version`). Nothing is recorded until the prediction returns.
"""
function _mesh_predict!(model,atmosphere,f,::Type{T},levels) where T
    all(isfinite,f) || throw(NonFiniteFeaturesError("population mesh: the features of a column hold NaN or Inf, or left the EOS table"))
    grid=_grid(atmosphere); nm=length(model.mesh); nx,ny=length(grid.x),length(grid.y)
    held=model.last_features; same=held!==nothing && size(held)==size(f) && held==f
    version=same ? model.last_version : next_inputs_version()
    # the mesh populations of the current state: one kept array, overwritten by each new prediction (`last_populations`)
    model.last_features=nothing; model.last_populations=nothing
    pm=fill!(_mesh_buffer(model,:mesh_populations,T,nm,nx,ny,levels),zero(T)); set_population_inputs_key!(model.inner,version)
    predict_populations!(pm,model.inner,_cached_mesh_atmosphere(model,grid,f,version))
    lf=_mesh_buffer(model,:last_features,Float64,size(f)...); (same && lf===held) || copyto!(lf,f)
    model.last_features=lf; model.last_version=version; model.last_populations=pm
end

"""Mesh index pair and weight for a height: mesh[j] >= zeta >= mesh[j+1] (clamped to the mesh ends)."""
function _mesh_bracket(mesh,zeta)
    zeta>=mesh[1] && return 1,1,0.0
    zeta<=mesh[end] && return length(mesh),length(mesh),0.0
    # the last j with mesh[j] >= zeta, by bisection on the decreasing mesh (searchsortedlast(...; rev=true) allocated)
    lo=1; hi=length(mesh)
    @inbounds while hi-lo>1
        mid=(lo+hi)>>>1
        mesh[mid]>=zeta ? (lo=mid) : (hi=mid)
    end
    j=lo
    j,j+1,(mesh[j]-zeta)/(mesh[j]-mesh[j+1])
end

function predict_populations!(out::AbstractArray{T,4},model::MeshPopulationModel,atmosphere::Atmosphere3D,
        cache=nothing) where T
    _mesh_active(model,atmosphere) || return predict_populations!(out,model.inner,atmosphere,cache)
    size(out)[1:3]==size(atmosphere.temperature) || throw(DimensionMismatch("population shape differs from atmosphere"))
    atmosphere.z===nothing && throw(ArgumentError("population mesh needs the equilibrium heights z"))
    _mesh_for!(model,atmosphere)
    f=_cached_mesh_features(model,atmosphere)
    nz,nx,ny=size(atmosphere.temperature); levels=size(out,4)
    pm=_mesh_predict!(model,atmosphere,f,T,levels)
    _mesh_to_columns!(out,model.mesh,pm,atmosphere.z,model.interpolation===:cubic;make=_spline_pool(model,levels,nz))
end
"""The model's pooled spline scratch of the back-map (`_population_spline_scratch`)."""
_spline_pool(model,levels,nz)=(nm=length(model.mesh); _pooled(model,(:spline,levels,nm,nz),()->_population_spline_scratch(levels,nm,nz)))

"""The populations at the column heights `z` (nz, nx, ny) from the mesh populations `pm` (nmesh, nx, ny, levels): ln n
linear or a natural cubic spline in height."""
function _mesh_to_columns!(out,mesh,pm,z,cubic;make=()->_population_spline_scratch(size(out,4),length(mesh),size(z,1)))
    nz,nx,ny=size(z); levels=size(out,4)
    # one spline scratch per task, reused across its columns (a new one per column was ~5 GB per call on a full map);
    # `make`: the model's pooled ones (`_spline_pool`)
    _each_index(nx*ny,make;chunk=1) do s,i
        x=mod1(i,nx); y=cld(i,nx)
        L,M=cubic ? _mesh_log_spline!(s,mesh,pm,x,y) : (nothing,nothing)
        for k in 1:nz
            j0,j1,u=_mesh_bracket(mesh,z[k,x,y])
            for l in 1:levels
                out[k,x,y,l]=cubic && j0!=j1 ? exp(_spline_value(mesh,L,M,l,j0,u)) :
                    exp((1-u)*log(pm[j0,x,y,l])+u*log(pm[j1,x,y,l]))
            end
        end
    end
    out
end

"""ln of the mesh populations of column (x, y), (levels, nmesh), and their spline second derivatives, into the work
arrays of `s` (`_population_spline_scratch`)."""
function _mesh_log_spline!(s,mesh,pm,x,y)
    L=s.L
    for l in axes(pm,4), j in eachindex(mesh); L[l,j]=log(Float64(pm[j,x,y,l])); end
    L,_spline_second!(s.M,s.R,s.cp,s.dp,mesh,L)
end
"""The work arrays of the cubic population back-map (forward, JVP, VJP) for one task (levels, nmesh), (levels, nz)."""
_population_spline_scratch(levels,nm,nz)=(L=zeros(levels,nm),M=zeros(levels,nm),R=zeros(levels,nm),cp=zeros(nm),
    dp=zeros(levels,nm),Mbar=zeros(levels,nm),lambda=zeros(levels,nm),Lbar=zeros(levels,nm),G=zeros(levels,nz),
    Ld=zeros(levels,nm),Md=zeros(levels,nm),                     # the forward back-map's tangent (JVP)
    points=Tuple{Int,Float64,SubArray{Float64,1,Matrix{Float64},Tuple{Base.Slice{Base.OneTo{Int}},Int},true}}[])

function population_vjp!(feature_bar::AbstractArray{T,4},z_bar::AbstractArray{T,3},model::MeshPopulationModel,
        atmosphere::Atmosphere3D,population_bar::AbstractArray{T,4}) where T
    _mesh_active(model,atmosphere) || return population_vjp!(feature_bar,z_bar,model.inner,atmosphere,population_bar)
    _mesh_for!(model,atmosphere)
    nz,nx,ny=size(atmosphere.temperature); levels=size(population_bar,4); mesh=model.mesh; nm=length(mesh)
    f=_cached_mesh_features(model,atmosphere)
    pm=_mesh_populations(model,atmosphere,f,T,levels)
    fill!(feature_bar,zero(T)); fill!(z_bar,zero(T))
    pm_bar=_mesh_back_map_vjp!(fill!(_mesh_buffer(model,:pm_bar,T,nm,nx,ny,levels),zero(T)),z_bar,model,atmosphere,pm,
        population_bar)
    if model.mesh_population_bar!==nothing         # the spherical views' cotangent of the same mesh populations
        version,extra=model.mesh_population_bar; model.mesh_population_bar=nothing
        version==model.last_version || error("population mesh: the spherical views' population cotangent belongs to another state")
        pm_bar.+=extra
    end
    fm_bar=fill!(_mesh_buffer(model,:fm_bar,T,6,nm,nx,ny),zero(T)); zm_bar=fill!(_mesh_buffer(model,:zm_bar,T,nm,nx,ny),zero(T))
    set_population_inputs_key!(model.inner,model.last_version)      # f: the last prediction's features (`_mesh_populations`)
    population_vjp_fixed_heights!(fm_bar,zm_bar,model.inner,_cached_mesh_atmosphere(model,atmosphere,f,model.last_version),
        pm_bar)                                                         # mesh heights fixed: zm_bar unused
    _mesh_columns_vjp!(feature_bar,z_bar,model,atmosphere,f,fm_bar)
end

"""Transpose of the back-map from the mesh populations `pm` (nmesh, nx, ny, levels) to the column heights: adds the
mesh-population cotangent of `population_bar` (nz, nx, ny, levels) to `pm_bar` and its height cotangent to `z_bar`."""
function _mesh_back_map_vjp!(pm_bar,z_bar,model,atmosphere,pm,population_bar)
    nz,nx,ny=size(atmosphere.temperature); levels=size(population_bar,4); mesh=model.mesh; nm=length(mesh)
    # back-map: ln p(z_k) = (1-u) ln pm[j0] + u ln pm[j1]
    # one scratch per task, reused across its columns
    _each_index(nx*ny,_spline_pool(model,levels,nz);chunk=1) do s,i
        x=mod1(i,nx); y=cld(i,nx)
        if model.interpolation===:cubic          # ln p(z_k) = s_l(z_k), the spline through ln pm over the mesh
            L,M=_mesh_log_spline!(s,mesh,pm,x,y); points=empty!(s.points)
            for k in 1:nz
                j0,j1,u=_mesh_bracket(mesh,atmosphere.z[k,x,y])
                if j0==j1
                    for l in 1:levels; pm_bar[j0,x,y,l]+=population_bar[k,x,y,l]; end
                    continue
                end
                G=view(s.G,:,k)
                for l in 1:levels; G[l]=population_bar[k,x,y,l]*exp(_spline_value(mesh,L,M,l,j0,u)); end
                z_bar[k,x,y]+=sum(G[l]*_spline_slope(mesh,L,M,l,j0,u) for l in 1:levels)
                push!(points,(j0,u,G))
            end
            Lbar=_spline_vjp!(fill!(s.Lbar,0.0),nothing,mesh,L,M,points,s.Mbar,s.lambda,s.cp,s.dp)
            for l in 1:levels, j in 1:nm; pm_bar[j,x,y,l]+=Lbar[l,j]/pm[j,x,y,l]; end
        else
            for k in 1:nz
                zk=atmosphere.z[k,x,y]; j0,j1,u=_mesh_bracket(mesh,zk)
                for l in 1:levels
                    p=exp((1-u)*log(pm[j0,x,y,l])+u*log(pm[j1,x,y,l])); g=population_bar[k,x,y,l]*p
                    pm_bar[j0,x,y,l]+=g*(1-u)/pm[j0,x,y,l]; pm_bar[j1,x,y,l]+=g*u/pm[j1,x,y,l]
                    j0!=j1 && (z_bar[k,x,y]-=g*(log(pm[j1,x,y,l])-log(pm[j0,x,y,l]))/(mesh[j0]-mesh[j1]))
                end
            end
        end
    end
    pm_bar
end

"""Transpose of the mesh features of every column: adds the column feature and height cotangents of the mesh-feature
cotangents `fm_bar` (6, nmesh, nx, ny) at the mesh features `f` to `feature_bar` and `z_bar`."""
function _mesh_columns_vjp!(feature_bar,z_bar,model,atmosphere,f,fm_bar)
    nz,nx,ny=size(atmosphere.temperature)
    # one scratch per task, reused across its columns
    _each_index(nx*ny,_pooled(model,(:column_vjp,length(model.mesh),nz),()->ColumnVJPScratch(model,nz));chunk=1) do s,i
        x=mod1(i,nx); y=cld(i,nx)
        _mesh_column_vjp!(@view(feature_bar[:,:,x,y]),@view(z_bar[:,x,y]),model,atmosphere,x,y,
            @view(f[:,:,x,y]),@view(fm_bar[:,:,x,y]),s)
    end
    feature_bar,z_bar
end

"""Mesh populations of the current atmosphere: the last prediction when its mesh features are unchanged."""
function _mesh_populations(model,atmosphere,f,::Type{T},levels) where T
    model.last_features!==nothing && size(model.last_features)==size(f) && model.last_features==f &&
        size(model.last_populations,4)==levels && return model.last_populations
    _mesh_predict!(model,atmosphere,f,T,levels)
end

function population_jvp!(population_dot::AbstractArray{T,4},model::MeshPopulationModel,atmosphere::Atmosphere3D,
        feature_dot::AbstractArray{<:Real,4};z_direction=zeros(size(atmosphere.temperature))) where T
    _mesh_active(model,atmosphere) || return population_jvp_geometry!(population_dot,model.inner,atmosphere,feature_dot,z_direction)
    _mesh_for!(model,atmosphere)
    nz,nx,ny=size(atmosphere.temperature); levels=size(population_dot,4); mesh=model.mesh; nm=length(mesh)
    f=_cached_mesh_features(model,atmosphere); pm=_mesh_populations(model,atmosphere,f,T,levels)
    fm_dot=_mesh_tangents!(_mesh_buffer(model,:fm_dot,Float32,6,nm,nx,ny),model,atmosphere,f,feature_dot,z_direction)
    # the spherical views keep the mesh tangent (`mesh_tangent`): then it is a new array
    pm_dot=model.keep_mesh_tangent ? zeros(T,nm,nx,ny,levels) : fill!(_mesh_buffer(model,:pm_dot,T,nm,nx,ny,levels),zero(T))
    set_population_inputs_key!(model.inner,model.last_version)
    population_jvp!(pm_dot,model.inner,_cached_mesh_atmosphere(model,atmosphere,f,model.last_version),fm_dot)
    model.keep_mesh_tangent && (model.mesh_tangent=pm_dot; model.mesh_tangent_count+=1)
    _mesh_back_map_jvp!(population_dot,model,atmosphere,pm,pm_dot,z_direction)
end

"""The mesh-feature tangents `fm_dot` (6, nmesh, nx, ny) of every column, from its feature tangents `feature_dot`
(6, nz, nx, ny) and height tangents `z_direction` at the mesh features `f`."""
function _mesh_tangents!(fm_dot,model,atmosphere,f,feature_dot,z_direction)
    fill!(fm_dot,0); nz,nx,ny=size(atmosphere.temperature); nm=length(model.mesh)
    _each_index(nx*ny,_pooled(model,(:column_jvp,nm,nz),()->MeshTangentScratch(nz,nm));chunk=1) do s,i
        x=mod1(i,nx); y=cld(i,nx)
        _mesh_column_geometry_jvp!(@view(fm_dot[:,:,x,y]),model,atmosphere,x,y,@view(f[:,:,x,y]),@view(feature_dot[:,:,x,y]),
            @view(z_direction[:,x,y]);scratch=s)
    end
    fm_dot
end

"""Tangent of the back-map from the mesh populations `pm` to the column heights: the population tangents of the
mesh-population tangents `pm_dot` (nmesh, nx, ny, levels) and height tangents `z_direction`, into `population_dot`."""
function _mesh_back_map_jvp!(population_dot,model,atmosphere,pm,pm_dot,z_direction)
    nz,nx,ny=size(atmosphere.temperature); levels=size(population_dot,4); mesh=model.mesh; nm=length(mesh)
    # back-map: ln p(z_k) = (1-u) ln pm[j0] + u ln pm[j1] (cubic: the spline through ln pm), heights fixed
    cubic=model.interpolation===:cubic
    _each_index(nx*ny,_spline_pool(model,levels,nz);chunk=1) do s,i
        x=mod1(i,nx); y=cld(i,nx)
        if cubic
            L,M=_mesh_log_spline!(s,mesh,pm,x,y)
            Ld=s.Ld; for l in 1:levels, j in 1:nm; Ld[l,j]=Float64(pm_dot[j,x,y,l]/pm[j,x,y,l]); end
            Md=_spline_second!(s.Md,s.R,s.cp,s.dp,mesh,Ld)
        else
            L=M=Ld=Md=nothing
        end
        for k in 1:nz
            j0,j1,u=_mesh_bracket(mesh,atmosphere.z[k,x,y])
            for l in 1:levels
                population_dot[k,x,y,l]=if cubic && j0!=j1
                    exp(_spline_value(mesh,L,M,l,j0,u))*(_spline_value(mesh,Ld,Md,l,j0,u)+_spline_slope(mesh,L,M,l,j0,u)*z_direction[k,x,y])
                else
                    p=exp((1-u)*log(pm[j0,x,y,l])+u*log(pm[j1,x,y,l]))
                    p*((1-u)*pm_dot[j0,x,y,l]/pm[j0,x,y,l]+u*pm_dot[j1,x,y,l]/pm[j1,x,y,l]+
                        (j0==j1 ? 0.0 : (log(pm[j1,x,y,l])-log(pm[j0,x,y,l]))/(mesh[j1]-mesh[j0])*z_direction[k,x,y]))
                end
            end
        end
    end
    population_dot
end

"""Tangent map of `_mesh_column!` for column (x, y), heights fixed: column feature tangents `fd` (6, nz) to the
mesh-feature tangents `out` (6, nmesh)."""
function _mesh_column_jvp!(out,model,atmosphere,x,y,f,fd)
    _mesh_column_geometry_jvp!(out,model,atmosphere,x,y,f,fd,zeros(size(atmosphere.temperature,1)))
end

"""
The scratch of `_mesh_column_vjp!` for one task, reused column after column: the column's variables and their
cotangents (6, nz), the mesh points below and above the column, the spline points, and the extension's heights and
derivatives (3, nmesh).
"""
struct ColumnVJPScratch{T,E}
    a::Matrix{Float64}
    a_bar::Matrix{Float64}
    deep::Vector{Int}
    top::Vector{Int}
    inside::Vector{Tuple{Int,Float64,NTuple{6,Float64}}}
    heights::Vector{T}
    extension::Matrix{E}
    spline::Tuple{Matrix{Float64},Matrix{Float64},Matrix{Float64},Matrix{Float64},Matrix{Float64},Vector{Float64}}
                                                 # the cubic path's M, R, Mbar, lambda, dp (6, nz), and cp (nz)
end
ColumnVJPScratch(model,nz)=ColumnVJPScratch(zeros(6,nz),zeros(6,nz),Int[],Int[],Tuple{Int,Float64,NTuple{6,Float64}}[],
    similar(model.mesh,0),Matrix{Differential{3}}(undef,3,length(model.mesh)),
    (zeros(6,nz),zeros(6,nz),zeros(6,nz),zeros(6,nz),zeros(6,nz),zeros(nz)))
"""`heights[i] = mesh[points[i]]` (resized)."""
_take!(heights,mesh,points)=(resize!(heights,length(points)); for (i,m) in enumerate(points); heights[i]=mesh[m]; end; heights)

"""Transpose of `_mesh_column!` for column (x, y): mesh-feature cotangents `fb` (6, nmesh) to the column's
feature cotangents (6, nz) and height cotangents. `s`: a `ColumnVJPScratch`, reused across a task's columns."""
function _mesh_column_vjp!(feature_bar,z_bar,model,atmosphere,x,y,f,fb,
                           s=ColumnVJPScratch(model,size(atmosphere.temperature,1)))
    a=_mesh_column_variables!(s.a,atmosphere,x,y); zc=@view atmosphere.z[:,x,y]; mesh=model.mesh; nz=length(zc)
    a_bar=fill!(s.a_bar,0.0); k=1; deep=empty!(s.deep); top=empty!(s.top)
    cubic=model.interpolation===:cubic; inside=empty!(s.inside)
    for m in eachindex(mesh)
        kind,k,w=_mesh_locate(zc,mesh[m],k)
        kind===:deep && (push!(deep,m); continue)
        kind===:top && model.corona_temperature>0 && mesh[m]>zc[1] && (push!(top,m); continue)
        G=ntuple(c->fb[c,m]*(c==1 ? f[1,m] : 1.0),6)      # cotangents of the interpolated variables
        if kind===:top
            for c in 1:6; a_bar[c,1]+=G[c]; end
        elseif cubic
            push!(inside,(k,w,G))
        else
            w_bar=0.0
            for c in 1:6
                a_bar[c,k]+=G[c]*(1-w); a_bar[c,k+1]+=G[c]*w; w_bar+=G[c]*(a[c,k+1]-a[c,k])
            end
            d=zc[k]-zc[k+1]; z_bar[k]+=w_bar*(1-w)/d; z_bar[k+1]+=w_bar*w/d
        end
    end
    if !isempty(inside)
        M,R,Mbar,lambda,dp,cp=s.spline
        _spline_vjp!(a_bar,z_bar,zc,a,_spline_second!(M,R,cp,dp,zc,a),inside,Mbar,lambda,cp,dp)
    end
    if !isempty(deep)
        zs=_take!(s.heights,mesh,deep); zb=zc[nz]; lnT=a[1,nz]; lnrho=a[6,nz]*_LN10
        extension=_extension_differential!(view(s.extension,:,1:length(deep)),_mesh_deep!,model.eos,model.gravity,
            (model.nabla,),zb,lnT,lnrho,zs)
        pairing=_extension_pairing(fb,extension,deep)
        dz,dT,dr=pairing.partials
        a_bar[1,nz]+=dT; a_bar[6,nz]+=dr*_LN10; z_bar[nz]+=dz
        for m in deep, c in 2:4; a_bar[c,nz]+=fb[c,m]; end
    end
    if !isempty(top)
        top_z=_take!(s.heights,mesh,top); top_zt=zc[1]; top_lnT=a[1,1]; top_lnrho=a[6,1]*_LN10
        differential=_extension_differential!(view(s.extension,:,1:length(top)),_mesh_corona!,model.eos,model.gravity,
            (),top_zt,top_lnT,top_lnrho,(model.corona_temperature,model.corona_transition),top_z)
        pairing=_extension_pairing(fb,differential,top)
        dz,dT,dr=pairing.partials
        a_bar[1,1]+=dT; a_bar[6,1]+=dr*_LN10; z_bar[1]+=dz
        for m in top, c in 2:4; a_bar[c,1]+=fb[c,m]; end
    end
    for k in 1:nz
        feature_bar[1,k]+=a_bar[1,k]/atmosphere.temperature[k,x,y]
        for c in 2:6; feature_bar[c,k]+=a_bar[c,k]; end
    end
    feature_bar
end

"""Population-mesh settings of a run, or `nothing` when FFNO runs on the native grid (the default for native z, or
disabled). `slant`: that of the columns' view (`column_view`), nonzero when the columns are an inclined main view's
lines of sight; `dx`, `dy` the grid spacings."""
function population_mesh_options(config)
    config.population_mesh===nothing && return nothing
    columns=column_view(config.multi_camera,config.atmosphere.vertical_coordinate)
    (config=config.population_mesh,eos_table_file=config.equilibrium.eos_table_file,eos_model=config.equilibrium.eos_model,
     gravity=config.equilibrium.gravity_m_s2,native_z=config.atmosphere.vertical_coordinate===:z_m,
     slant=slant(columns),dx=config.synthesis.dx_m,dy=config.synthesis.dy_m)
end

"""Wrap `model` for prediction on the population mesh (`options` from `population_mesh_options`; `eos` the loaded
HSEMHS table, shared between species). Columns along an inclined view's lines of sight (`options.slant`) reach the
model through `ShearedPopulationModel`, which moves the mesh levels to vertical columns and back."""
wrap_population_mesh(model,::Nothing,eos=nothing;log::Bool=true)=model
function wrap_population_mesh(model,options,eos=WittBifrostEOS.load_table(options.eos_table_file;model=options.eos_model);log::Bool=true)
    t=get(options,:slant,(0.0,0.0))
    inner=model isa MeshFeaturesOnly || t==(0.0,0.0) ? model : ShearedPopulationModel(model,t,options.dx,options.dy)
    MeshPopulationModel(inner,options.config,eos,options.gravity;native_z=options.native_z,log=log)
end

_unwrap_population_model(model)=model
_unwrap_population_model(model::MeshPopulationModel)=_unwrap_population_model(model.inner)
