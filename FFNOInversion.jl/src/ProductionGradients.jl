"""Rank-local cotangents of the atmosphere after force reconstruction.

Every field is allocated so pullbacks can accumulate without optional-value
branches. Magnetic cotangents exist only when the primal atmosphere has B.
"""
mutable struct AtmosphereCotangent{T<:AbstractFloat,A<:AbstractArray{T,3},B,D<:Union{Nothing,A}}
    temperature::A
    vx::A
    vy::A
    vz::A
    vturb::A
    pgas::A
    rho::A
    ne::A
    z::A
    chi500::A
    magnetic_field::B
    delta_logrho::D           # q of a density correction (the control), or nothing when the atmosphere has none
end
AtmosphereCotangent(t,vx,vy,vz,vturb,pgas,rho,ne,z,chi500,magnetic_field)=
    AtmosphereCotangent(t,vx,vy,vz,vturb,pgas,rho,ne,z,chi500,magnetic_field,nothing)

function AtmosphereCotangent(atmosphere::Atmosphere3D{T}) where T
    shape=size(atmosphere.temperature); field()=zeros(T,shape)
    magnetic=atmosphere.magnetic_field===nothing ? nothing :
        MagneticField3D(field(),field(),field())
    AtmosphereCotangent(field(),field(),field(),field(),field(),field(),field(),field(),field(),field(),magnetic,
        atmosphere.delta_logrho===nothing ? nothing : field())
end

function _accumulate!(destination::AtmosphereCotangent,source::AtmosphereCotangent)
    for name in (:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:z,:chi500)
        getfield(destination,name).+=getfield(source,name)
    end
    if destination.delta_logrho!==nothing
        source.delta_logrho===nothing && throw(DimensionMismatch("density-correction cotangent is missing"))
        destination.delta_logrho.+=source.delta_logrho
    end
    if destination.magnetic_field!==nothing
        source.magnetic_field===nothing && throw(DimensionMismatch("magnetic cotangent is missing"))
        for name in (:Bx,:By,:Bz)
            getfield(destination.magnetic_field,name).+=getfield(source.magnetic_field,name)
        end
    end
    destination
end

function _zero_cotangent!(b::AtmosphereCotangent)
    for name in (:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:z,:chi500);fill!(getfield(b,name),0);end
    b.delta_logrho===nothing || fill!(b.delta_logrho,0)
    b.magnetic_field===nothing || foreach(n->fill!(getfield(b.magnetic_field,n),0),(:Bx,:By,:Bz))
    b
end
_cotangent_bytes(b::AtmosphereCotangent)=sum(sizeof(getfield(b,n)) for n in (:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:z,:chi500))+
    (b.magnetic_field===nothing ? 0 : 3sizeof(b.magnetic_field.Bx))+(b.delta_logrho===nothing ? 0 : sizeof(b.delta_logrho))

_zero_populations!(p::AbstractArray)=fill!(p,zero(eltype(p)))
_zero_populations!(p::AbstractDict)=(foreach(v->fill!(v,zero(eltype(v))),values(p));p)
_population_bytes(p::AbstractArray)=sizeof(p)
_population_bytes(p::AbstractDict)=sum(sizeof,values(p);init=0)

"""Buffers of the population exchange of the derivative products: rank 0 gathers the atmosphere and the feature tangents
of every species, or scatters their feature cotangents, through them. Arrays on the global grid are empty on other ranks.
A product calls `_population_exchange` once: the first species then regathers the atmosphere, the others reuse it."""
mutable struct PopulationExchange{T}
    atmosphere::Any                     # rank 0: the gathered global atmosphere, refilled in place
    gathered::Bool                      # `atmosphere` holds the state of the running product
    features::Array{T,4}                # 6×nz×lx×ly: local feature tangent or cotangent
    z::Array{T,3}                       # nz×lx×ly: local height tangent or cotangent
    global_features::Array{T,4}         # rank 0: 6×nz×nx×ny
    global_z::Array{T,3}                # rank 0: nz×nx×ny
    populations::Dict{Int,Array{T,4}}   # rank 0: nz×nx×ny×levels population tangent or cotangent, by level count
    scratch::Vector{T}                  # one tile of the features
    packed::Vector{T}                   # rank 0: every rank's population tile, packed (distribute_levels!, gather_levels!)
end
function PopulationExchange(::Type{T},distributed,context) where T
    grid=distributed.global_grid; tile=distributed.tile; root=isroot(context)
    nz=nlevels(grid); nx=length(grid.x); ny=length(grid.y); lx=length(tile.xrange); ly=length(tile.yrange)
    tilemax=maximum(length(t.xrange)*length(t.yrange) for t in
        (tile_for_rank(nx,ny,r,context.size;grid=tile.process_grid) for r in 0:context.size-1))
    PopulationExchange{T}(nothing,false,zeros(T,6,nz,lx,ly),zeros(T,nz,lx,ly),
        root ? zeros(T,6,nz,nx,ny) : zeros(T,0,0,0,0),root ? zeros(T,nz,nx,ny) : zeros(T,0,0,0),
        Dict{Int,Array{T,4}}(),zeros(T,6nz*tilemax),T[])
end
_exchange_bytes(e::PopulationExchange)=sizeof(e.features)+sizeof(e.z)+sizeof(e.global_features)+sizeof(e.global_z)+
    sum(sizeof,values(e.populations);init=0)+sizeof(e.scratch)+sizeof(e.packed)
"""Rank 0's buffer of packed population tiles, grown to the length of `value` at its first use; empty elsewhere and in
serial runs."""
function _packed_tiles(e::PopulationExchange,value,context)
    context.enabled && isroot(context) && length(e.packed)<length(value) || return e.packed
    resize!(e.packed,length(value))
    _log_line(context,"DERIVATIVE buffers (allocated once): packed population tiles; rank 0 "*
        "$(round(sizeof(e.packed)/2^20;digits=1)) MiB")
    e.packed
end
"""Rank 0's population tangent or cotangent on the global grid for `levels` levels, allocated at its first use."""
function _exchange_populations(e::PopulationExchange{T},grid,levels,context) where T
    isroot(context) || return nothing
    get!(e.populations,levels) do
        value=zeros(T,nlevels(grid),length(grid.x),length(grid.y),levels)
        _log_line(context,"DERIVATIVE buffers (allocated once): population exchange, $levels levels; rank 0 "*
            "$(round(sizeof(value)/2^20;digits=1)) MiB")
        value
    end
end
"""The atmosphere on rank 0, gathered in place once per product (collective)."""
function _gathered_atmosphere!(e::PopulationExchange,distributed,context)
    e.gathered && return e.atmosphere
    e.atmosphere=gather_atmosphere!(e.atmosphere,distributed,context,e.scratch); e.gathered=true
    e.atmosphere
end

"""Buffers of the regularization blocks' products and of the control tangent: one field (a derived variable's tangent,
a block's field cotangent, or a control's expanded tangent), one column, and the halo buffers by width."""
struct RegularizationWork{T}
    field::Array{T,3}
    column::Vector{T}
    halos::Dict{Int,HaloWork{T}}       # by halo width; −width: the padded cotangent of the gradient's horizontal terms
    values::Array{T,3}                 # a regularized variable (derived, or scaled) of the penalty and its gradient
end
RegularizationWork(::Type{T},a::Atmosphere3D) where T=
    RegularizationWork{T}(zeros(T,size(a.temperature)),zeros(T,size(a.temperature,1)),Dict{Int,HaloWork{T}}(),
        zeros(T,size(a.temperature)))
function _halo_work(work::RegularizationWork{T},width) where T
    get!(work.halos,width) do
        HaloWork(T,size(work.field)...,abs(width))
    end
end

"""Buffers of the derivative products (J v, Jᵀw, the objective gradient), allocated by the first product and reused by
every later one, so that an LM CG iteration or an L-BFGS gradient allocates no cotangent-sized arrays. A product owns
them only while it runs: `intrinsic`, `output` and `population` are shared by tangents and pullbacks; `bar` is the
atmosphere cotangent a pullback hands to its caller, `tangent` the control tangent of a JVP."""
struct DerivativeBuffers{T,C<:AtmosphereCotangent,P}
    intrinsic::Array{T,4}       # intrinsic spectrum cotangent or tangent
    output::Array{T,4}          # observed spectrum cotangent or tangent
    bar::C
    tangent::C
    population::P               # population cotangent or tangent, laid out as the workspace populations
    exchange::PopulationExchange{T}
    regularization::RegularizationWork{T}
end

function _derivative_buffers(problem,context)
    workspace=problem.workspace
    workspace.derivatives===nothing || return workspace.derivatives
    a=problem.distributed.local_atmosphere
    buffers=DerivativeBuffers(similar(workspace.intrinsic.data),similar(workspace.output.data),AtmosphereCotangent(a),
        AtmosphereCotangent(a),_population_bar(workspace.populations),
        PopulationExchange(eltype(workspace.intrinsic.data),problem.distributed,context),
        RegularizationWork(eltype(workspace.intrinsic.data),a))
    # halo buffers come later, by width: at most (nz·(lx+2w)·(ly+2w) + 4nz·w·(lx+ly+2w)) values each
    bytes=sizeof(buffers.intrinsic)+sizeof(buffers.output)+2_cotangent_bytes(buffers.bar)+
        _population_bytes(buffers.population)+_exchange_bytes(buffers.exchange)+sizeof(buffers.regularization.field)
    _log_line(context,"DERIVATIVE buffers (allocated once): intrinsic $(size(buffers.intrinsic)), output "*
        "$(size(buffers.output)), 2 atmosphere cotangents $(size(a.temperature)), population exchange; rank 0 "*
        "$(round(bytes/2^20;digits=1)) MiB, plus the gathered atmosphere")
    workspace.derivatives=buffers
end
"""The problem's regularization buffers (those of its derivative buffers, made by the first call)."""
_regularization_work(problem,context)=_derivative_buffers(problem,context).regularization

"""Start a product's population exchange: its first species regathers the atmosphere on rank 0."""
_population_exchange(buffers::DerivativeBuffers)=(buffers.exchange.gathered=false; buffers.exchange)

# ---------------------------------------------------------------------------
# Observation transpose
# ---------------------------------------------------------------------------

function _convolve_axis_vjp(output_bar::AbstractArray{T,4},kernel,axis::Int) where T
    length(kernel)==1 && return copy(output_bar)
    input_bar=zeros(T,size(output_bar)); radius=(length(kernel)-1)÷2
    for index in CartesianIndices(output_bar)
        coord=Tuple(index); norm=zero(T)
        for offset in -radius:radius
            1<=coord[axis]+offset<=size(output_bar,axis) || continue
            norm+=kernel[offset+radius+1]
        end
        for offset in -radius:radius
            pos=coord[axis]+offset
            1<=pos<=size(output_bar,axis) || continue
            source=CartesianIndex(ntuple(d->d==axis ? pos : coord[d],4))
            input_bar[source]+=output_bar[index]*kernel[offset+radius+1]/norm
        end
    end
    input_bar
end

function _distributed_spatial_vjp(output_bar::AbstractArray{T,4},kernel,axis::Int,
        distributed::DistributedAtmosphere,context::ParallelContext;tag::Int) where T
    radius=(length(kernel)-1)÷2; radius==0 && return copy(output_bar)
    lx,ly=size(output_bar,3),size(output_bar,4)
    radius<=min(lx,ly) || throw(ArgumentError("PSF radius exceeds local tile extent"))
    padded=zeros(T,size(output_bar,1),size(output_bar,2),lx+2radius,ly+2radius)
    for l in axes(output_bar,1),s in axes(output_bar,2),i in 1:lx,j in 1:ly
        for offset in -radius:radius
            ii=axis==3 ? i+radius+offset : i+radius
            jj=axis==4 ? j+radius+offset : j+radius
            padded[l,s,ii,jj]+=kernel[offset+radius+1]*output_bar[l,s,i,j]
        end
    end
    local_bar=copy(@view padded[:,:,radius+1:radius+lx,radius+1:radius+ly])
    tile=distributed.tile; cx,cy=tile.coordinates
    if axis==3
        left=_rank_at(tile,cx-1,cy); right=_rank_at(tile,cx+1,cy)
        send_left=copy(@view padded[:,:,1:radius,radius+1:radius+ly])
        send_right=copy(@view padded[:,:,radius+lx+1:radius+lx+radius,radius+1:radius+ly])
        if context.enabled
            _assert_mpi_thread(context)
            from_right=zeros(T,size(send_left)); from_left=zeros(T,size(send_right))
            MPI.Sendrecv!(send_left,from_right,context.comm;dest=something(left,MPI.PROC_NULL),
                sendtag=tag,source=something(right,MPI.PROC_NULL),recvtag=tag)
            MPI.Sendrecv!(send_right,from_left,context.comm;dest=something(right,MPI.PROC_NULL),
                sendtag=tag+1,source=something(left,MPI.PROC_NULL),recvtag=tag+1)
            right===nothing || (@views local_bar[:,:,lx-radius+1:lx,:].+=from_right)
            left===nothing || (@views local_bar[:,:,1:radius,:].+=from_left)
        end
        if left===nothing; @views local_bar[:,:,1:1,:].+=sum(send_left,dims=3); end
        if right===nothing; @views local_bar[:,:,lx:lx,:].+=sum(send_right,dims=3); end
    elseif axis==4
        down=_rank_at(tile,cx,cy-1); up=_rank_at(tile,cx,cy+1)
        send_down=copy(@view padded[:,:,radius+1:radius+lx,1:radius])
        send_up=copy(@view padded[:,:,radius+1:radius+lx,radius+ly+1:radius+ly+radius])
        if context.enabled
            _assert_mpi_thread(context)
            from_up=zeros(T,size(send_down)); from_down=zeros(T,size(send_up))
            MPI.Sendrecv!(send_down,from_up,context.comm;dest=something(down,MPI.PROC_NULL),
                sendtag=tag,source=something(up,MPI.PROC_NULL),recvtag=tag)
            MPI.Sendrecv!(send_up,from_down,context.comm;dest=something(up,MPI.PROC_NULL),
                sendtag=tag+1,source=something(down,MPI.PROC_NULL),recvtag=tag+1)
            up===nothing || (@views local_bar[:,:,:,ly-radius+1:ly].+=from_up)
            down===nothing || (@views local_bar[:,:,:,1:radius].+=from_down)
        end
        if down===nothing; @views local_bar[:,:,:,1:1].+=sum(send_down,dims=4); end
        if up===nothing; @views local_bar[:,:,:,ly:ly].+=sum(send_up,dims=4); end
    else
        throw(ArgumentError("distributed spatial VJP axis must be 3 or 4"))
    end
    local_bar
end

function observation_vjp!(intrinsic_bar,output_bar,::IdentityObservation,
        intrinsic::SpectralCube,distributed,context)
    size(intrinsic_bar)==size(output_bar)==size(intrinsic.data) || throw(DimensionMismatch(
        "observation VJP arrays differ"))
    copyto!(intrinsic_bar,output_bar)
end

function observation_vjp!(intrinsic_bar,output_bar,model::GaussianPSFObservation,
        intrinsic::SpectralCube{T},distributed,context) where T
    size(intrinsic_bar)==size(output_bar)==size(intrinsic.data) || throw(DimensionMismatch(
        "observation VJP arrays differ"))
    ky=_kernel(T,T(model.spatial_fwhm_y_m),T(model.dy_m))
    kx=_kernel(T,T(model.spatial_fwhm_x_m),T(model.dx_m))
    spectral_kernel=model.spectral_fwhm_m==0 ? T[one(T)] :
        _kernel(T,T(model.spectral_fwhm_m),_uniform_spacing(intrinsic.wavelength_m))
    ybar=_distributed_spatial_vjp(output_bar,ky,4,distributed,context;tag=710)
    xbar=_distributed_spatial_vjp(ybar,kx,3,distributed,context;tag=712)
    copyto!(intrinsic_bar,_convolve_axis_vjp(xbar,spectral_kernel,1))
end

# ---------------------------------------------------------------------------
# Scalar formal-solver and opacity pullbacks
# ---------------------------------------------------------------------------

@inline function _formal_weights_derivative(dt)
    if dt>40
        w1=zero(dt); w2=inv(dt); w3=one(dt)-w2
        return w1,w2,w3,zero(dt),-inv(dt^2),inv(dt^2)
    elseif dt>0.01
        w1=exp(-dt); e=-expm1(-dt); u0=e/dt; w2=u0-w1; w3=one(dt)-u0
        dw1=-w1; du0=(dt*w1-e)/dt^2
        return w1,w2,w3,dw1,du0-dw1,-du0
    end
    w1=evalpoly(dt,_W1_SERIES)
    w1,evalpoly(dt,_W2_SERIES),evalpoly(dt,_W3_SERIES),-w1,evalpoly(dt,_DW2_SERIES),evalpoly(dt,_DW3_SERIES)
end

_formal_solve_vjp!(chi_bar,eta_bar,z_bar,solver::ScalarFormalSolver,chi,eta,z,output_bar;incident=nothing)=
    _formal_solve_vjp!(chi_bar,eta_bar,z_bar,solver,chi,eta,z,output_bar,ColumnWorkspace(eltype(chi),size(chi,1),0);incident)
"""The pullback of `formal_solve!`; its sub-step arrays and the intensity entering each step are the workspace's. A given
`incident` intensity is a constant: nothing flows back from it."""
function _formal_solve_vjp!(chi_bar,eta_bar,z_bar,::ScalarFormalSolver,chi,eta,z,output_bar,work::ColumnWorkspace;
        incident=nothing)
    nz,nlambda=size(chi); length(output_bar)==nlambda || throw(DimensionMismatch(
        "formal-solver cotangent wavelength count differs"))
    fill!(chi_bar,zero(eltype(chi_bar))); fill!(eta_bar,zero(eltype(eta_bar)))
    T=eltype(chi)
    c=work.c; e=work.e; s=work.s; I=work.I; c_bar=work.c_bar; s_bar=work.s_bar
    intensity_before=work.intensity_before
    for l in 1:nlambda
        # forward: the intensity entering each step (sub-steps follow formal_solve!)
        fill!(intensity_before,zero(T))
        intensity=incident===nothing ? eta[nz,l]/chi[nz,l] : T(incident)
        for k in nz-1:-1:1
            intensity_before[k]=intensity
            m=_substeps(chi[k+1,l],chi[k,l],eta[k+1,l],eta[k,l]); h=abs(z[k+1]-z[k])/m
            for q in 0:m
                c[q+1]=_substep_value(chi[k+1,l],chi[k,l],q,m); e[q+1]=_substep_value(eta[k+1,l],eta[k,l],q,m)
                s[q+1]=e[q+1]/c[q+1]
            end
            for q in 1:m
                w1,w2,w3,_,_,_=_formal_weights_derivative(h*(c[q]+c[q+1])/2)
                intensity=w1*intensity+w2*s[q]+w3*s[q+1]
            end
        end
        # reverse, step by step from the top; each step's sub-points are recomputed from its two grid points
        intensity_bar=output_bar[l]
        for k in 1:nz-1
            dz=z[k+1]-z[k]
            m=_substeps(chi[k+1,l],chi[k,l],eta[k+1,l],eta[k,l]); h=abs(dz)/m
            I[1]=intensity_before[k]
            for q in 0:m
                c[q+1]=_substep_value(chi[k+1,l],chi[k,l],q,m); e[q+1]=_substep_value(eta[k+1,l],eta[k,l],q,m)
                s[q+1]=e[q+1]/c[q+1]; c_bar[q+1]=zero(T); s_bar[q+1]=zero(T)
            end
            for q in 1:m
                w1,w2,w3,_,_,_=_formal_weights_derivative(h*(c[q]+c[q+1])/2)
                I[q+1]=w1*I[q]+w2*s[q]+w3*s[q+1]
            end
            for q in m:-1:1
                average_chi=(c[q]+c[q+1])/2
                w1,w2,w3,dw1,dw2,dw3=_formal_weights_derivative(h*average_chi)
                dt_bar=intensity_bar*(dw1*I[q]+dw2*s[q]+dw3*s[q+1])
                s_bar[q]+=intensity_bar*w2; s_bar[q+1]+=intensity_bar*w3
                intensity_bar*=w1
                c_bar[q]+=dt_bar*h/2; c_bar[q+1]+=dt_bar*h/2
                dz_bar=dt_bar*sign(dz)*average_chi/m
                z_bar[k+1]+=dz_bar; z_bar[k]-=dz_bar
            end
            # sub-point values -> grid values: s = e/c, c and e log-linear in q/m between points k+1 and k
            for q in 0:m
                cb=c_bar[q+1]-s_bar[q+1]*s[q+1]/c[q+1]; eb=s_bar[q+1]/c[q+1]
                if q==0
                    chi_bar[k+1,l]+=cb; eta_bar[k+1,l]+=eb
                elseif q==m
                    chi_bar[k,l]+=cb; eta_bar[k,l]+=eb
                else
                    t=q/m
                    chi_bar[k+1,l]+=cb*c[q+1]*(1-t)/chi[k+1,l]; chi_bar[k,l]+=cb*c[q+1]*t/chi[k,l]
                    eta_bar[k+1,l]+=eb*e[q+1]*(1-t)/eta[k+1,l]; eta_bar[k,l]+=eb*e[q+1]*t/eta[k,l]
                end
            end
        end
        if incident===nothing
            eta_bar[nz,l]+=intensity_bar/chi[nz,l]
            chi_bar[nz,l]-=intensity_bar*eta[nz,l]/chi[nz,l]^2
        end
    end
    chi_bar,eta_bar,z_bar
end

function add_opacity_emissivity_vjp! end

function add_opacity_emissivity_vjp!(atmosphere_bar,population_bar,population_lookup,
        chi_bar,eta_bar,::TabulatedOpacityModel,wavelength,atmosphere,x,y,populations)
    nothing
end

@inline function _planck_temperature_derivative(lambda,temperature)
    value=source_planck(lambda,temperature)
    argument=_H*_C/(lambda*_KB*temperature)
    value*argument/temperature/(one(argument)-exp(-argument))
end

function add_opacity_emissivity_vjp!(atmosphere_bar,population_bar,population_lookup,
        chi_bar,eta_bar,model::FFNOTransition,wavelength,atmosphere,x,y,populations)
    populations===nothing && throw(ArgumentError("FFNO transition VJP requires populations"))
    for k in axes(chi_bar,1),l in axes(chi_bar,2)
        temp=atmosphere.temperature[k,x,y]; vz=los_velocity(atmosphere,k,x,y)
        vturb=atmosphere.vturb[k,x,y]; lambda=wavelength[l]
        thermal=2*_KB*temp/model.atomic_mass_kg+vturb^2
        width=model.wavelength0_m/_C*sqrt(thermal)
        shifted=lambda*(1+vz/_C); q=(shifted-model.wavelength0_m)/width
        profile=exp(-q^2)/(sqrt(pi)*width)
        nl=populations[k,x,y,model.lower_level]; nu=populations[k,x,y,model.upper_level]
        difference=nl-nu; difference<=0 && continue
        coefficient=model.oscillator_strength*1e-24
        extinction=coefficient*difference*profile
        source=source_planck(lambda,temp)
        extinction_bar=chi_bar[k,l]+eta_bar[k,l]*source
        source_bar=eta_bar[k,l]*extinction
        population_bar[k,x,y,model.lower_level]+=extinction_bar*coefficient*profile
        population_bar[k,x,y,model.upper_level]-=extinction_bar*coefficient*profile
        profile_bar=extinction_bar*coefficient*difference
        width_bar=profile_bar*profile*(2q^2-one(q))/width
        shifted_bar=profile_bar*profile*(-2q)/width
        atmosphere_bar.temperature[k,x,y]+=source_bar*_planck_temperature_derivative(lambda,temp)+
            width_bar*width*(_KB/model.atomic_mass_kg)/thermal
        atmosphere_bar.vturb[k,x,y]+=width_bar*width*vturb/thermal
        add_los_cotangent!(atmosphere_bar,atmosphere,k,x,y,shifted_bar*lambda/_C)
    end
    nothing
end

function add_opacity_emissivity_vjp!(atmosphere_bar,population_bar,population_lookup,
        chi_bar,eta_bar,model::KuruczLTEModel,wavelength,atmosphere,x,y,populations;work=nothing)
    model.eos===nothing || return _analytic_wittmann_vjp!(atmosphere_bar,chi_bar,eta_bar,model,wavelength,atmosphere,x,y)
    for line in model.lines,k in axes(chi_bar,1),l in axes(chi_bar,2)
        temp=atmosphere.temperature[k,x,y]; rho=atmosphere.rho[k,x,y]
        vz=los_velocity(atmosphere,k,x,y); vturb=atmosphere.vturb[k,x,y]; lambda=wavelength[l]
        boltzmann=exp(-line.lower_energy_j/(_KB*temp)); lower=rho*boltzmann
        thermal=2*_KB*temp/(56*1.66053906660e-27)+vturb^2
        width=line.wavelength0_m/_C*sqrt(thermal)
        shifted=lambda*(1+vz/_C); q=(shifted-line.wavelength0_m)/width
        profile=exp(-q^2)/(sqrt(pi)*width); coefficient=1e-2*10^line.loggf
        extinction=coefficient*lower*profile; source=source_planck(lambda,temp)
        extinction_bar=chi_bar[k,l]+eta_bar[k,l]*source
        source_bar=eta_bar[k,l]*extinction; lower_bar=extinction_bar*coefficient*profile
        profile_bar=extinction_bar*coefficient*lower
        width_bar=profile_bar*profile*(2q^2-one(q))/width
        shifted_bar=profile_bar*profile*(-2q)/width
        atmosphere_bar.rho[k,x,y]+=lower_bar*boltzmann
        atmosphere_bar.temperature[k,x,y]+=lower_bar*lower*line.lower_energy_j/(_KB*temp^2)+
            width_bar*width*(_KB/(56*1.66053906660e-27))/thermal+
            source_bar*_planck_temperature_derivative(lambda,temp)
        atmosphere_bar.vturb[k,x,y]+=width_bar*width*vturb/thermal
        add_los_cotangent!(atmosphere_bar,atmosphere,k,x,y,shifted_bar*lambda/_C)
    end
    nothing
end

"""Numerical local pullback for opaque C-backed opacity kernels.

This perturbs one column scalar at a time but never reruns force balance,
population inference, the formal solution, or the distributed forward model.
Retained only as a validation oracle; production Kurucz uses native forward AD.
"""
function _opaque_opacity_vjp!(atmosphere_bar,chi_bar,eta_bar,model,wavelength,
        atmosphere,x,y,populations;relative_step=1e-5)
    nz,nlambda=size(chi_bar); T=eltype(chi_bar)
    function pairing()
        chi=zeros(T,nz,nlambda); eta=zeros(T,nz,nlambda)
        add_opacity_emissivity!(chi,eta,model,wavelength,atmosphere,x,y,populations)
        sum(chi.*chi_bar)+sum(eta.*eta_bar)
    end
    # off the vertical the Doppler shift reads n·v, so vx and vy are perturbed too
    velocities=is_vertical(atmosphere.grid.view) ? ((:vz,atmosphere_bar.vz),) :
        ((:vx,atmosphere_bar.vx),(:vy,atmosphere_bar.vy),(:vz,atmosphere_bar.vz))
    for (name,bar) in ((:temperature,atmosphere_bar.temperature),velocities...,
            (:vturb,atmosphere_bar.vturb),(:pgas,atmosphere_bar.pgas),
            (:rho,atmosphere_bar.rho),(:ne,atmosphere_bar.ne))
        values=getfield(atmosphere,name); values===nothing && continue
        for k in 1:nz
            center=values[k,x,y]; h=T(relative_step)*max(abs(center),one(T))
            values[k,x,y]=center+h; plus=pairing()
            values[k,x,y]=center-h; minus=pairing()
            values[k,x,y]=center; bar[k,x,y]+=(plus-minus)/(2h)
        end
    end
    nothing
end

_population_bar(populations::AbstractArray)=zeros(eltype(populations),size(populations))
_population_bar(populations::AbstractDict)=Dict(key=>zeros(eltype(value),size(value))
    for (key,value) in populations)

function _population_lookup(populations::AbstractArray,population_bar,source)
    source===populations || throw(ArgumentError(
        "synthesis contributor populations are not owned by the active population workspace"))
    population_bar
end


function _population_lookup(populations::AbstractDict,population_bar::AbstractDict,source)
    for (key,value) in populations
        value===source && return population_bar[key]
    end
    throw(ArgumentError(
        "synthesis contributor populations are not owned by the active population workspace"))
end

function synthesis_vjp!(atmosphere_bar::AtmosphereCotangent,model::MockIntensitySynthesizer,
        redistribution,atmosphere,populations,intrinsic,intrinsic_bar,cache=nothing;
        population_bar=_population_bar(populations))
    _zero_populations!(population_bar)
    coupling=redistribution isa MockPRD ? redistribution.coupling : one(eltype(populations))
    for x in axes(intrinsic_bar,3),y in axes(intrinsic_bar,4)
        column_bar=zero(eltype(populations))
        for l in axes(intrinsic_bar,1)
            profile=exp(-((intrinsic.wavelength_m[l]-model.line_center_m)/model.width_m)^2)
            column_bar+=coupling*profile*intrinsic_bar[l,1,x,y]
        end
        @views population_bar[:,x,y,1].+=column_bar
    end
    population_bar
end

function synthesis_vjp!(atmosphere_bar::AtmosphereCotangent,model::MixedIntensitySynthesizer,
        redistribution,atmosphere,populations,intrinsic,intrinsic_bar,cache=nothing;
        population_bar=_population_bar(populations))
    redistribution isa NonPRD || throw(ArgumentError("mixed synthesis VJP supports non-PRD only"))
    _zero_populations!(population_bar)
    _mixed_synthesis_vjp!(atmosphere_bar,population_bar,model,atmosphere,populations,
        intrinsic.wavelength_m,intrinsic_bar;stokes=intrinsic.stokes.components)
    population_bar
end

"""VJP of the region synthesis: each region's slice of `intrinsic_bar`, on that region's vacuum grid."""
function synthesis_vjp!(atmosphere_bar::AtmosphereCotangent,setups::AbstractVector{<:RegionSynthesisSetup},
        redistribution,atmosphere,populations,intrinsic,intrinsic_bar,cache=nothing;
        population_bar=_population_bar(populations))
    redistribution isa NonPRD || throw(ArgumentError("mixed synthesis VJP supports non-PRD only"))
    _zero_populations!(population_bar)
    for (setup,range) in zip(setups,_region_ranges(intrinsic.wavelength_m,setups))
        _mixed_synthesis_vjp!(atmosphere_bar,population_bar,setup.synthesizer,atmosphere,populations,
            setup.wavelength_vacuum_m,@view(intrinsic_bar[range,:,:,:]);stokes=intrinsic.stokes.components)
    end
    population_bar
end

"""Pull the synthesis back column by column. Columns write only their own `[:, x, y]` cotangents and perturb only their
own atmosphere cells, and the opacity kernels are those the forward synthesis already runs on every thread, so the
columns run in parallel (`threaded=false`: in order on this task; the result is the same to the bit)."""
function _mixed_synthesis_vjp!(atmosphere_bar,population_bar,model::MixedIntensitySynthesizer,atmosphere,
        populations,wavelength,intrinsic_bar;threaded::Bool=true,stokes=nothing)
    model.solver isa ScalarFormalSolver || throw(ArgumentError(
        "production synthesis VJP requires ScalarFormalSolver"))
    lookup(source)=_population_lookup(populations,population_bar,source)
    nz,nx,ny=size(atmosphere.temperature); nlambda=length(wavelength); T=eltype(intrinsic_bar)
    ncolumns=nx*ny;ntasks=threaded ? max(1,min(Threads.nthreads(),ncolumns)) : 1
    # one task per thread, each with a pooled workspace, taking the next column from a shared counter (as the JVP)
    works=_acquire_workspaces(T,nz,nlambda,ntasks)
    try
        next=Threads.Atomic{Int}(1)
        pull(work,last)=begin
            chi=@view(work.chi[:,1:nlambda]); eta=@view(work.eta[:,1:nlambda])
            chi_bar=@view(work.chi_bar[:,1:nlambda]); eta_bar=@view(work.eta_bar[:,1:nlambda])
            while (i=Threads.atomic_add!(next,1))<=ncolumns
                x=(i-1)%nx+1; y=(i-1)÷nx+1
                # a column without cotangent adds only zeros (a dense LM row seeds one pixel)
                all(iszero,@view(intrinsic_bar[:,1,x,y])) ||
                    _mixed_synthesis_column_vjp!(atmosphere_bar,population_bar,lookup,chi,eta,chi_bar,eta_bar,work.z_bar,
                        model,atmosphere,populations,wavelength,intrinsic_bar,x,y,work)
                i>=last && break
            end
        end
        if threaded
            pull(first(works),1)            # the first column alone, as _each_index does
            _wait_all_rethrow([Threads.@spawn(pull(work,ncolumns)) for work in works])
        else
            pull(only(works),ncolumns)
        end
    finally
        _release_workspaces!(works)
    end
    population_bar
end

"""Wait for every task, then throw the first failure as itself (not wrapped in `TaskFailedException`), so the threaded
pullback fails as the serial one does and no task is still writing when the caller handles the error."""
function _wait_all_rethrow(tasks)
    failure=nothing
    for task in tasks
        try
            wait(task)
        catch exception
            failure===nothing && (failure=exception isa TaskFailedException ? exception.task.exception : exception)
        end
    end
    failure===nothing || throw(failure)
    nothing
end

function _mixed_synthesis_column_vjp!(atmosphere_bar,population_bar,lookup,chi,eta,chi_bar,eta_bar,z_bar,
        model,atmosphere,populations,wavelength,intrinsic_bar,x,y,work::ColumnWorkspace;incident=nothing)
    T=eltype(chi)
    fill!(chi,zero(T)); fill!(eta,zero(T)); fill!(z_bar,zero(T))
    for contributor in model.contributors
        source=contributor.populations===nothing ? populations : contributor.populations
        _add_opacity!(chi,eta,contributor.model,wavelength,atmosphere,x,y,source,work)
    end
    if _axis_integration(atmosphere)
        # formal_column!: χ' = wχ, η' = wη with w = τ500/χ500 integrated in s = -ln τ500, or w = m/ρ in s = -ln m (native, fixed)
        weight=_axis_weight!(work.weight,atmosphere,x,y);nl=size(chi,2)
        chiw=@view(work.chiw[:,1:nl]); etaw=@view(work.etaw[:,1:nl]); chiw.=chi.*weight; etaw.=eta.*weight
        _formal_solve_vjp!(chi_bar,eta_bar,z_bar,model.solver,chiw,etaw,
            _axis_coordinate!(work.coordinate,atmosphere,x,y),@view(intrinsic_bar[:,1,x,y]),work)
        # sum(chi_bar.*chi.+eta_bar.*eta; dims=2), in its order: sequential over wavelengths from zero
        weight_bar=work.weight_bar
        @inbounds for k in axes(chi,1)
            acc=zero(T)
            for l in axes(chi,2);acc+=chi_bar[k,l]*chi[k,l]+eta_bar[k,l]*eta[k,l];end
            weight_bar[k]=acc
        end
        if _mass_integration(atmosphere)
            @views atmosphere_bar.rho[:,x,y].-=weight_bar.*weight./atmosphere.rho[:,x,y]
        else
            @views atmosphere_bar.chi500[:,x,y].-=weight_bar.*weight./atmosphere.chi500[:,x,y]
        end
        chi_bar.*=weight; eta_bar.*=weight
    else
        _formal_solve_vjp!(chi_bar,eta_bar,z_bar,model.solver,chi,eta,
            _geometric_path!(work.path,atmosphere,x,y),@view(intrinsic_bar[:,1,x,y]),work;incident)
        v=atmosphere.grid.view
        is_vertical(v) || (z_bar.*=T(path_factor(v)))       # path z/μ
        @views atmosphere_bar.z[:,x,y].+=z_bar
    end
    for contributor in model.contributors
        source=contributor.populations===nothing ? populations : contributor.populations
        source_bar=contributor.populations===nothing && populations isa AbstractDict ? nothing : lookup(source)
        _add_opacity_vjp!(atmosphere_bar,source_bar,lookup,chi_bar,eta_bar,contributor.model,wavelength,atmosphere,x,y,source,work)
    end
    nothing
end

# ---------------------------------------------------------------------------
# Population VJPs, including the rank-0 GPU service
# ---------------------------------------------------------------------------

function population_vjp!(feature_bar,z_bar,model::MockPopulationModel,atmosphere,population_bar)
    fill!(feature_bar,zero(eltype(feature_bar))); fill!(z_bar,zero(eltype(z_bar)))
    @views feature_bar[1,:,:,:].=model.scale/5000 .* population_bar[:,:,:,1]
    feature_bar,z_bar
end

function _features_to_atmosphere_vjp!(bar,feature_bar,z_bar,atmosphere)
    @views bar.temperature.+=feature_bar[1,:,:,:]
    @views bar.vx.+=feature_bar[2,:,:,:]
    @views bar.vy.+=feature_bar[3,:,:,:]
    @views bar.vz.+=feature_bar[4,:,:,:]
    @views bar.ne.+=feature_bar[5,:,:,:]./(atmosphere.ne.*log(10))
    @views bar.rho.+=feature_bar[6,:,:,:]./(atmosphere.rho.*log(10))
    bar.z.+=z_bar; bar
end

function predict_distributed_populations_vjp!(bar::AtmosphereCotangent,
        backend::LocalDistributedPopulationModel,distributed,population_bar,context;exchange=nothing)
    atmosphere=distributed.local_atmosphere
    feature_bar=zeros(eltype(population_bar),6,size(atmosphere.temperature)...)
    z_bar=zeros(eltype(population_bar),size(atmosphere.temperature))
    population_vjp!(feature_bar,z_bar,backend.model,atmosphere,population_bar)
    _features_to_atmosphere_vjp!(bar,feature_bar,z_bar,atmosphere)
end

function predict_distributed_populations_vjp!(bar::AtmosphereCotangent,
        backend::RootDistributedPopulationModel,distributed,population_bar,context;
        exchange=PopulationExchange(eltype(population_bar),distributed,context))
    tile=distributed.tile; root=isroot(context); e=exchange
    _rank_mesh_derivatives(backend,distributed,context) && return _rank_mesh_vjp!(bar,backend,distributed,population_bar,context,e)
    global_bar=_exchange_populations(e,distributed.global_grid,backend.levels,context)
    gather_levels!(global_bar,population_bar,tile,context,_packed_tiles(e,global_bar,context);tag=720)
    global_atmosphere=_gathered_atmosphere!(e,distributed,context)
    coordinator=RootGPUCoordinator(() -> begin
        backend.root_model===nothing && error("rank 0 has no FFNO population model")
        fill!(e.global_features,0); fill!(e.global_z,0)
        population_vjp!(e.global_features,e.global_z,backend.root_model,global_atmosphere,global_bar)
        nothing
    end;launcher_rank=context.root)
    launch_gpu!(coordinator,context)
    distribute_field!(e.features,root ? e.global_features : nothing,tile,context,e.scratch;tag=721)
    distribute_field!(e.z,root ? e.global_z : nothing,tile,context,e.scratch;tag=722)
    _features_to_atmosphere_vjp!(bar,e.features,e.z,distributed.local_atmosphere)
end

function predict_distributed_populations_vjp!(bar::AtmosphereCotangent,
        backend::CompositeDistributedPopulationModel,distributed,population_bar::AbstractDict,context;
        exchange=isempty(population_bar) ? nothing : PopulationExchange(eltype(first(values(population_bar))),distributed,context))
    Set(keys(population_bar))==Set(keys(backend.models)) || throw(ArgumentError(
        "population cotangent species differ from composite model"))
    for species in _population_model_order(backend.models)
        predict_distributed_populations_vjp!(bar,backend.models[species],distributed,
            population_bar[species],context;exchange)
    end
    bar
end

# ---------------------------------------------------------------------------
# Force-balance/regularization composite VJP and complete objective gradient
# ---------------------------------------------------------------------------

"""
The production objective gradient. `equilibrium = :adjoint` (default): the regularization by its analytic gradient and the
equilibrium by its adjoint (`equilibrium_vjp!`, HSEMHS.adjoint_embedded!), at a cost independent of the number of control
coordinates; a backend without an adjoint falls back to the finite differences. `:finite_difference`: the equilibrium
and regularization by central differences per control coordinate (step `force_balance_step`), as before the adjoint;
kept as a check.
"""
struct HybridAdjointObjectiveGradient{T<:AbstractFloat} <: AbstractObjectiveGradient
    force_balance_step::T
    equilibrium::Symbol
    function HybridAdjointObjectiveGradient(force_balance_step::T,equilibrium::Symbol=:adjoint) where T<:AbstractFloat
        isfinite(force_balance_step)&&force_balance_step>0 || throw(ArgumentError(
            "force-balance VJP step must be positive"))
        equilibrium in (:adjoint,:finite_difference) || throw(ArgumentError(
            "equilibrium gradient must be :adjoint or :finite_difference, got :$equilibrium"))
        new{T}(force_balance_step,equilibrium)
    end
end
HybridAdjointObjectiveGradient(;force_balance_step::Real=1e-4,equilibrium::Symbol=:adjoint)=
    HybridAdjointObjectiveGradient(Float64(force_balance_step),equilibrium)

function _derived_pairing(bar::AtmosphereCotangent,atmosphere,context)
    local_value=zero(eltype(atmosphere.temperature))
    for name in (:pgas,:rho,:ne,:z,:chi500)
        value=getfield(atmosphere,name); value===nothing && continue
        local_value+=sum(value.*getfield(bar,name))
    end
    allreduce_sum(local_value,context)
end

function _reconstruct_trial!(problem,layout,parameters,context)
    _restore_trial_reference!(problem)
    apply_control_maps!(problem,layout,parameters)
    outcome=reconstruct_equilibrium!(problem.model.equilibrium,problem.distributed,context)
    outcome.valid || throw(ArgumentError("equilibrium reconstruction failed at a gradient trial point: $(outcome.reason)"))
    outcome
end

function _force_regularization_vjp!(gradient,backend::HybridAdjointObjectiveGradient,
        bar,problem,layout::ControlMapLayout{T},parameters,evaluation,context;regularization::Bool=true) where T
    center=scaled_parameters(layout,parameters); lower,upper=_scaled_bounds(layout)
    function functional(scaled)
        physical=_physical_from_scaled(layout,scaled)
        _reconstruct_trial!(problem,layout,physical,context)
        pairing=_derived_pairing(bar,problem.distributed.local_atmosphere,context)
        penalty=regularization ? distributed_regularization_penalty(problem.distributed,problem.regularization,
            problem.dx_m,problem.dy_m,context;work=_regularization_work(problem,context)).total : zero(T)
        T(pairing+penalty)
    end
    f0=T(_derived_pairing(bar,problem.distributed.local_atmosphere,context)+
        (regularization ? evaluation.components.regularization : zero(T)))
    for coordinate in eachindex(center)
        hp=min(T(backend.force_balance_step),upper[coordinate]-center[coordinate])
        hm=min(T(backend.force_balance_step),center[coordinate]-lower[coordinate])
        physical_hp,physical_hm=_coordinate_step_limits(problem,layout,parameters,coordinate,context)
        hp=min(hp,physical_hp); hm=min(hm,physical_hm)
        tolerance=eps(T)*max(abs(center[coordinate]),one(T))*10
        if hp>tolerance && hm>tolerance
            plus=copy(center); plus[coordinate]+=hp
            minus=copy(center); minus[coordinate]-=hm
            fp=functional(plus); fm=functional(minus)
            gradient[coordinate]+=(hm^2*fp+(hp^2-hm^2)*f0-hp^2*fm)/(hp*hm*(hp+hm))
        elseif hp>tolerance
            plus=copy(center); plus[coordinate]+=hp
            gradient[coordinate]+=(functional(plus)-f0)/hp
        elseif hm>tolerance
            minus=copy(center); minus[coordinate]-=hm
            gradient[coordinate]+=(f0-functional(minus))/hm
        end
    end
    _reconstruct_trial!(problem,layout,parameters,context)
    gradient
end

"""The cotangent of control `variable`'s field from the atmosphere cotangent `bar`, at the problem's state."""
_control_bar(bar,variable,problem;out=nothing)=_direct_bar(bar,variable,problem.distributed.local_atmosphere.grid.frame,
    problem.distributed.local_atmosphere,problem.control_reference;out)

"""
The cotangent of a control's field. An observer-frame velocity component c (v = v_prior + Σ δ_c u_c): u_c·v̄ (the local
component itself when u_c is a local axis). A field component (Blos, Bhor, azi): ∂B/∂q·B̄ at the state's Bhor and azi
(`field_direction`; `ref` holds them after `apply_control_maps!`, else they come from the atmosphere's field).
"""
function _direct_bar(bar::AtmosphereCotangent,variable::Symbol,frame::ObserverFrame=ViewGeometry(),a=nothing,ref=nothing;
        out=nothing)
    # `out`: where a derived cotangent is written (else a new array); a stored field is returned itself
    if variable in VELOCITY_CONTROLS
        u=velocity_axis(frame,variable)
        u==(1.0,0.0,0.0) && return bar.vx; u==(0.0,1.0,0.0) && return bar.vy; u==(0.0,0.0,1.0) && return bar.vz
        out===nothing && return u[1].*bar.vx.+u[2].*bar.vy.+u[3].*bar.vz
        return out.=u[1].*bar.vx.+u[2].*bar.vy.+u[3].*bar.vz
    end
    if variable in FIELD_CONTROLS
        mb=bar.magnetic_field; mb===nothing && throw(ArgumentError("$variable gradient requested without B"))
        h,az=_field_state(a,ref); out=out===nothing ? similar(mb.Bx) : out
        return _field_control_bar!(out,observer_axes(frame),variable,h,az,mb.Bx,mb.By,mb.Bz)
    end
    variable in (:temperature,:vx,:vy,:vz,:vturb) && return getfield(bar,variable)
    variable===:delta_logrho && return _density_correction_field(bar)
    if variable in (:Bx,:By,:Bz)
        bar.magnetic_field===nothing && throw(ArgumentError("$variable gradient requested without B"))
        return getfield(bar.magnetic_field,variable)
    end
    throw(ArgumentError("unsupported direct control cotangent $variable"))
end

function _field_control_bar!(out,axes,variable::Symbol,h,az,bx,by,bz)
    @inbounds for i in CartesianIndices(out)
        d=field_direction(_axes_at(axes,i),variable,h[i],az[i]); out[i]=d[1]*bx[i]+d[2]*by[i]+d[3]*bz[i]
    end
    out
end

"""Bhor and azi of the current field: those `apply_control_maps!` set (`ref`), else from the atmosphere's field."""
function _field_state(a,ref)
    ref!==nothing && haskey(ref,:azi_state) && return ref[:Bhor_state],ref[:azi_state]
    a===nothing && throw(ArgumentError("field control derivatives need the atmosphere"))
    observer_field_component(a,:Bhor),observer_field_component(a,:azi)
end

"""The objective's gradient by the hybrid adjoint. With `probe = k` it is instead Jᵀz, J the Jacobian of the weighted
residuals w (I - I_obs)/σ and z the k-th Rademacher vector over the data (`probe_signs`), without the regularization:
the curvature probe of the Gauss-Newton preconditioner (`curvature_diagonal`)."""
function objective_gradient!(backend::HybridAdjointObjectiveGradient,
        problem::DistributedInversionProblem,layout::ControlMapLayout{T},parameters,context;
        probe::Union{Nothing,Integer}=nothing) where T
    adjoint=backend.equilibrium===:adjoint && supports_equilibrium_adjoint(problem.model.equilibrium)
    set_equilibrium_record!(problem.model.equilibrium,adjoint)          # the reconstruction below keeps its tape
    # the factory's prepared equilibrium was solved without a tape: reconstruct (job 3175806 failed on the first gradient)
    adjoint && (problem.prepared_initial_available[]=false)
    seconds=zeros(7); clock=Ref(time())
    lap!(i)=(t=time(); seconds[i]+=t-clock[]; clock[]=t)
    evaluation=evaluate_objective!(problem,layout,parameters,context); lap!(1)
    isfinite(evaluation.components.total) || throw(ArgumentError("cannot differentiate an infeasible atmosphere"))
    synthetic=problem.workspace.output.data; observation=problem.observation
    buffers=_derivative_buffers(problem,context)
    output_bar=buffers.output
    if probe===nothing
        @. output_bar=(T(2)/problem.active_residual_count)*observation.inversion_weights^2*
            (synthetic-observation.spectrum.data)/observation.sigma^2
    else
        signs=probe_signs(T,size(synthetic),probe,context)
        @. output_bar=observation.inversion_weights*signs/observation.sigma
    end
    intrinsic_bar=buffers.intrinsic
    observation_vjp!(intrinsic_bar,output_bar,problem.model.observation,
        problem.workspace.intrinsic,problem.distributed,context); lap!(2)
    atmosphere_bar=_zero_cotangent!(buffers.bar)
    population_bar=synthesis_vjp!(atmosphere_bar,problem.model.synthesizer,
        problem.model.redistribution,problem.distributed.local_atmosphere,
        problem.workspace.populations,problem.workspace.intrinsic,intrinsic_bar,
        problem.workspace.synthesis_cache;population_bar=buffers.population)
    lap!(3)
    predict_distributed_populations_vjp!(atmosphere_bar,problem.model.populations,
        problem.distributed,population_bar,context;exchange=_population_exchange(buffers)); lap!(4)
    if adjoint                      # regularization and equilibrium pulled back onto the fields, then the controls
        probe===nothing && distributed_regularization_vjp!(atmosphere_bar,problem.distributed,problem.regularization,
            problem.dx_m,problem.dy_m,context;work=_regularization_work(problem,context)); lap!(5)
        status=equilibrium_vjp!(atmosphere_bar,problem.model.equilibrium,problem.distributed,context); lap!(6)
        _forward_stage(context,"gradient equilibrium adjoint status=$status")
    end
    gradient=zeros(T,layout.parameter_count)
    for spec in layout.specs
        # points held at a bound do not move with the controls (apply_control_maps!)
        bar=_masked_control_bar(atmosphere_bar,spec,problem,layout,parameters)
        accumulate_control_vjp!(gradient,layout,spec.variable,bar,problem.distributed,context;parameters)
    end
    adjoint || _force_regularization_vjp!(gradient,backend,atmosphere_bar,problem,layout,parameters,evaluation,context;
        regularization=probe===nothing)
    lap!(7)
    # the slowest rank's time for each part (one reduction)
    slowest=allreduce_max(seconds,context); r(x)=round(x;digits=1)
    _forward_stage(context,"gradient seconds forward=$(r(slowest[1])) observation=$(r(slowest[2])) "*
        "synthesis=$(r(slowest[3])) ffno=$(r(slowest[4])) regularization=$(r(slowest[5])) "*
        "equilibrium=$(r(slowest[6])) controls=$(r(slowest[7])) total=$(r(sum(seconds)))")
    ObjectiveGradientEvaluation(evaluation,gradient,1)
end
