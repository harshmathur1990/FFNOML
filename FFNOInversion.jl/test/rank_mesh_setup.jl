# Shared by rank_mesh.jl (serial) and mpi_rank_mesh_worker.jl: the population mesh built on every rank for its own
# columns (RootDistributedPopulationModel with `mesh`) against rank 0 building it for the gathered atmosphere.
using Test
using FFNOInversion
import WittBifrostEOS

const RANK_MESH_EOS_TABLE=get(ENV,"HSEMHS_EOS_TABLE","")

"""CPU stand-in for the FFNO: ln p_l a fixed mix of the six mesh features and the height."""
struct RankMeshPopulations <: AbstractPopulationModel end
function FFNOInversion.predict_populations!(out,::RankMeshPopulations,a::Atmosphere3D,cache=nothing)
    for I in CartesianIndices(a.temperature), l in axes(out,4)
        k,x,y=Tuple(I)
        out[k,x,y,l]=exp(l*a.temperature[k,x,y]/5000+(0.3-0.1l)*a.vx[k,x,y]/1e4-0.2a.vy[k,x,y]/1e4+0.1a.vz[k,x,y]/1e4+
            log10(a.ne[k,x,y])/(10+l)+log10(a.rho[k,x,y])/8+0.4a.z[k,x,y]/1e6)
    end
    out
end
# d ln p_l / d feature (FFNO_INPUT_CHANNELS: T, vx, vy, vz, log10 nₑ, log10 ρ) of the stand-in, and of the height
_rank_mesh_slope(l)=(l/5000,(0.3-0.1l)/1e4,-0.2/1e4,0.1/1e4,1/(10+l),1/8)
function FFNOInversion.population_jvp!(out,m::RankMeshPopulations,a::Atmosphere3D,fd)
    p=predict_populations!(similar(out),m,a)
    for I in CartesianIndices(a.temperature), l in axes(out,4)
        k,x,y=Tuple(I); c=_rank_mesh_slope(l)
        out[k,x,y,l]=p[k,x,y,l]*sum(c[i]*fd[i,k,x,y] for i in 1:6)
    end
    out
end
function FFNOInversion.population_vjp!(fb,zb,m::RankMeshPopulations,a::Atmosphere3D,pb)
    p=predict_populations!(similar(pb),m,a); fill!(fb,0); fill!(zb,0)
    for I in CartesianIndices(a.temperature), l in axes(pb,4)
        k,x,y=Tuple(I); c=_rank_mesh_slope(l); g=pb[k,x,y,l]*p[k,x,y,l]
        for i in 1:6; fb[i,k,x,y]+=g*c[i]; end
        zb[k,x,y]+=g*0.4/1e6
    end
    fb,zb
end

"""The stand-in as the FSDP service answers: its tangents and cotangents cross the socket as Float32 (inputs and
results rounded), so the rank-mesh products send them across MPI as Float32 (`_population_wire_type`)."""
struct RankMeshPopulations32 <: AbstractPopulationModel end
FFNOInversion._population_wire_type(::RankMeshPopulations32,::Type)=Float32
FFNOInversion.predict_populations!(out,::RankMeshPopulations32,a::Atmosphere3D,cache=nothing)=
    predict_populations!(out,RankMeshPopulations(),a,cache)
FFNOInversion.population_jvp!(out,::RankMeshPopulations32,a::Atmosphere3D,fd)=
    (out.=Float32.(population_jvp!(zeros(size(out)),RankMeshPopulations(),a,Float32.(fd))); out)
function FFNOInversion.population_vjp!(fb,zb,::RankMeshPopulations32,a::Atmosphere3D,pb)
    f64,z64=population_vjp!(zeros(size(fb)),zeros(size(zb)),RankMeshPopulations(),a,Float64.(Float32.(pb)))
    fb.=Float32.(f64); zb.=Float32.(z64); fb,zb
end

"""Log-tau atmosphere (top first), heights varying by column: photosphere-like T, ρ and nₑ."""
function rank_mesh_atmosphere(view=ViewGeometry();nx=11,ny=3,lt=collect(range(-6.0,1.4,length=34)))
    nz=length(lt); tau=exp10.(lt); f(g)=[g(k,x,y) for k in 1:nz, x in 1:nx, y in 1:ny]
    T=f((k,x,y)->(4300+1700*tau[k]^0.25)*(1+0.02sin(x)-0.03y))
    rho=f((k,x,y)->3e-4*tau[k]^0.45*(1+0.05y))
    ne=f((k,x,y)->1e19*tau[k]^0.6*(1+0.1cos(x)))
    z=f((k,x,y)->-1.2e5*log(tau[k])*(1+0.03sin(2x))+2e4*y)
    v(s)=f((k,x,y)->s*sin(0.3k+x-y))
    grid=Grid3D(VerticalAxis(:log10tau500,lt),collect(0.0:nx-1).*4.8e4,collect(0.0:ny-1).*4.8e4,view)
    Atmosphere3D(grid,T,v(1e3),v(-7e2),v(2e3),zeros(nz,nx,ny);rho=rho,ne=ne,z=z,logtau500=repeat(reshape(lt,nz,1,1),1,nx,ny))
end

const RANK_MESH_SETTINGS=(bottom_m=-1e6,top_m=3e6,uniform_top_m=2e6,max_spacing_m=1e5,min_spacing_m=5e3,growth=1.2)
const RANK_MESH_CASES=[
    ("fixed",ViewGeometry(),(;),RankMeshPopulations()),
    ("adaptive cubic",ViewGeometry(),(adaptive=true,interpolation=:cubic),RankMeshPopulations()),
    ("adaptive inside the columns",ViewGeometry(),(adaptive=true,extend=false),RankMeshPopulations()),
    ("adaptive cubic, Float32 service",ViewGeometry(),(adaptive=true,interpolation=:cubic),RankMeshPopulations32()),
    # columns along an inclined main view: the FFNO sees the mesh levels moved to vertical columns
    ("fixed, inclined columns",ViewGeometry(0.6,30.0,:inclined),(;),RankMeshPopulations()),
    ("fixed, inclined columns, Float32 service",ViewGeometry(0.5,250.0,:inclined),(;),RankMeshPopulations32()),
]

"""Each case: populations from per-rank mesh features equal, bit for bit, those of rank 0 building them all; so do
the mesh and rank 0's cached mesh prediction (which the VJP reuses). Returns rank 0's gathered populations per case."""
function rank_mesh_checks(context)
    eos=WittBifrostEOS.load_table(RANK_MESH_EOS_TABLE); gathered=Dict{String,Any}()
    for (name,view,settings,inner) in RANK_MESH_CASES
        config=PopulationMeshConfig(;RANK_MESH_SETTINGS...,settings...)
        root=isroot(context) ? rank_mesh_atmosphere(view) : nothing
        distributed=distribute_atmosphere(Float64,root,context)
        wrapped=is_slanted(view) ? ShearedPopulationModel(inner,slant(view),4.8e4,4.8e4) : inner
        mesh_model()=MeshPopulationModel(wrapped,config,eos,274.0;log=false)
        old_root=isroot(context) ? mesh_model() : nothing; new_root=isroot(context) ? mesh_model() : nothing
        old=RootDistributedPopulationModel(old_root,2)
        new=RootDistributedPopulationModel(new_root,2,isroot(context) ? new_root :
            MeshPopulationModel(MeshFeaturesOnly(),config,eos,274.0;log=false))
        @test FFNOInversion._rank_mesh_features(new,distributed) && !FFNOInversion._rank_mesh_features(old,distributed)
        shape=(size(distributed.local_atmosphere.temperature)...,2)
        a=predict_distributed_populations!(zeros(shape),old,distributed,context)
        b=predict_distributed_populations!(zeros(shape),new,distributed,context)
        @test b==a
        @test all(isfinite,b) && all(>(0),b)
        @test new.mesh.mesh==FFNOInversion.mpi_broadcast(isroot(context) ? new_root.mesh : nothing,context)  # every rank holds it
        if isroot(context)
            @test new_root.mesh==old_root.mesh
            @test new_root.last_features==old_root.last_features && new_root.last_populations==old_root.last_populations
        end
        g=_rank_mesh_gather(b,distributed,context)
        jvp,vjp=rank_mesh_derivative_checks(old,new,distributed,context)
        isroot(context) && (gathered[name]=(populations=g,mesh=copy(new_root.mesh),jvp=jvp,vjp=vjp))
    end
    gathered
end

"""`values` (nz, lx, ly, n) of every rank, as (nz, nx, ny, n) on rank 0."""
function _rank_mesh_gather(values,distributed,context)
    n=size(values,4); grid=distributed.global_grid
    g=FFNOInversion.gather_field(FFNOInversion._field(permutedims(values,(1,4,2,3)),distributed.tile,(size(values,1),n,
        length(grid.x),length(grid.y))),context;tag=361)
    isroot(context) ? permutedims(g,(1,3,4,2)) : nothing
end

"""The population JVP and VJP with the column work on every rank (`new`) equal, bit for bit, those of rank 0 doing it
for the gathered atmosphere (`old`), at the forward's state and at a changed one (new mesh features, mesh populations
and FFNO inputs). The rank-mesh products never gather the atmosphere. Returns rank 0's gathered tangents and cotangents
of the changed state."""
function rank_mesh_derivative_checks(old,new,distributed,context)
    F=FFNOInversion; a=distributed.local_atmosphere; tile=distributed.tile; nz=size(a.temperature,1)
    @test F._rank_mesh_derivatives(new,distributed,context) && !F._rank_mesh_derivatives(old,distributed,context)
    field(s)=[s*sin(0.7k+1.3gx-0.4gy) for k in 1:nz, gx in tile.xrange, gy in tile.yrange]
    d=F.AtmosphereCotangent(a)
    for (name,s) in ((:temperature,40.0),(:vx,300.0),(:vy,-200.0),(:vz,500.0),(:z,3e3))
        getfield(d,name).=field(s)
    end
    d.ne.=a.ne.*field(0.05); d.rho.=a.rho.*field(-0.03)
    w=cat(field(1.0),field(-0.6);dims=4)
    jvp=vjp=nothing
    for state in 1:2
        state==2 && (a.temperature.*=1.001; a.vz.+=field(30.0))       # every rank's columns change
        T=eltype(a.temperature); shape=(size(a.temperature)...,2)
        ja=F.predict_distributed_populations_jvp!(zeros(shape),old,distributed,d,context)
        e=F.PopulationExchange(T,distributed,context)
        jb=F.predict_distributed_populations_jvp!(zeros(shape),new,distributed,d,context;exchange=e)
        @test jb==ja
        @test any(!iszero,jb)
        ba=F.predict_distributed_populations_vjp!(F.AtmosphereCotangent(a),old,distributed,w,context)
        bb=F.predict_distributed_populations_vjp!(F.AtmosphereCotangent(a),new,distributed,w,context;exchange=e)
        for name in (:temperature,:vx,:vy,:vz,:rho,:ne,:z)
            @test getfield(bb,name)==getfield(ba,name)
        end
        @test any(!iszero,bb.temperature) && any(!iszero,bb.z)
        @test e.atmosphere===nothing                                  # rank 0 never gathered the atmosphere
        jvp=_rank_mesh_gather(jb,distributed,context)
        vjp=_rank_mesh_gather(cat(bb.temperature,bb.vz,bb.rho,bb.ne,bb.z;dims=4),distributed,context)
    end
    jvp,vjp
end
