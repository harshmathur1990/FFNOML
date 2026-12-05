# Shared by rank_mesh.jl (serial) and mpi_rank_mesh_worker.jl: the population mesh built on every rank for its own
# columns (RootDistributedPopulationModel with `mesh`) against rank 0 building it for the gathered atmosphere.
using Test
using FFNOInversion
import WittBifrostEOS

const RANK_MESH_EOS_TABLE=get(ENV,"HSEMHS_EOS_TABLE","/mn/stornext/d9/data/harshm/data/hsemhs/cache/eos_table_fullz.h5")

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
    ("fixed",ViewGeometry(),(;)),
    ("adaptive cubic",ViewGeometry(),(adaptive=true,interpolation=:cubic)),
    ("adaptive inside the columns",ViewGeometry(),(adaptive=true,extend=false)),
    ("fixed inclined",ViewGeometry(mu=0.6,azimuth_deg=25.0,geometry=:inclined),(;)),
]

"""Each case: populations from per-rank mesh features equal, bit for bit, those of rank 0 building them all; so do
the mesh and rank 0's cached mesh prediction (which the VJP reuses). Returns rank 0's gathered populations per case."""
function rank_mesh_checks(context)
    eos=WittBifrostEOS.load_table(RANK_MESH_EOS_TABLE); gathered=Dict{String,Any}()
    for (name,view,settings) in RANK_MESH_CASES
        config=PopulationMeshConfig(;RANK_MESH_SETTINGS...,settings...)
        root=isroot(context) ? rank_mesh_atmosphere(view) : nothing
        distributed=distribute_atmosphere(Float64,root,context)
        mesh_model()=MeshPopulationModel(RankMeshPopulations(),config,eos,274.0;log=false)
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
            @test (new_root.last_cartesian===nothing)==!FFNOInversion.is_slanted(view)
        end
        g=FFNOInversion.gather_field(FFNOInversion._field(permutedims(b,(1,4,2,3)),distributed.tile,(size(b,1),2,
            length(distributed.global_grid.x),length(distributed.global_grid.y))),context;tag=361)
        isroot(context) && (gathered[name]=(populations=permutedims(g,(1,3,4,2)),mesh=copy(new_root.mesh)))
    end
    gathered
end
