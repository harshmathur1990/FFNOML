using Test
using FFNOInversion
import WittBifrostEOS
isdefined(Main,:SmoothMeshTestPopulations) || include("population_mesh_fixtures.jl")

# The FFNO request key of the population mesh (`set_population_inputs_key!`, FSDPService.jl) is a version taken anew
# whenever the mesh features change, so that their arrays (the features, the held copy, the request atmosphere, the
# copies the change test compares) are overwritten in place for each state instead of made new: ~6.9 kB per column and
# state on rank 0 before, all of it garbage after the next state.

"""Holds what the FSDP service would: the key and a copy of the inputs of its last request; a request whose key is that
key reuses them (SAME_INPUTS), which is right only if they are the request's inputs."""
mutable struct KeyRecordingPopulations <: AbstractPopulationModel
    inner::SmoothMeshTestPopulations
    key::Any
    sent::Any
    held::Any
    requests::Vector{Tuple{Symbol,Bool}}    # (operation, inputs reused)
end
FFNOInversion.set_population_inputs_key!(m::KeyRecordingPopulations,key)=(m.key=key; nothing)
function _take_request!(m,operation,a)
    same=m.key!==nothing && m.key==m.sent
    same && @test m.held==a.temperature && m.held!==a.temperature
    push!(m.requests,(operation,same)); m.sent=m.key; m.key=nothing; m.held=copy(a.temperature)
end
FFNOInversion.predict_populations!(out,m::KeyRecordingPopulations,a::Atmosphere3D,cache=nothing)=
    (_take_request!(m,:predict,a); predict_populations!(out,m.inner,a))
FFNOInversion.population_jvp!(o,m::KeyRecordingPopulations,a::Atmosphere3D,fd)=(_take_request!(m,:jvp,a); population_jvp!(o,m.inner,a,fd))
FFNOInversion.population_vjp!(fb,zb,m::KeyRecordingPopulations,a::Atmosphere3D,pb)=
    (_take_request!(m,:vjp,a); population_vjp!(fb,zb,m.inner,a,pb))

"""Predicts nothing: the mesh model's own work alone."""
struct NoPopulations <: AbstractPopulationModel end
FFNOInversion.predict_populations!(out,::NoPopulations,a::Atmosphere3D,cache=nothing)=out

const _VERSION_MESH=PopulationMeshConfig(bottom_m=-1e6,top_m=3e6,spacing_m=2e4,uniform_top_m=2e6,stretch=1.05,max_spacing_m=1e5)

@testset "Population mesh: the request key follows the state, its arrays are reused" begin
    eos=WittBifrostEOS.load_table(MESH_EOS_TABLE)
    rec=KeyRecordingPopulations(SmoothMeshTestPopulations([0.8 0.1 -0.2 0.3 1.1 0.9; -0.5 0.2 0.1 -0.4 0.7 1.3],[0.4,-0.6]),
        nothing,nothing,nothing,Tuple{Symbol,Bool}[])
    model=MeshPopulationModel(rec,_VERSION_MESH,eos,274.0;log=false)
    a=mesh_test_atmosphere(); b=deepcopy(a); b.temperature.*=1.01
    nz,nx,ny=size(a.temperature)
    out=zeros(nz,nx,ny,2); pd=zeros(nz,nx,ny,2); fb=zeros(6,nz,nx,ny); zb=zeros(nz,nx,ny); pb=ones(nz,nx,ny,2)
    fd=zeros(6,nz,nx,ny); fd[1,:,:,:].=1.0
    jvp!(s)=(fill!(pd,0); population_jvp!(pd,model,s,fd); copy(pd))
    vjp!(s)=(population_vjp!(fb,zb,model,s,pb); copy(fb))
    predict_populations!(out,model,a); pa=copy(out); ja=jvp!(a); va=vjp!(a)
    @test rec.requests==[(:predict,false),(:jvp,true),(:vjp,true)]          # the products reuse the forward's inputs
    f=model.features; held=model.last_features; request=model.mesh_atmosphere.atmosphere; v=model.last_version
    predict_populations!(out,model,b)                                         # a new state: a new key, the same arrays
    @test rec.requests[end]==(:predict,false) && model.last_version>v
    @test model.features===f && model.last_features===held && model.mesh_atmosphere.atmosphere===request
    jb=jvp!(b); @test rec.requests[end]==(:jvp,true) && jb!=ja
    # back at a: predicted again (b's features are held), with a's products
    @test jvp!(a)==ja && rec.requests[end-1:end]==[(:predict,false),(:jvp,true)]
    @test vjp!(a)==va && rec.requests[end]==(:vjp,true)
    predict_populations!(out,model,a); @test out==pa && rec.requests[end]==(:predict,true)   # the held features: their key
end

@testset "Population mesh: a new state makes no array that grows with the map" begin
    eos=WittBifrostEOS.load_table(MESH_EOS_TABLE)
    F=FFNOInversion
    function bytes_per_state(nx)
        model=MeshPopulationModel(NoPopulations(),_VERSION_MESH,eos,274.0;log=false)
        a=mesh_test_atmosphere(nx=nx,ny=3); b=deepcopy(a); b.temperature.*=1.01; nz=size(a.temperature,1)
        out=zeros(nz,nx,3,2)
        predict_populations!(out,model,a); predict_populations!(out,model,b)             # warm-up: the kept arrays
        fa=copy(F._cached_mesh_features(model,a)); fb=copy(F._cached_mesh_features(model,b)); grid=a.grid
        # the mesh model's own work for a new state, without the per-column feature arithmetic: the held copy and the
        # key, the request atmosphere, and the copies the change test compares
        state(f)=F._mesh_predict!(model,grid,f,Float64,2)
        key(s)=(model.feature_key=F._copy_fields!(model.feature_key,model.mesh,F._feature_inputs(s)))
        state(fa); state(fb); key(a); key(b)
        minimum(@allocated(state(fa))+@allocated(state(fb))+@allocated(key(a))+@allocated(key(b)) for _ in 1:3)
    end
    per_column=(bytes_per_state(12)-bytes_per_state(4))/(2*8*3)
    @info "population mesh: bytes per column and new state" per_column
    @test per_column<64                      # 6.9 kB with a new array per state
end
