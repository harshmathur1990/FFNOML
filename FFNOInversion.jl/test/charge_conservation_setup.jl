# Shared by charge_conservation.jl and mpi_charge_conservation_worker.jl: a small given atmosphere on native heights and CPU
# population models whose hydrogen ionization depends on nₑ.
using FFNOInversion
using Libdl
import Muspel
import WittBifrostEOS

const CHARGE_EOS_TABLE=get(ENV,"HSEMHS_EOS_TABLE","/mn/stornext/d9/data/harshm/hsemhs_data/cache/eos_table_fullz.h5")
const CHARGE_PF=joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input")

"""H with n(H⁺)/n(H I) = gamma S(T) / (nₑ/1e17)^p, S Saha-like; the bound levels share H I as `shares`; the total is `excess`
times ρ/(mass per H), so the loop's rescaling has work to do. p > 1 makes the plain fixed point oscillate."""
struct ChargeTestHydrogen <: AbstractPopulationModel
    gamma::Float64; p::Float64; excess::Float64
end
const _CHARGE_SHARES=(0.9,0.05,0.03,0.01,0.01)
function FFNOInversion.predict_populations!(out,m::ChargeTestHydrogen,a::Atmosphere3D,cache=nothing)
    for I in CartesianIndices(a.temperature)
        T=a.temperature[I]; nh=m.excess*a.rho[I]/FFNOInversion._GIVEN_MASS_PER_H_KG
        r=m.gamma*2.4e21*T^1.5*exp(-157800/T)/1e17/(a.ne[I]/1e17)^m.p
        neutral=nh/(1+r)
        for l in 1:5; out[I,l]=_CHARGE_SHARES[l]*neutral; end
        out[I,6]=nh-neutral
    end
    out
end

"""H in LTE with the Wittmann library's own Saha ratio at the atmosphere's nₑ: an LTE atmosphere is already charge-conserving."""
struct ChargeLTEHydrogen <: AbstractPopulationModel
    context::Any
end
function FFNOInversion.predict_populations!(out,m::ChargeLTEHydrogen,a::Atmosphere3D,cache=nothing)
    W=WittBifrostEOS; chi=W.witt_eion_ev(m.context,1,1)
    for I in CartesianIndices(a.temperature)
        T=a.temperature[I]; u=W.witt_pf(m.context,1,T); pe=a.ne[I]*1e-6*1.3806488e-16*T
        r=u[2]*exp(2.302585093*(9.0804625434325867-5040/T*chi))/(u[1]*pe*(5040/T)^2.5)
        nh=a.rho[I]/FFNOInversion._GIVEN_MASS_PER_H_KG; neutral=nh/(1+r)
        for l in 1:5; out[I,l]=_CHARGE_SHARES[l]*neutral; end
        out[I,6]=nh-neutral
    end
    out
end

"""Ca stub: level l is nₑ l/10, so the nₑ it was predicted at can be read back."""
struct ChargeTestCalcium <: AbstractPopulationModel end
function FFNOInversion.predict_populations!(out,::ChargeTestCalcium,a::Atmosphere3D,cache=nothing)
    for l in axes(out,4); @views out[:,:,:,l].=a.ne.*(l/10); end
    out
end

"""Native-z atmosphere (top first, columns at their own heights): photosphere, temperature minimum, chromosphere."""
function charge_test_atmosphere(;nz=24,nx=5,ny=3)
    zc=collect(range(2.2e6,-1.0e5;length=nz))
    f(g)=[g(k,x,y) for k in 1:nz, x in 1:nx, y in 1:ny]
    z=f((k,x,y)->zc[k]+1.5e4*sin(x+2y))
    T=f((k,x,y)->(zc[k]<5e5 ? 6200-4.4e-3*zc[k]-1200*(zc[k]/5e5)^2 : 4000+4500*tanh((zc[k]-5e5)/1e6))*(1+0.02sin(x-y)))
    rho=f((k,x,y)->2.6e-4*exp(-(z[k,x,y]+1e5)/1.6e5)*(1+0.05cos(x+y)))
    v(s)=f((k,x,y)->s*sin(0.4k+x-0.7y))
    grid=Grid3D(VerticalAxis(:z_m,zc),collect(0.0:nx-1).*4.8e4,collect(0.0:ny-1).*4.8e4)
    a=Atmosphere3D(grid,T,v(1e3),v(-7e2),v(2e3),zeros(nz,nx,ny);z=z,column_heights=true)
    FFNOInversion.set_given_inputs!(a;rho=rho)
end

function charge_test_library(dir)
    lib=joinpath(dir,"libwitt.$(Libdl.dlext)")
    isfile(lib) || run(`$(Base.julia_cmd()) --project=$(joinpath(@__DIR__,"..")) $(joinpath(@__DIR__,"..","scripts","build_wittmann_backend.jl")) $lib`)
    WittmannEOS(lib,CHARGE_PF)
end

charge_test_mesh_config()=PopulationMeshConfig(bottom_m=-3e5,top_m=3e6,spacing_m=2e4,uniform_top_m=2e6,stretch=1.05,max_spacing_m=5e4)

"""Distribute, prepare and reconstruct the given atmosphere; returns (distributed, backend, workspace)."""
function charge_test_state(root,eos,context)
    distributed=distribute_atmosphere(Float64,root,context)
    eq=FFNOInversion._given_equilibrium_config(Dict{String,Any}("eos_table_file"=>CHARGE_EOS_TABLE),:z_m,"")
    backend=prepare_equilibrium(eq,distributed,context;synthesis_eos=eos)
    reconstruct_equilibrium!(backend,distributed,context).valid || error("given atmosphere not valid")
    workspace=HybridForwardWorkspace(Float64,distributed,[6.5628e-7],StokesSet(:I),Dict(:H=>6,:CA=>6))
    distributed,backend,workspace
end

charge_test_config(;kwargs...)=ChargeConservationConfig(get(kwargs,:max_iterations,15),get(kwargs,:tolerance_dex,1e-3),
    get(kwargs,:damping,0.5),get(kwargs,:acceleration,:secant),get(kwargs,:max_step_dex,0.5),get(kwargs,:checkpoint_directory,""))
