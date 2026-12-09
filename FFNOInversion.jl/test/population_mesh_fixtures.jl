# Fixtures of the population-mesh tests (population_mesh.jl and the spherical tests, the MPI workers): a CPU population
# model with an exact JVP and VJP, and a log τ500 atmosphere with heights that vary by column.
using FFNOInversion
import WittBifrostEOS
const MESH_EOS_TABLE=get(ENV,"HSEMHS_EOS_TABLE","/mn/stornext/d9/data/harshm/data/hsemhs/cache/eos_table_fullz.h5")

"""CPU population model with an exact VJP: ln p_l = sum_c A[l,c] phi_c + B[l] z/1e6, phi from the FFNO features."""
struct SmoothMeshTestPopulations <: AbstractPopulationModel
    A::Matrix{Float64}
    B::Vector{Float64}
end
_mesh_test_phi(a,k,x,y)=(a.temperature[k,x,y]/5000,a.vx[k,x,y]/1e4,a.vy[k,x,y]/1e4,a.vz[k,x,y]/1e4,
    log10(a.ne[k,x,y])/20,log10(a.rho[k,x,y])/10)
const _MESH_TEST_SCALE=(1/5000,1e-4,1e-4,1e-4,1/20,1/10)
function FFNOInversion.predict_populations!(out,m::SmoothMeshTestPopulations,a::Atmosphere3D,cache=nothing)
    for I in CartesianIndices(a.temperature), l in axes(out,4)
        k,x,y=Tuple(I); phi=_mesh_test_phi(a,k,x,y)
        out[k,x,y,l]=exp(sum(m.A[l,c]*phi[c] for c in 1:6)+m.B[l]*a.z[k,x,y]/1e6)
    end
    out
end
function FFNOInversion.population_vjp!(feature_bar,z_bar,m::SmoothMeshTestPopulations,a::Atmosphere3D,population_bar)
    p=zeros(size(population_bar)); FFNOInversion.predict_populations!(p,m,a)
    fill!(feature_bar,0); fill!(z_bar,0)
    for I in CartesianIndices(a.temperature), l in axes(p,4)
        k,x,y=Tuple(I); g=population_bar[k,x,y,l]*p[k,x,y,l]
        for c in 1:6; feature_bar[c,k,x,y]+=g*m.A[l,c]*_MESH_TEST_SCALE[c]; end
        z_bar[k,x,y]+=g*m.B[l]/1e6
    end
    feature_bar,z_bar
end

function FFNOInversion.population_jvp!(population_dot,m::SmoothMeshTestPopulations,a::Atmosphere3D,feature_dot)
    p=zeros(size(population_dot)); FFNOInversion.predict_populations!(p,m,a)
    for I in CartesianIndices(a.temperature), l in axes(p,4)
        k,x,y=Tuple(I)
        population_dot[k,x,y,l]=p[k,x,y,l]*sum(m.A[l,c]*_MESH_TEST_SCALE[c]*feature_dot[c,k,x,y] for c in 1:6)
    end
    population_dot
end

"""Log-tau atmosphere (top first) with photosphere-like T and rho and HSE-like heights varying by column."""
function mesh_test_atmosphere(;nx=3,ny=2,lt=collect(range(-6.0,1.4,length=38)))
    nz=length(lt); tau=exp10.(lt); f(g)=[g(k,x,y) for k in 1:nz, x in 1:nx, y in 1:ny]
    T=f((k,x,y)->(4300+1700*tau[k]^0.25)*(1+0.02x-0.03y))
    rho=f((k,x,y)->3e-4*tau[k]^0.45*(1+0.05y))
    ne=f((k,x,y)->1e19*tau[k]^0.6*(1+0.1x))
    z=f((k,x,y)->-1.2e5*log(tau[k])*(1+0.03x)+2e4*y)
    v(s)=f((k,x,y)->s*sin(0.3k+x-y))
    grid=Grid3D(VerticalAxis(:log10tau500,lt),collect(0.0:nx-1).*4.8e4,collect(0.0:ny-1).*4.8e4)
    Atmosphere3D(grid,T,v(1e3),v(-7e2),v(2e3),zeros(nz,nx,ny);rho=rho,ne=ne,z=z,
        logtau500=repeat(reshape(lt,nz,1,1),1,nx,ny))
end
