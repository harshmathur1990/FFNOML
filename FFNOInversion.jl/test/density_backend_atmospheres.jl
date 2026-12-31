# Synthetic atmospheres for the prescribed-density backend tests (density_backend.jl, mpi_density_backend_worker.jl):
# T and P families on each native axis, ρ from the EOS table at (T, P), and a prescribed nₑ that is not the EOS's.

"""Axes of the three native coordinates (top first), nonuniform; the τ axis has no level at log τ = 0 unless `with_zero`."""
function _db_axis(kind;nz=36,with_zero=false)
    u=[(k-1)/(nz-1) for k in 1:nz]
    a=kind===:log10tau500 ? -6.2 .+ 7.6 .* u.^1.15 .+ 0.02 .* sin.(2.7 .* (1:nz)) :
      kind===:log10m ? -4.4 .+ 6.3 .* u.^0.95 .+ 0.02 .* cos.(1.9 .* (1:nz)) :
      1.6e6 .* (1 .- u.^0.6) .- 1.0e5 .+ 1.0e3 .* sin.(1.3 .* (1:nz))
    with_zero && (a[argmin(abs.(a))]=0.0)
    a
end

"""T [K] and P [Pa] of a photosphere-to-chromosphere column family on an axis, horizontally inhomogeneous."""
function _db_tp(kind,axis,nx,ny)
    nz=length(axis)
    f(g)=[g(k,x,y) for k in 1:nz,x in 1:nx,y in 1:ny]
    if kind===:log10tau500
        tau=exp10.(axis)
        T=f((k,x,y)->(4300+1900*tau[k]^0.28+1500*exp(-(axis[k]+5.2)^2))*(1+0.02x-0.015y))
        P=f((k,x,y)->(1.8e4*tau[k]^0.82+0.4)*(1+0.04y-0.02x))
    elseif kind===:log10m
        m=exp10.(axis)
        T=f((k,x,y)->(4400+1800*(m[k]/10)^0.5/(1+(m[k]/10)^0.4)+1200*exp(-(axis[k]+3.8)^2))*(1+0.02x-0.015y))
        P=f((k,x,y)->274*m[k]*(1+0.03y-0.01x))
    else
        T=f((k,x,y)->(4500+3000*exp(-((axis[k]-1.1e6)/3.5e5)^2)+2500*max(0,-axis[k])/1e5)*(1+0.02x-0.015y))
        P=f((k,x,y)->1.2e4*exp(-(axis[k]+1e5)/1.6e5)*(1+0.04y-0.02x))
    end
    T,P
end

"""An atmosphere with ρ from the table at (T, P) and a prescribed nₑ that is NOT the EOS's (1.4× it, modulated); `field`: a
magnetic field of tens of mT (B²/2μ₀ of the order of the photospheric gas pressure's percent)."""
function density_test_atmosphere(tab,kind;nx=4,ny=3,view=ViewGeometry(),with_zero=false,axis=_db_axis(kind;with_zero),z=nothing,field=false)
    T,P=_db_tp(kind,axis,nx,ny)
    rho=[exp(WittBifrostEOS.lnrho(tab,log(T[i]),log(P[i]))[1]) for i in eachindex(T)]
    ne=[exp(WittBifrostEOS.state(tab,log(T[i]),log(P[i]))[2])*1.4*(1+0.05sin(0.37i)) for i in eachindex(T)]
    grid=Grid3D(VerticalAxis(kind,axis),4.8e4 .* collect(0.0:nx-1),4.8e4 .* collect(0.0:ny-1),view)
    zero3=zeros(size(T))
    nz=length(axis)
    B=field ? MagneticField3D([0.02cos(0.4k+x) for k in 1:nz,x in 1:nx,y in 1:ny],[0.015sin(0.3k-y) for k in 1:nz,x in 1:nx,y in 1:ny],
        [0.03+0.01sin(0.2k+x+y) for k in 1:nz,x in 1:nx,y in 1:ny]) : nothing
    Atmosphere3D(grid,T,copy(zero3),copy(zero3),copy(zero3),copy(zero3);rho=reshape(rho,size(T)),ne=reshape(ne,size(T)),z,magnetic_field=B)
end
