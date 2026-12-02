using Test
using FFNOInversion
import Muspel

include(joinpath(@__DIR__,"charge_conservation_setup.jl"))

# Hydrogen rate equations with charge conservation (src/RateEquations.jl) and their 1.5D radiation field (ext/RateRadiation.jl).
@testset "Rate equations with charge conservation" begin
    F=FFNOInversion
    atomfile=joinpath(get(ENV,"FFNO_ATOM_DIR","/mn/stornext/u3/harshm/Documents/WorkRepo/multi3d/input/atoms"),"atom.h6_tiago2.yaml")
    atom=read_rate_atom(atomfile)
    dir=mktempdir(); eos=charge_test_library(dir)
    metals(t,e)=metal_electrons(eos,t,e)

    @testset "atom" begin
        m=Muspel.read_atom(atomfile)
        @test F.nlevels(atom)==6 && atom.stage==[1,1,1,1,1,2] && atom.g==[2,8,18,32,50,1]
        @test length(atom.lines)==10 && length(atom.continua)==5
        @test count(c->c.kind===:omega,atom.collisions)==10 && count(c->c.kind===:ci,atom.collisions)==5
        for line in atom.lines                                          # A and λ₀ as Muspel's
            ml=m.lines[findfirst(l->abs(l.λ0-F._RE_C/line.ν0*1e9)<1e-6*l.λ0,m.lines)]
            @test isapprox(line.A,ml.Aul;rtol=1e-12)
            @test isapprox(line.Blu*atom.g[line.lo],line.Bul*atom.g[line.up];rtol=1e-14)
        end
        @test all(c->issorted(c.λ) && allunique(c.λ),atom.continua) && [c.lo for c in atom.continua]==1:5   # pieces merged
    end

    @testset "Planck radiation field: LTE" begin
        T=[4500.0,5800.0,6500.0,8000.0,1.0e4,2.0e4]; nh=[1e22,1e21,1e18,1e17,1e16,1e15]
        rates=planck_radiative_rates(atom,T)
        ne=nh.*0.3; pops=lte_populations(atom,T,ne,nh).*[1.3,0.7,1.1,0.9,1.2,0.6]        # perturbed start
        its=solve_rate_equations!(pops,ne,atom,rates,T,nh,metals)
        @test all(0 .< its .<= 40)
        @test maximum(abs.(pops./lte_populations(atom,T,ne,nh).-1))<1e-10            # detailed balance
        @test maximum(abs.(ne.-pops[end,:].-nh.*metals(T,ne))./ne)<1e-11             # charge
        @test maximum(abs.(vec(sum(pops;dims=1))./nh.-1))<1e-12                      # particles
        # independent of the start
        ne2=nh.*1e-3; pops2=lte_populations(atom,T,ne2,nh)
        solve_rate_equations!(pops2,ne2,atom,rates,T,nh,metals)
        @test ne2≈ne rtol=1e-9
    end

    @testset "1.5D radiation field" begin
        # isothermal, optically thick column in LTE: J → B at depth, J < B at the top, columns independent
        nz=60; zc=collect(range(3.0e6,-2.0e5;length=nz)); nx,ny=2,2; T=fill(6500.0,nz,nx,ny)
        rho=[2.5e-3*exp(-(zc[k]+2e5)/1.5e5) for k in 1:nz,_ in 1:nx,_ in 1:ny]; nh=rho./F._GIVEN_MASS_PER_H_KG
        ne=nh.*1e-3                                                        # continuum τ ≫ 1 at the bottom
        pops=permutedims(reshape(lte_populations(atom,vec(T),vec(ne),vec(nh)),6,nz,nx,ny),(2,3,4,1))
        grid=Grid3D(VerticalAxis(:z_m,zc),[0.0,4.8e4],[0.0,4.8e4]); z=repeat(reshape(zc,nz,1,1),1,nx,ny); v=zeros(nz,nx,ny)
        a=Atmosphere3D(grid,T,v,v,v,fill(1.0e3,nz,nx,ny);ne=ne,rho=rho,z=z)
        r=radiative_rates_1p5d(atom,a,pops;nmu=3,nphi=2)
        B=planck_radiative_rates(atom,vec(T)); cells=LinearIndices((nz,nx,ny))
        deep=cells[nz,1,1]; top=cells[1,1,1]
        @test all(isapprox.(r.jbar[:,deep],B.jbar[:,deep];rtol=2e-2))
        @test all(isapprox.(r.photo[:,deep],B.photo[:,deep];rtol=5e-2))
        @test r.jbar[5,top]<0.9*B.jbar[5,top] && r.photo[2,top]<0.9*B.photo[2,top]
        for x in 1:nx, y in 1:ny                                         # identical columns, identical rates
            @test r.jbar[:,cells[:,x,y]]==r.jbar[:,cells[:,1,1]] && r.photo[:,cells[:,x,y]]==r.photo[:,cells[:,1,1]]
        end
        # LTE populations in LTE radiation: the Newton step keeps them where the column is thick
        P=Matrix(reshape(permutedims(pops,(4,1,2,3)),6,:)); n=vec(copy(ne)); P.*=reshape(vec(nh)./vec(sum(P;dims=1)),1,:)
        solve_rate_equations!(P,n,atom,r,vec(T),vec(nh),metals)
        lte=lte_populations(atom,vec(T),n,vec(nh))
        @test isapprox(P[:,deep],lte[:,deep];rtol=2e-2)
    end
end
