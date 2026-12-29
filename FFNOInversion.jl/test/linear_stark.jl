using Test
using FFNOInversion
import Muspel

# Hydrogen lines carry linear Stark broadening (Muspel's Stark_linear_Sutton, γ ∝ nₑ^(2/3)), as MULTI3D does; without it
# the Hβ wings were 22 % and the Hα wings 9 % brighter than MULTI3D's from the same populations. The term enters the
# opacity, its tangent and its adjoint through Muspel's broadening list; their nₑ derivatives against finite differences.
@testset "Linear Stark broadening of the hydrogen lines" begin
    F=FFNOInversion
    atom=joinpath(get(ENV,"FFNO_ATOM_DIR",joinpath(@__DIR__,"..","..","inputs","atoms")),"atom.h6_tiago2.yaml")
    lines=Muspel.read_atom(atom).lines
    # every line has exactly one nₑ^(2/3) term, Sutton's constant with coefficient 1
    for (line,(up,lo)) in zip(lines,((2,1),(3,1),(4,1),(5,1),(3,2),(4,2),(5,2),(4,3),(5,3),(5,4)))
        k=findall(≈(2/3),line.γ.electron_exp)
        @test length(k)==1 && line.γ.temp_exp[only(k)]==0 && line.γ.hydrogen_exp[only(k)]==0
        @test line.γ.coeff[only(k)]≈Muspel.ustrip(Muspel.γ_stark_linear(1.0Muspel.u"m^-3",up,lo)) rtol=1e-6
    end

    nz=4
    grid=Grid3D(VerticalAxis(:z_m,collect(range(2e6,0.0;length=nz))),[0.0],[0.0],ViewGeometry())
    a=Atmosphere3D(grid,reshape([8000.0,7000.0,6000.0,5500.0],nz,1,1),zeros(nz,1,1),zeros(nz,1,1),zeros(nz,1,1),
        reshape([1e3,2e3,1e3,5e2],nz,1,1);z=reshape(collect(range(2e6,0.0;length=nz)),nz,1,1))
    a.rho=reshape([1e-8,1e-7,1e-6,1e-5],nz,1,1); a.pgas=a.rho.*3e4; a.ne=reshape([1e17,1e18,1e19,1e20],nz,1,1)
    nh=a.rho./F._GIVEN_MASS_PER_H_KG
    p=[nh[k,1,1]*f for k in 1:nz,_ in 1:1,_ in 1:1,f in (0.7,1e-6,1e-7,1e-8,1e-9,0.3)]
    # neutral H of the broadening given with the atmosphere: the populations' neutral levels
    a.h_neutral=dropdims(sum(p[:,:,:,1:5];dims=4);dims=4); a.h_proton=p[:,:,:,6]
    for (index,lower,upper,center) in ((5,2,3,656.47),(6,2,4,486.27))   # Hα and Hβ, vacuum nm
        model=build_muspel_line_model(a,atom,index,lower,upper)
        γ=model.line.γ; gamma=Muspel.calc_broadening(γ,6000f0,1f20,1f22)
        stark=γ.coeff[only(findall(≈(2/3),γ.electron_exp))]*1f20^(2/3)
        @test stark>gamma-stark                                 # it dominates the damping at photospheric nₑ
        w=(center.+[-0.3,-0.1,-0.03,0.0,0.05,0.2]).*1e-9         # core and wings, where the damping matters
        chi_bar=reshape(collect(1.0:nz*length(w)),nz,length(w)).*1e3; eta_bar=chi_bar.*1e-9
        pairing(atm,k)=begin c=zeros(nz,length(w)); e=zeros(nz,length(w)); F.add_opacity_emissivity!(c,e,model,w,atm,1,1,p)
            sum(chi_bar[k,:].*c[k,:])+sum(eta_bar[k,:].*e[k,:]) end
        bar=F.AtmosphereCotangent(a)
        F.add_opacity_emissivity_vjp!(bar,zeros(size(p)),_->zeros(size(p)),chi_bar,eta_bar,model,w,a,1,1,p)
        for k in 1:nz
            # Float32 inside the opacity: a step of 3e-3 keeps rounding well below the tolerance
            h=3e-3*a.ne[k,1,1]; plus=deepcopy(a); plus.ne[k,1,1]+=h; minus=deepcopy(a); minus.ne[k,1,1]-=h
            fd=(pairing(plus,k)-pairing(minus,k))/(2h)
            @test bar.ne[k,1,1]≈fd rtol=2e-3
            # the tangent agrees with the adjoint
            d=F.AtmosphereCotangent(a); d.ne[k,1,1]=1.0
            cd=zeros(nz,length(w)); ed=zeros(nz,length(w))
            F.add_opacity_emissivity_jvp!(cd,ed,model,w,a,p,d,zeros(size(p)),1,1,_->zeros(size(p)))
            @test sum(chi_bar.*cd)+sum(eta_bar.*ed)≈bar.ne[k,1,1] rtol=1e-6
        end
    end
end
