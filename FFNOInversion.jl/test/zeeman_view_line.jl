using FFNOInversion
isdefined(Main,:_P6) || (const _P6=FFNOInversion)

# A Zeeman test line with its polarized terms' tangent and pullback in dual numbers: Gaussian absorption profile
# (Faraday part u e^{-u²}), opacity `strength` ρ, source function 1.2 T, Doppler shifted by the line-of-sight velocity.
struct _ZeemanViewLine <: _P6.AbstractLineOpacityModel
    center_m::Float64; width_m::Float64; strength::Float64
end
_P6.supports_analytic_derivatives(::_ZeemanViewLine)=true
const _VIEW_PATTERN=ZeemanPattern(1.0,2.5,0.0,0.0)
_gauss(a,u)=(exp(-u^2),u*exp(-u^2))
function _P6.add_opacity_emissivity!(χ,η,m::_ZeemanViewLine,wavelength,a,x,y,populations=nothing)
    for k in axes(χ,1), l in axes(χ,2)
        u=(wavelength[l]*(1+_P6.los_velocity(a,k,x,y)/299792458.0)-m.center_m)/m.width_m
        c=m.strength*a.rho[k,x,y]*exp(-u^2); χ[k,l]+=c; η[k,l]+=c*1.2a.temperature[k,x,y]
    end
end
"""The terms at level k and wavelength λ from (ρ, T, v_los, b1, b2, b3), generic over Real."""
function _view_terms(m,λ,rho,T,v,b1,b2,b3)
    g=ray_field(b1,b2,b3); absorb=m.strength*rho
    p=zeeman_profiles(_gauss,_VIEW_PATTERN,0.0,(λ*(1+v/299792458.0)-m.center_m)/m.width_m,
        LARMOR_COEFFICIENT*m.center_m^2/m.width_m*g.B,g)
    absorb,absorb*1.2T,p
end
_view_values(a,k,x,y,b)=(a.rho[k,x,y],a.temperature[k,x,y],_P6.los_velocity(a,k,x,y),b[1],b[2],b[3])
function _P6.add_polarized_opacity!(P,zl::ZeemanLine{_ZeemanViewLine},wavelength,a,x,y,populations,field;work=nothing)
    for k in axes(P,2)
        g=field[k]
        for l in eachindex(wavelength)
            u=(wavelength[l]*(1+_P6.los_velocity(a,k,x,y)/299792458.0)-zl.model.center_m)/zl.model.width_m
            absorb=zl.model.strength*a.rho[k,x,y]
            _P6._add_polarized_terms!(P,k,l,absorb,absorb*1.2a.temperature[k,x,y],
                zeeman_profiles(_gauss,_VIEW_PATTERN,0.0,u,LARMOR_COEFFICIENT*zl.model.center_m^2/zl.model.width_m*g.B,g))
        end
    end
end
function _P6.add_polarized_opacity_jvp!(Pd,zl::ZeemanLine{_ZeemanViewLine},wavelength,a,p,d,pd,x,y,lookup,b,bd;work=nothing)
    n=_P6.view_direction(a.grid.view); D=_P6.Differential{1}
    for k in axes(Pd,2)
        vd=n[1]*d.vx[k,x,y]+n[2]*d.vy[k,x,y]+n[3]*d.vz[k,x,y]
        dots=(d.rho[k,x,y],d.temperature[k,x,y],vd,bd[1,k],bd[2,k],bd[3,k]); vals=_view_values(a,k,x,y,b[:,k])
        args=ntuple(i->D(Float64(vals[i]),(Float64(dots[i]),)),6)
        for l in eachindex(wavelength)
            absorb,emit,ph=_view_terms(zl.model,wavelength[l],args...)
            terms=(absorb .* ph[1:7]...,emit .* ph[1:4]...)
            for j in 1:11; Pd[j,k,l]+=terms[j].partials[1]; end
        end
    end
end
function _P6.add_polarized_opacity_vjp!(bar,pbar,lookup,Pbar,zl::ZeemanLine{_ZeemanViewLine},wavelength,a,x,y,populations,b,bbar;
        work=nothing)
    for k in axes(Pbar,2)
        vals=_view_values(a,k,x,y,b[:,k]); args=ntuple(i->_P6._seed(vals[i],Val(6),i),Val(6))
        total=zero(args[1])
        for l in eachindex(wavelength)
            absorb,emit,ph=_view_terms(zl.model,wavelength[l],args...)
            terms=(absorb .* ph[1:7]...,emit .* ph[1:4]...)
            for j in 1:11; total+=Pbar[j,k,l]*terms[j]; end
        end
        g=total.partials
        bar.rho[k,x,y]+=g[1]; bar.temperature[k,x,y]+=g[2]; _P6.add_los_cotangent!(bar,a,k,x,y,g[3])
        bbar[1,k]+=g[4]; bbar[2,k]+=g[5]; bbar[3,k]+=g[6]
    end
end
