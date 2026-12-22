# Derivatives of the Stokes synthesis: the tangent (JVP) of a column's (I, Q, U, V) through dual numbers, as for Stokes I,
# and its pullback (VJP), with a hand-written adjoint of the DELO-linear solver. The field enters the polarized line
# terms through its components along the ray's Q/U frame and the ray (`b`, 3 × n per column): the opacity kernels take
# their tangents and give their cotangents (`add_polarized_opacity_jvp!`, `add_polarized_opacity_vjp!`), and the column
# maps them to and from (Bx, By, Bz) of the atmosphere (`_column_field!`, `_field_cotangent!`) or a ray's samples.

"""`add_polarized_opacity_jvp!(Pd, model, wavelength, atmosphere, populations, tangent, population_tangent, x, y, lookup,
b, bd; work)`: add the tangent of the polarized terms of line `model` (`add_polarized_opacity!`) in column (x, y) to
`Pd`, for the atmosphere tangent `tangent` (an `AtmosphereCotangent`), the populations' and the field components' `b`
tangent `bd` (3 × levels, along the Q/U frame's axes and the ray). Defined for the Muspel lines by the Muspel extension."""
function add_polarized_opacity_jvp! end
"""`add_polarized_opacity_vjp!(atmosphere_bar, population_bar, lookup, Pbar, model, wavelength, atmosphere, x, y,
populations, b, bbar; work)`: add the pullback of the polarized terms of line `model` in column (x, y), for their
cotangent `Pbar`, to the atmosphere's, the populations' and the field components' (`bbar`, 3 × levels) cotangents."""
function add_polarized_opacity_vjp! end

# A Zeeman line without a field is its field-free line, in derivatives as in synthesis
add_opacity_emissivity_jvp!(cd,ed,model::ZeemanLine,wavelength,a,p,d,pd,x,y,lookup;kwargs...)=
    add_opacity_emissivity_jvp!(cd,ed,model.model,wavelength,a,p,d,pd,x,y,lookup;kwargs...)
add_opacity_emissivity_vjp!(bar,population_bar,lookup,chi_bar,eta_bar,model::ZeemanLine,wavelength,a,x,y,populations;kwargs...)=
    add_opacity_emissivity_vjp!(bar,population_bar,lookup,chi_bar,eta_bar,model.model,wavelength,a,x,y,populations;kwargs...)

# ---------------------------------------------------------------------------
# The DELO-linear pullback
# ---------------------------------------------------------------------------

@inline _dot4(a,b)=a[1]*b[1]+a[2]*b[2]+a[3]*b[3]+a[4]*b[4]
"""The reduced terms of K'ᵀ (K' with the magneto-optical terms negated)."""
@inline _transposed((kQ,kU,kV,rQ,rU,rV))=(kQ,kU,kV,-rQ,-rU,-rV)
"""The gradient of ȳ·K'x in the reduced terms (kQ, kU, kV, rQ, rU, rV)."""
@inline _reduced_outer(y,x)=(y[1]*x[2]+y[2]*x[1],y[1]*x[3]+y[3]*x[1],y[1]*x[4]+y[4]*x[1],
    y[3]*x[4]-y[4]*x[3],y[4]*x[2]-y[2]*x[4],y[2]*x[3]-y[3]*x[2])

"""The pullback of `_delo_step` at its result `x` for the cotangent `xbar`: the cotangents of the incoming Stokes vector,
of the upper point's reduced terms and source, of the lower point's, and of the three weights. With r̄ = (1 + w3 K')⁻ᵀ x̄
(the transposed system, solved as the forward one is)."""
@inline function _delo_step_vjp((w1,w2,w3),I,Kup,Sup,Kdn,Sdn,x,xbar)
    r=_propagation_solve(w3,_transposed(Kdn),xbar)
    KI=_reduced_product(Kup,I); Kx=_reduced_product(Kdn,x)
    Ibar=map((ri,ti)->w1*ri-w2*ti,r,_reduced_product(_transposed(Kup),r))
    Kup_bar=map(g->-w2*g,_reduced_outer(r,I)); Kdn_bar=map(g->-w3*g,_reduced_outer(r,x))
    Sup_bar=map(ri->w2*ri,r); Sdn_bar=map(ri->w3*ri,r)
    w_bar=(_dot4(r,I),_dot4(r,Sup)-_dot4(r,KI),_dot4(r,Sdn)-_dot4(r,Kx))
    Ibar,Kup_bar,Sup_bar,Kdn_bar,Sdn_bar,w_bar
end

"""The sub-points of the step from point k+1 to point k at wavelength l into `s` (χ_I, ε_I, the reduced terms and the
Stokes vector, from `I` entering), as `formal_solve_stokes!` takes them; the sub-step count, their length and Δz."""
@inline function _stokes_substeps!(s::StokesColumnWork,χ,η,P,z,k,l,I)
    c=s.c; e=s.e; Kq=s.K; Eq=s.E; Iq=s.I
    @inbounds begin
        ca=χ[k+1,l]+P[ETA_I,k+1,l]; ea=η[k+1,l]+P[EPS_I,k+1,l]; cb=χ[k,l]+P[ETA_I,k,l]; eb=η[k,l]+P[EPS_I,k,l]
        Ka=_reduced_matrix(P,k+1,l,ca); Ea=_reduced_emission(P,k+1,l,ca)
        Kb=_reduced_matrix(P,k,l,cb); Eb=_reduced_emission(P,k,l,cb)
        m=_substeps(ca,cb,ea,eb); dz=z[k+1]-z[k]; h=abs(dz)/m
        c[1]=ca; e[1]=ea; Kq[1]=Ka; Eq[1]=Ea; Iq[1]=I
        for q in 1:m
            c[q+1]=_substep_value(ca,cb,q,m); e[q+1]=_substep_value(ea,eb,q,m)
            if q==m
                Kq[q+1]=Kb; Eq[q+1]=Eb
            else
                t=oftype(ca,q/m); Kq[q+1]=_lerp(Ka,Kb,t); Eq[q+1]=_lerp(Ea,Eb,t)
            end
            Iq[q+1]=_delo_step(_formal_weights(h*(c[q]+c[q+1])/2),Iq[q],Kq[q],(e[q]/c[q],Eq[q]...),Kq[q+1],
                (e[q+1]/c[q+1],Eq[q+1]...))
        end
    end
    m,h,dz
end

"""Add the cotangents (c̄, ē, K̄, Ē) of a point's χ_I, ε_I and reduced terms, `scale` times, to its slots of `Pbar`
(`_formal_solve_stokes_vjp!` keeps them there until it converts them)."""
@inline function _add_point_bar!(Pbar,k,l,scale,cb,eb,Kb,Eb)
    @inbounds begin
        Pbar[ETA_I,k,l]+=scale*cb; Pbar[EPS_I,k,l]+=scale*eb
        for j in 1:6; Pbar[j+1,k,l]+=scale*Kb[j]; end
        for j in 1:3; Pbar[j+8,k,l]+=scale*Eb[j]; end
    end
    nothing
end

"""
    _formal_solve_stokes_vjp!(chi_bar, eta_bar, Pbar, z_bar, solver, χ, η, P, z, out_bar, s; incident=nothing)

The pullback of `formal_solve_stokes!` for the cotangent `out_bar` (nλ × 4) of its result: `chi_bar`, `eta_bar` and
`Pbar` are overwritten, `z_bar` accumulated. A forward pass keeps the Stokes vector entering each step; the reverse
pass recomputes each step's sub-points (`_stokes_substeps!`) and pulls back through them, the steps' sub-points to the
points as the forward interpolates them (χ_I and ε_I log-linear, the reduced terms linear), and finally the reduced
terms (K/χ_I, ε/χ_I) to the terms. A given `incident` intensity is a constant. Allocates nothing.
"""
function _formal_solve_stokes_vjp!(chi_bar,eta_bar,Pbar,z_bar,::DELOLinearSolver,χ,η,P,z,out_bar,s::StokesColumnWork;
        incident=nothing)
    nz,nλ=size(χ); T=eltype(χ)
    size(out_bar,1)>=nλ && size(out_bar,2)==4 || throw(DimensionMismatch("Stokes cotangent is not wavelengths × 4"))
    length(s.before)>=nz || throw(DimensionMismatch("Stokes work is not sized for the column"))
    fill!(chi_bar,zero(T)); fill!(eta_bar,zero(T)); fill!(Pbar,zero(T))
    c=s.c; e=s.e; Kq=s.K; Eq=s.E; Iq=s.I; cbar=s.cbar; ebar=s.ebar; Kbar=s.Kbar; Sbar=s.Sbar; before=s.before
    z6=ntuple(_->zero(T),6); z4=ntuple(_->zero(T),4)
    @inbounds for l in 1:nλ
        # forward: the bottom point's Stokes vector and the vector entering each step
        cn=χ[nz,l]+P[ETA_I,nz,l]; en=η[nz,l]+P[EPS_I,nz,l]
        Kn=_reduced_matrix(P,nz,l,cn); En=_reduced_emission(P,nz,l,cn)
        I0=incident===nothing ? _propagation_solve(one(T),Kn,(en/cn,En...)) : (T(incident),zero(T),zero(T),zero(T))
        I=I0
        for k in nz-1:-1:1
            before[k]=I
            m,_,_=_stokes_substeps!(s,χ,η,P,z,k,l,I); I=Iq[m+1]
        end
        # reverse, from the top
        Ibar=(out_bar[l,1],out_bar[l,2],out_bar[l,3],out_bar[l,4])
        for k in 1:nz-1
            m,h,dz=_stokes_substeps!(s,χ,η,P,z,k,l,before[k])
            for q in 1:m+1; cbar[q]=zero(T); ebar[q]=zero(T); Kbar[q]=z6; Sbar[q]=z4; end
            for q in m:-1:1
                average=(c[q]+c[q+1])/2
                w1,w2,w3,dw1,dw2,dw3=_formal_weights_derivative(h*average)
                Ib,Kub,Sub,Kdb,Sdb,wb=_delo_step_vjp((w1,w2,w3),Iq[q],Kq[q],(e[q]/c[q],Eq[q]...),Kq[q+1],
                    (e[q+1]/c[q+1],Eq[q+1]...),Iq[q+1],Ibar)
                Kbar[q]=Kbar[q].+Kub; Kbar[q+1]=Kbar[q+1].+Kdb; Sbar[q]=Sbar[q].+Sub; Sbar[q+1]=Sbar[q+1].+Sdb
                dt_bar=wb[1]*dw1+wb[2]*dw2+wb[3]*dw3
                cbar[q]+=dt_bar*h/2; cbar[q+1]+=dt_bar*h/2
                dz_bar=dt_bar*sign(dz)*average/m
                z_bar[k+1]+=dz_bar; z_bar[k]-=dz_bar
                Ibar=Ib
            end
            # sub-points to the points: S = (ε_I/χ_I, Ẽ); χ_I and ε_I log-linear in q/m, K̃ and Ẽ linear
            ca=c[1]; ea=e[1]; cb=c[m+1]; eb=e[m+1]
            for q in 0:m
                S=Sbar[q+1]; cq=c[q+1]; eq=e[q+1]
                cbq=cbar[q+1]-S[1]*(eq/cq)/cq; ebq=ebar[q+1]+S[1]/cq; Eb=(S[2],S[3],S[4])
                if q==0
                    _add_point_bar!(Pbar,k+1,l,one(T),cbq,ebq,Kbar[q+1],Eb)
                elseif q==m
                    _add_point_bar!(Pbar,k,l,one(T),cbq,ebq,Kbar[q+1],Eb)
                else
                    t=oftype(ca,q/m)
                    _add_point_bar!(Pbar,k+1,l,1-t,cbq*cq/ca,ebq*eq/ea,Kbar[q+1],Eb)
                    _add_point_bar!(Pbar,k,l,t,cbq*cq/cb,ebq*eq/eb,Kbar[q+1],Eb)
                end
            end
        end
        # the bottom point's vector, (1 + K')⁻¹ S
        if incident===nothing
            S=_propagation_solve(one(T),_transposed(Kn),Ibar)
            _add_point_bar!(Pbar,nz,l,one(T),-S[1]*(en/cn)/cn,S[1]/cn,map(g->-g,_reduced_outer(S,I0)),(S[2],S[3],S[4]))
        end
        _point_bars_to_terms!(chi_bar,eta_bar,Pbar,χ,P,nz,l)
    end
    chi_bar,eta_bar,Pbar,z_bar
end

"""The points' (χ_I, ε_I, K/χ_I, ε/χ_I) cotangents, kept in `Pbar` (`_add_point_bar!`), to χ, η and the terms at
wavelength l."""
@inline function _point_bars_to_terms!(chi_bar,eta_bar,Pbar,χ,P,nz,l)
    T=eltype(chi_bar)
    @inbounds for k in 1:nz
        cn=χ[k,l]+P[ETA_I,k,l]; acc=zero(T)
        for j in (2,3,4,5,6,7,9,10,11)
            g=Pbar[j,k,l]; acc+=g*P[j,k,l]; Pbar[j,k,l]=g/cn
        end
        cb=Pbar[ETA_I,k,l]-acc/cn^2; eb=Pbar[EPS_I,k,l]
        chi_bar[k,l]=cb; Pbar[ETA_I,k,l]=cb; eta_bar[k,l]=eb
    end
    nothing
end

# ---------------------------------------------------------------------------
# The DELO-Bezier pullback
# ---------------------------------------------------------------------------

"""The pullback of `_steffen(hu, hd, yu, y0, yd)` for the cotangent `vbar` of its value: the cotangents of
(hu, hd, yu, y0, yd), on the branch the forward takes."""
@inline function _steffen_vjp(hu,hd,yu,y0,yd,vbar)
    su=(y0-yu)/hu; sd=(yd-y0)/hd; z=zero(vbar)
    w=(su*hd+sd*hu)/(hu+hd); branch=_steffen_branch(su,sd,w)
    branch==0 && return z,z,z,z,z
    if branch==1
        sub=2vbar; sdb=z; hub=z; hdb=z
    elseif branch==2
        sub=z; sdb=2vbar; hub=z; hdb=z
    else
        s=hu+hd; sub=vbar*hd/s; sdb=vbar*hu/s; hub=vbar*(sd-w)/s; hdb=vbar*(su-w)/s
    end
    # su = (y0 - yu)/hu, sd = (yd - y0)/hd
    hub-sub*su/hu, hdb-sdb*sd/hd, -sub/hu, sub/hu-sdb/hd, sdb/hd
end

"""The pullback of `_bezier_step` at its result `x` for the cotangent `xbar`: the cotangents of the incoming vector, of
the upwind and downwind reduced terms, their derivatives, the two source vectors and theirs, and of Δτ. With
λ = M⁻ᵀ x̄ for the step's matrix M (solved as the forward system is)."""
@inline function _bezier_step_vjp(dt,I,Ku,K0,dKu,dK0,Su,S0,dSu,dS0,x,xbar)
    co=_bezier3_coefficients(_seed(dt,Val(1),1))
    ε,α,β,γ,θ=map(c->c.value,co); dε,dα,dβ,dγ,dθ=map(c->c.partials[1],co)
    d=dt/3; g=γ*d; b=θ*d; a=β+θ+b; cu=g-γ-α
    M=_bezier_matrix(a,b,K0,dK0)
    λ=_solve4((M[1],M[5],M[9],M[13],M[2],M[6],M[10],M[14],M[3],M[7],M[11],M[15],M[4],M[8],M[12],M[16]),xbar)   # Mᵀ
    Kut=_transposed(Ku); K0t=_transposed(K0)
    Kuλ=_reduced_product(Kut,λ); KuKuλ=_reduced_product(Kut,Kuλ); dKuλ=_reduced_product(_transposed(dKu),λ)
    K0λ=_reduced_product(K0t,λ)
    KuI=_reduced_product(Ku,I); KuKuI=_reduced_product(Ku,KuI); dKuI=_reduced_product(dKu,I); KuSu=_reduced_product(Ku,Su)
    K0S0=_reduced_product(K0,S0); K0x=_reduced_product(K0,x); K0K0x=_reduced_product(K0,K0x); dK0x=_reduced_product(dK0,x)
    Ibar=map((l,p,q,r)->ε*l+cu*p+g*(q-r),λ,Kuλ,KuKuλ,dKuλ)
    Kub=map((p,q,r,s)->cu*p+g*(q+r-s),_reduced_outer(λ,I),_reduced_outer(λ,KuI),_reduced_outer(Kuλ,I),_reduced_outer(λ,Su))
    dKub=map(p->-g*p,_reduced_outer(λ,I))
    Sub=map((l,p)->(α+γ)*l-g*p,λ,Kuλ); dSub=map(v->g*v,λ)
    S0b=map((l,p)->(β+θ)*l+b*p,λ,K0λ); dS0b=map(v->-b*v,λ)
    K0b=map((p,q,r,s)->b*p-a*q-b*(r+s),_reduced_outer(λ,S0),_reduced_outer(λ,x),_reduced_outer(λ,K0x),_reduced_outer(K0λ,x))
    dK0b=map(p->b*p,_reduced_outer(λ,x))
    # the scalars: ε, α, γ, the products g = γd and b = θd, and a = β + θ + b of the matrix
    εb=_dot4(λ,I); λSu=_dot4(λ,Su); λKuI=_dot4(λ,KuI); λS0=_dot4(λ,S0)
    αb=λSu-λKuI; γb=λSu-λKuI
    gb=λKuI+_dot4(λ,KuKuI)-_dot4(λ,dKuI)-_dot4(λ,KuSu)+_dot4(λ,dSu)
    ab=-_dot4(λ,K0x)
    bb=_dot4(λ,K0S0)-_dot4(λ,dS0)-_dot4(λ,K0K0x)+_dot4(λ,dK0x)+ab
    βb=λS0+ab; θb=λS0+ab+bb*d; γb+=gb*d
    db=gb*γ+bb*θ
    dtb=εb*dε+αb*dα+βb*dβ+γb*dγ+θb*dθ+db/3
    Ibar,Kub,K0b,dKub,dK0b,Sub,S0b,dSub,dS0b,dtb
end

@inline _addt(a::Tuple,b::Tuple)=map(+,a,b)

"""
    _formal_solve_stokes_vjp!(chi_bar, eta_bar, Pbar, z_bar, ::DELOBezierSolver, χ, η, P, z, out_bar, s; incident=nothing)

The pullback of DELO-Bezier's `formal_solve_stokes!` (arguments as for DELO-linear's). A forward pass keeps, per point,
χ_I, its path derivative, the Δτ of the step above it, the τ derivatives of K' and S and the Stokes vector entering
each step; the reverse pass pulls back through the steps, then the derivatives (Steffen's on the branch taken, or the
one-sided slopes at the ends), the Δτ's and the path derivatives of χ_I, then the path lengths. Allocates nothing.
"""
function _formal_solve_stokes_vjp!(chi_bar,eta_bar,Pbar,z_bar,::DELOBezierSolver,χ,η,P,z,out_bar,s::StokesColumnWork;
        incident=nothing)
    nz,nλ=size(χ); T=eltype(χ)
    size(out_bar,1)>=nλ && size(out_bar,2)==4 || throw(DimensionMismatch("Stokes cotangent is not wavelengths × 4"))
    length(s.before)>=nz || throw(DimensionMismatch("Stokes work is not sized for the column"))
    _bezier_work!(s,nz)
    nz>=2 || throw(ArgumentError("DELO-Bezier needs at least two points"))
    _bezier_path_contract(z)
    fill!(chi_bar,zero(T)); fill!(eta_bar,zero(T)); fill!(Pbar,zero(T))
    c=s.bc; ch=s.bch; dt=s.bdt; dK=s.bdK; dS=s.bdS; before=s.before
    cb=s.bcb; chb=s.bchb; dtb=s.bdtb; Kb=s.bKb; Sb=s.bSb; dKb=s.bdKb; dSb=s.bdSb; hb=s.bhb
    z6=ntuple(_->zero(T),Val(6)); z4=ntuple(_->zero(T),Val(4))
    h(k)=abs(z[k+1]-z[k])
    @inbounds for l in 1:nλ
        # forward: χ_I and its path derivative, the Δτ's, the derivatives of K' and S, the vector entering each step
        for k in 1:nz; c[k]=χ[k,l]+P[ETA_I,k,l]; end
        ch[nz]=(c[nz-1]-c[nz])/h(nz-1); ch[1]=(c[1]-c[2])/h(1)
        for j in 2:nz-1; ch[j]=_steffen(h(j),h(j-1),c[j+1],c[j],c[j-1]); end
        for k in 1:nz-1; dt[k]=_bezier_dtau(h(k),c[k+1],c[k],ch[k+1],ch[k]); end
        for j in 1:nz
            _,Sj,Kj=_bezier_point(χ,η,P,j,l)
            if j==nz || j==1
                ku=j==nz ? nz : 2; kd=ku-1
                _,Sd,Kd=_bezier_point(χ,η,P,kd,l); _,Su,Ku=_bezier_point(χ,η,P,ku,l)
                dK[j]=_slope(dt[kd],Ku,Kd); dS[j]=_slope(dt[kd],Su,Sd)
            else
                _,Su,Ku=_bezier_point(χ,η,P,j+1,l); _,Sd,Kd=_bezier_point(χ,η,P,j-1,l)
                dK[j]=_steffen(dt[j],dt[j-1],Ku,Kj,Kd); dS[j]=_steffen(dt[j],dt[j-1],Su,Sj,Sd)
            end
        end
        _,Sn,Kn=_bezier_point(χ,η,P,nz,l)
        I0=incident===nothing ? _propagation_solve(one(T),Kn,Sn) : (T(incident),zero(T),zero(T),zero(T))
        I=I0
        for k in nz-1:-1:1
            before[k]=I
            _,Su,Ku=_bezier_point(χ,η,P,k+1,l); _,S0,K0=_bezier_point(χ,η,P,k,l)
            I=_bezier_step(dt[k],I,Ku,K0,dK[k+1],dK[k],Su,S0,dS[k+1],dS[k])
        end
        emergent=I
        # reverse through the steps, from the top
        for k in 1:nz; cb[k]=zero(T); chb[k]=zero(T); dtb[k]=zero(T); hb[k]=zero(T); Kb[k]=z6; Sb[k]=z4; dKb[k]=z6; dSb[k]=z4; end
        Ibar=(out_bar[l,1],out_bar[l,2],out_bar[l,3],out_bar[l,4])
        for k in 1:nz-1
            _,Su,Ku=_bezier_point(χ,η,P,k+1,l); _,S0,K0=_bezier_point(χ,η,P,k,l)
            x=k==1 ? emergent : before[k-1]        # the step's result: the vector entering the step above it
            Ib,Kub,K0b,dKub,dK0b,Sub,S0b,dSub,dS0b,db=_bezier_step_vjp(dt[k],before[k],Ku,K0,dK[k+1],dK[k],Su,S0,
                dS[k+1],dS[k],x,Ibar)
            Kb[k+1]=_addt(Kb[k+1],Kub); Kb[k]=_addt(Kb[k],K0b); dKb[k+1]=_addt(dKb[k+1],dKub); dKb[k]=_addt(dKb[k],dK0b)
            Sb[k+1]=_addt(Sb[k+1],Sub); Sb[k]=_addt(Sb[k],S0b); dSb[k+1]=_addt(dSb[k+1],dSub); dSb[k]=_addt(dSb[k],dS0b)
            dtb[k]+=db; Ibar=Ib
        end
        # the bottom point's vector, (1 + K')⁻¹ S
        if incident===nothing
            r=_propagation_solve(one(T),_transposed(Kn),Ibar)
            Sb[nz]=_addt(Sb[nz],r); Kb[nz]=_addt(Kb[nz],map(g->-g,_reduced_outer(r,I0)))
        end
        # the τ derivatives of K' and S to the points and the Δτ's
        for j in 1:nz
            _,Sj,Kj=_bezier_point(χ,η,P,j,l)
            if j==nz || j==1
                ku=j==nz ? nz : 2; kd=ku-1; Δ=dt[kd]
                dtb[kd]-=(sum(map(*,dKb[j],dK[j]))+sum(map(*,dSb[j],dS[j])))/Δ
                Kb[kd]=_addt(Kb[kd],map(g->g/Δ,dKb[j])); Kb[ku]=_addt(Kb[ku],map(g->-g/Δ,dKb[j]))
                Sb[kd]=_addt(Sb[kd],map(g->g/Δ,dSb[j])); Sb[ku]=_addt(Sb[ku],map(g->-g/Δ,dSb[j]))
            else
                _,Su,Ku=_bezier_point(χ,η,P,j+1,l); _,Sd,Kd=_bezier_point(χ,η,P,j-1,l)
                for e in 1:6
                    hu_,hd_,yu_,y0_,yd_=_steffen_vjp(dt[j],dt[j-1],Ku[e],Kj[e],Kd[e],dKb[j][e])
                    dtb[j]+=hu_; dtb[j-1]+=hd_
                    Kb[j+1]=Base.setindex(Kb[j+1],Kb[j+1][e]+yu_,e); Kb[j]=Base.setindex(Kb[j],Kb[j][e]+y0_,e)
                    Kb[j-1]=Base.setindex(Kb[j-1],Kb[j-1][e]+yd_,e)
                end
                for e in 1:4
                    hu_,hd_,yu_,y0_,yd_=_steffen_vjp(dt[j],dt[j-1],Su[e],Sj[e],Sd[e],dSb[j][e])
                    dtb[j]+=hu_; dtb[j-1]+=hd_
                    Sb[j+1]=Base.setindex(Sb[j+1],Sb[j+1][e]+yu_,e); Sb[j]=Base.setindex(Sb[j],Sb[j][e]+y0_,e)
                    Sb[j-1]=Base.setindex(Sb[j-1],Sb[j-1][e]+yd_,e)
                end
            end
        end
        # Δτ_k = h/2 (c_{k+1} + c_k) + h²/12 (χ'_{k+1} - χ'_k)
        for k in 1:nz-1
            g=dtb[k]; hk=h(k)
            cb[k+1]+=g*hk/2; cb[k]+=g*hk/2; chb[k+1]+=g*hk^2/12; chb[k]-=g*hk^2/12
            hb[k]+=g*((c[k+1]+c[k])/2+hk/6*(ch[k+1]-ch[k]))
        end
        # the path derivatives of χ_I
        hb[nz-1]-=chb[nz]*ch[nz]/h(nz-1); cb[nz-1]+=chb[nz]/h(nz-1); cb[nz]-=chb[nz]/h(nz-1)
        hb[1]-=chb[1]*ch[1]/h(1); cb[1]+=chb[1]/h(1); cb[2]-=chb[1]/h(1)
        for j in 2:nz-1
            hu_,hd_,yu_,y0_,yd_=_steffen_vjp(h(j),h(j-1),c[j+1],c[j],c[j-1],chb[j])
            hb[j]+=hu_; hb[j-1]+=hd_; cb[j+1]+=yu_; cb[j]+=y0_; cb[j-1]+=yd_
        end
        for k in 1:nz-1
            g=hb[k]*sign(z[k+1]-z[k]); z_bar[k+1]+=g; z_bar[k]-=g
        end
        # the points: S = (ε_I/χ_I, Ẽ), χ_I directly in Δτ
        for j in 1:nz
            cj=c[j]; ej=η[j,l]+P[EPS_I,j,l]; S=Sb[j]
            _add_point_bar!(Pbar,j,l,one(T),cb[j]-S[1]*(ej/cj)/cj,S[1]/cj,Kb[j],(S[2],S[3],S[4]))
        end
        _point_bars_to_terms!(chi_bar,eta_bar,Pbar,χ,P,nz,l)
    end
    chi_bar,eta_bar,Pbar,z_bar
end

# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------

"""The (co)tangent of a contributor's population array `source` among `bar`, laid out as the `populations` it is one of
(`_population_lookup`); nothing without populations. A struct, not a closure: it passes through function barriers
without being boxed."""
struct _PopulationLookup{P,B}
    populations::P; bar::B
end
(l::_PopulationLookup)(source)=_population_lookup(l.populations,l.bar,source)
(l::_PopulationLookup{Nothing})(source)=nothing

"""The field components of column (x, y) along its view's Q/U frame and ray into `s.b` (as `ray_field!` projects them),
their tangent for the field tangent `Bd` (a `MagneticField3D` or `nothing`: none) into `s.bd`, and the `RayField`s into
`s.field`. False, and nothing done, for an atmosphere without a field."""
function _column_field!(s::StokesColumnWork,a,Bd,x,y)
    B=a.magnetic_field; B===nothing && return false
    f=stokes_frame(a.grid.view)
    @inbounds for k in axes(s.b,2)
        bx=B.Bx[k,x,y]; by=B.By[k,x,y]; bz=B.Bz[k,x,y]
        s.b[1,k]=_component(f.e1,bx,by,bz); s.b[2,k]=_component(f.e2,bx,by,bz); s.b[3,k]=_component(f.n,bx,by,bz)
        if Bd===nothing
            s.bd[1,k]=s.bd[2,k]=s.bd[3,k]=0
        else
            dx=Bd.Bx[k,x,y]; dy=Bd.By[k,x,y]; dz=Bd.Bz[k,x,y]
            s.bd[1,k]=_component(f.e1,dx,dy,dz); s.bd[2,k]=_component(f.e2,dx,dy,dz); s.bd[3,k]=_component(f.n,dx,dy,dz)
        end
    end
    _ray_fields!(s)
    true
end
"""`s.field[k]` = the `RayField` of the components `s.b[:, k]`."""
function _ray_fields!(s::StokesColumnWork)
    @inbounds for k in axes(s.b,2); s.field[k]=ray_field(s.b[1,k],s.b[2,k],s.b[3,k]); end
    s
end
"""Add the field components' cotangent `s.bd` of column (x, y) to the field cotangent `Bbar` (a `MagneticField3D`)."""
function _field_cotangent!(Bbar,s::StokesColumnWork,a,x,y)
    f=stokes_frame(a.grid.view)
    @inbounds for k in axes(s.bd,2)
        g1=s.bd[1,k]; g2=s.bd[2,k]; g3=s.bd[3,k]
        Bbar.Bx[k,x,y]+=f.e1[1]*g1+f.e2[1]*g2+f.n[1]*g3
        Bbar.By[k,x,y]+=f.e1[2]*g1+f.e2[2]*g2+f.n[2]*g3
        Bbar.Bz[k,x,y]+=f.e1[3]*g1+f.e2[3]*g2+f.n[3]*g3
    end
    Bbar
end

# The contributors' opacities and their tangents, by recursion over the tuple (`_add_stokes_opacities!`)
@inline _stokes_opacities_jvp!(c,e,cd,ed,P,Pd,::Tuple{},magnetic,wavelength,a,p,d,pd,lookup,x,y,s,work)=nothing
@inline function _stokes_opacities_jvp!(c,e,cd,ed,P,Pd,contributors::Tuple,magnetic,wavelength,a,p,d,pd,lookup,x,y,s,work)
    con=first(contributors)
    source=con.populations===nothing ? p : con.populations
    source_dot=con.populations===nothing && p isa AbstractDict ? nothing : lookup(source)
    _stokes_opacity_jvp!(c,e,cd,ed,P,Pd,con.model,magnetic,wavelength,a,source,d,source_dot,lookup,x,y,s,work)
    _stokes_opacities_jvp!(c,e,cd,ed,P,Pd,Base.tail(contributors),magnetic,wavelength,a,p,d,pd,lookup,x,y,s,work)
end
@inline function _stokes_opacity_jvp!(c,e,cd,ed,P,Pd,model,magnetic,wavelength,a,p,d,pd,lookup,x,y,s,work)
    _add_opacity!(c,e,model,wavelength,a,x,y,p,work)
    _add_opacity_jvp!(cd,ed,model,wavelength,a,p,d,pd,x,y,lookup,work)
end
@inline function _stokes_opacity_jvp!(c,e,cd,ed,P,Pd,model::ZeemanLine,magnetic,wavelength,a,p,d,pd,lookup,x,y,s,work)
    magnetic || return _stokes_opacity_jvp!(c,e,cd,ed,P,Pd,model.model,magnetic,wavelength,a,p,d,pd,lookup,x,y,s,work)
    add_polarized_opacity!(P,model,wavelength,a,x,y,p,s.field;work)
    add_polarized_opacity_jvp!(Pd,model,wavelength,a,p,d,pd,x,y,lookup,s.b,s.bd;work)
end

"""
    _stokes_column_jvp!(out, solver, contributors, wavelength, a, p, d, pd, lookup, x, y, c, e, cd, ed, cj, ej, zj,
                        magnetic, work; incident=nothing)

Tangent (nλ × 4) of column (x, y)'s Stokes vector into `out`, as `_mixed_synthesis_column_jvp!` gives Stokes I: the
opacities and their tangents (the polarized terms into `work.stokes`), then `formal_solve_stokes!` in dual numbers. With
`magnetic`, the field components and their tangent are in `work.stokes.b`, `.bd` and its `RayField`s in `.field`.
"""
function _stokes_column_jvp!(out,solver,contributors::Tuple,wavelength,a,p,d,pd,lookup,x,y,c,e,cd,ed,cj,ej,zj,magnetic,
        work::ColumnWorkspace;incident=nothing)
    s=work.stokes; nz=size(c,1); nl=length(wavelength); D=Differential{1}
    P=s.P; Pd=s.Pd; Pj=s.Pj; oj=s.oj
    fill!(c,0); fill!(e,0); fill!(cd,0); fill!(ed,0); fill!(P,0); fill!(Pd,0)
    _stokes_opacities_jvp!(c,e,cd,ed,P,Pd,contributors,magnetic,wavelength,a,p,d,pd,lookup,x,y,s,work)
    if _axis_integration(a)
        weight=_axis_weight!(work.weight,a,x,y); coordinate=_axis_coordinate!(work.coordinate,a,x,y)
        wd=_mass_integration(a) ? (work.wd.=-weight.*@view(d.rho[:,x,y])./@view(a.rho[:,x,y])) :
            (work.wd.=-weight.*@view(d.chi500[:,x,y])./@view(a.chi500[:,x,y]))
        @inbounds for l in 1:nl, k in 1:nz
            cj[k,l]=D(c[k,l]*weight[k],(cd[k,l]*weight[k]+c[k,l]*wd[k],))
            ej[k,l]=D(e[k,l]*weight[k],(ed[k,l]*weight[k]+e[k,l]*wd[k],))
            for j in axes(P,1); Pj[j,k,l]=D(P[j,k,l]*weight[k],(Pd[j,k,l]*weight[k]+P[j,k,l]*wd[k],)); end
        end
        for k in 1:nz; zj[k]=D(coordinate[k],(0.0,)); end
    else
        coordinate=_geometric_path!(work.path,a,x,y); factor=path_factor(a.grid.view)
        @inbounds for l in 1:nl, k in 1:nz
            cj[k,l]=D(c[k,l],(cd[k,l],)); ej[k,l]=D(e[k,l],(ed[k,l],))
            for j in axes(P,1); Pj[j,k,l]=D(P[j,k,l],(Pd[j,k,l],)); end
        end
        for k in 1:nz; zj[k]=D(coordinate[k],(d.z[k,x,y]*factor,)); end
    end
    formal_solve_stokes!(oj,solver,cj,ej,Pj,zj;incident)
    @inbounds for i in 1:4, l in 1:nl; out[l,i]=oj[l,i].partials[1]; end
    out
end

# The contributors' pullbacks, by recursion over the tuple
@inline _stokes_opacities_vjp!(bar,pbar,lookup,chi_bar,eta_bar,Pbar,::Tuple{},magnetic,wavelength,a,x,y,p,s,work)=nothing
@inline function _stokes_opacities_vjp!(bar,pbar,lookup,chi_bar,eta_bar,Pbar,contributors::Tuple,magnetic,wavelength,a,x,y,
        p,s,work)
    con=first(contributors)
    source=con.populations===nothing ? p : con.populations
    source_bar=con.populations===nothing && p isa AbstractDict ? nothing : lookup(source)
    _stokes_opacity_vjp!(bar,source_bar,lookup,chi_bar,eta_bar,Pbar,con.model,magnetic,wavelength,a,x,y,source,s,work)
    _stokes_opacities_vjp!(bar,pbar,lookup,chi_bar,eta_bar,Pbar,Base.tail(contributors),magnetic,wavelength,a,x,y,p,s,work)
end
@inline _stokes_opacity_vjp!(bar,pbar,lookup,chi_bar,eta_bar,Pbar,model,magnetic,wavelength,a,x,y,p,s,work)=
    _add_opacity_vjp!(bar,pbar,lookup,chi_bar,eta_bar,model,wavelength,a,x,y,p,work)
@inline _stokes_opacity_vjp!(bar,pbar,lookup,chi_bar,eta_bar,Pbar,model::ZeemanLine,magnetic,wavelength,a,x,y,p,s,work)=
    magnetic ? add_polarized_opacity_vjp!(bar,pbar,lookup,Pbar,model,wavelength,a,x,y,p,s.b,s.bd;work) :
        _add_opacity_vjp!(bar,pbar,lookup,chi_bar,eta_bar,model.model,wavelength,a,x,y,p,work)

"""
    _stokes_column_vjp!(atmosphere_bar, population_bar, lookup, chi, eta, chi_bar, eta_bar, z_bar, solver, contributors,
                        a, populations, wavelength, seed, x, y, magnetic, work; incident=nothing)

Pullback of column (x, y)'s Stokes vector for its cotangent `seed` (nλ × 4), as `_mixed_synthesis_column_vjp!` for
Stokes I: the opacities, the solver's pullback (through the native-axis weight, which scales the polarized terms too),
then the contributors' pullbacks. With `magnetic`, the field components are in `work.stokes.b` and their cotangent is
left in `work.stokes.bd` for the caller (`_field_cotangent!`).
"""
function _stokes_column_vjp!(atmosphere_bar,population_bar,lookup,chi,eta,chi_bar,eta_bar,z_bar,solver,contributors::Tuple,
        a,populations,wavelength,seed,x,y,magnetic,work::ColumnWorkspace;incident=nothing)
    T=eltype(chi); s=work.stokes; P=s.P; Pbar=s.Pd
    fill!(chi,zero(T)); fill!(eta,zero(T)); fill!(P,zero(T)); fill!(z_bar,zero(T)); fill!(s.bd,zero(T))
    _add_stokes_opacities!(chi,eta,P,contributors,magnetic,wavelength,a,x,y,populations,s.field,work)
    if _axis_integration(a)
        weight=_axis_weight!(work.weight,a,x,y); nl=size(chi,2)
        chiw=@view(work.chiw[:,1:nl]); etaw=@view(work.etaw[:,1:nl]); chiw.=chi.*weight; etaw.=eta.*weight
        Pw=s.Pw
        @inbounds for l in axes(P,3), k in axes(P,2), j in axes(P,1); Pw[j,k,l]=P[j,k,l]*weight[k]; end
        _formal_solve_stokes_vjp!(chi_bar,eta_bar,Pbar,z_bar,solver,chiw,etaw,Pw,_axis_coordinate!(work.coordinate,a,x,y),
            seed,s)
        weight_bar=work.weight_bar
        @inbounds for k in axes(chi,1)
            acc=zero(T)
            for l in axes(chi,2)
                acc+=chi_bar[k,l]*chi[k,l]+eta_bar[k,l]*eta[k,l]
                for j in axes(P,1); acc+=Pbar[j,k,l]*P[j,k,l]; end
            end
            weight_bar[k]=acc
        end
        if _mass_integration(a)
            @views atmosphere_bar.rho[:,x,y].-=weight_bar.*weight./a.rho[:,x,y]
        else
            @views atmosphere_bar.chi500[:,x,y].-=weight_bar.*weight./a.chi500[:,x,y]
        end
        chi_bar.*=weight; eta_bar.*=weight
        @inbounds for l in axes(P,3), k in axes(P,2), j in axes(P,1); Pbar[j,k,l]*=weight[k]; end
    else
        _formal_solve_stokes_vjp!(chi_bar,eta_bar,Pbar,z_bar,solver,chi,eta,P,_geometric_path!(work.path,a,x,y),seed,s;
            incident)
        v=a.grid.view
        is_vertical(v) || (z_bar.*=T(path_factor(v)))       # path z/μ
        @views atmosphere_bar.z[:,x,y].+=z_bar
    end
    _stokes_opacities_vjp!(atmosphere_bar,population_bar,lookup,chi_bar,eta_bar,Pbar,contributors,magnetic,wavelength,a,x,y,
        populations,s,work)
    nothing
end

"""The positions in (I, Q, U, V) of the components of a Stokes axis `stokes` (a tuple of symbols), or of `n` components:
1 is Stokes I, 4 all four."""
function _stokes_positions(stokes,n)
    stokes===nothing || return map(c->findfirst(==(c),VALID_STOKES),Tuple(stokes))
    n==4 && return (1,2,3,4)
    n==1 && return (1,)
    throw(ArgumentError("give the Stokes components of a $n-component spectrum"))
end

function _synthesis_jvp!(output,wavelength,model::MixedIntensitySynthesizer{<:AbstractStokesSolver},a,p,d,pd;stokes=nothing)
    nz,nx,ny=size(a.temperature); nl=length(wavelength); ncolumns=nx*ny
    index=_stokes_positions(stokes,size(output,2)); contributors=Tuple(model.contributors); solver=model.solver
    Bd=d.magnetic_field
    next=Threads.Atomic{Int}(1)
    lookup(source)=_population_lookup(p,pd,source)
    tangent_task(work,last)=begin
        c=@view(work.chi[:,1:nl]); e=@view(work.eta[:,1:nl]); cd=@view(work.chi_bar[:,1:nl]); ed=@view(work.eta_bar[:,1:nl])
        cj=@view(work.cj[:,1:nl]); ej=@view(work.ej[:,1:nl]); zj=work.zj; s=_stokes_work!(work.stokes,nz,nl)
        while (i=Threads.atomic_add!(next,1))<=ncolumns
            x=(i-1)%nx+1; y=(i-1)÷nx+1
            magnetic=_column_field!(s,a,Bd,x,y)
            _stokes_column_jvp!(s.out,solver,contributors,wavelength,a,p,d,pd,lookup,x,y,c,e,cd,ed,cj,ej,zj,magnetic,work)
            for (j,q) in enumerate(index), l in 1:nl; output[l,j,x,y]=s.out[l,q]; end
            i>=last && break
        end
    end
    works=_acquire_workspaces(Float64,nz,nl,max(1,min(Threads.nthreads(),ncolumns)))
    try
        tangent_task(first(works),1)
        _wait_all_rethrow([Threads.@spawn(tangent_task(work,ncolumns)) for work in works])
    finally
        _release_workspaces!(works)
    end
    output
end

function _mixed_synthesis_vjp!(atmosphere_bar,population_bar,model::MixedIntensitySynthesizer{<:AbstractStokesSolver},
        atmosphere,populations,wavelength,intrinsic_bar;threaded::Bool=true,stokes=nothing)
    lookup(source)=_population_lookup(populations,population_bar,source)
    nz,nx,ny=size(atmosphere.temperature); nlambda=length(wavelength); T=eltype(intrinsic_bar)
    index=_stokes_positions(stokes,size(intrinsic_bar,2)); contributors=Tuple(model.contributors); solver=model.solver
    Bbar=atmosphere_bar.magnetic_field
    ncolumns=nx*ny; ntasks=threaded ? max(1,min(Threads.nthreads(),ncolumns)) : 1
    works=_acquire_workspaces(T,nz,nlambda,ntasks)
    try
        next=Threads.Atomic{Int}(1)
        pull(work,last)=begin
            chi=@view(work.chi[:,1:nlambda]); eta=@view(work.eta[:,1:nlambda])
            chi_bar=@view(work.chi_bar[:,1:nlambda]); eta_bar=@view(work.eta_bar[:,1:nlambda])
            s=_stokes_work!(work.stokes,nz,nlambda)
            while (i=Threads.atomic_add!(next,1))<=ncolumns
                x=(i-1)%nx+1; y=(i-1)÷nx+1
                if !all(iszero,@view(intrinsic_bar[:,:,x,y]))
                    fill!(s.out,zero(T))
                    for (j,q) in enumerate(index), l in 1:nlambda; s.out[l,q]=intrinsic_bar[l,j,x,y]; end
                    magnetic=_column_field!(s,atmosphere,nothing,x,y)
                    _stokes_column_vjp!(atmosphere_bar,population_bar,lookup,chi,eta,chi_bar,eta_bar,work.z_bar,solver,
                        contributors,atmosphere,populations,wavelength,s.out,x,y,magnetic,work)
                    magnetic && _field_cotangent!(Bbar,s,atmosphere,x,y)
                end
                i>=last && break
            end
        end
        if threaded
            pull(first(works),1)
            _wait_all_rethrow([Threads.@spawn(pull(work,ncolumns)) for work in works])
        else
            pull(only(works),ncolumns)
        end
    finally
        _release_workspaces!(works)
    end
    population_bar
end
