# The polarized formal solution: (I, Q, U, V) along a ray, with the propagation matrix K and emission vector ε of the
# lines (PolarizedOpacity.jl) on top of the scalar χ and η of the continuum and the unsplit lines. Dividing by χ_I,
#
#   dI/dτ = I - S_eff,   S_eff = ε/χ_I - K' I,   K' = K/χ_I - 1 (zero diagonal),
#
# with τ along the ray away from the observer. DELO-linear (Rees, Murphy & Durrant 1989; Muspel's `stokes` branch) takes
# S_eff linear in τ over each step, with `ScalarFormalSolver`'s weights, so that
#
#   (1 + w3 K'_k) I_k = (w1 - w2 K'_{k+1}) I_{k+1} + w2 S_{k+1} + w3 S_k.
#
# Its sub-steps are the scalar solver's (`_substeps`): χ_I and ε_I log-linear, the reduced terms K' and ε_{Q,U,V}/χ_I
# linear in between. Without polarization every step is the scalar one operation for operation, so I is bit for bit
# `ScalarFormalSolver`'s. The functions are generic over `Real`: the JVP comes through dual numbers.

"""The Stokes solvers by their configuration name."""
const STOKES_SOLVERS=Dict("delo-linear"=>DELOLinearSolver())
"""The Stokes solver configured as `name` (`STOKES_SOLVERS`)."""
function stokes_solver(name::AbstractString)
    key=lowercase(strip(name))
    haskey(STOKES_SOLVERS,key) || throw(ArgumentError("unknown Stokes solver \"$name\"; known: $(join(sort!(collect(keys(STOKES_SOLVERS))),", "))"))
    STOKES_SOLVERS[key]
end

# A Zeeman line in a scalar (Stokes I) solution, or in a column without a magnetic field, is its field-free line.
@inline _add_opacity!(chi,eta,model::ZeemanLine,wavelength,atmosphere,x,y,populations,work)=
    _add_opacity!(chi,eta,model.model,wavelength,atmosphere,x,y,populations,work)

"""The reduced propagation terms (η_Q, η_U, η_V, ρ_Q, ρ_U, ρ_V)/χ_I of level k and wavelength l."""
@inline function _reduced_matrix(P,k,l,c)
    @inbounds (P[2,k,l]/c,P[3,k,l]/c,P[4,k,l]/c,P[5,k,l]/c,P[6,k,l]/c,P[7,k,l]/c)
end
"""The reduced emission (ε_Q, ε_U, ε_V)/χ_I of level k and wavelength l."""
@inline _reduced_emission(P,k,l,c)=@inbounds (P[9,k,l]/c,P[10,k,l]/c,P[11,k,l]/c)
@inline _lerp(a::Tuple,b::Tuple,t)=map((x,y)->(1-t)*x+t*y,a,b)

"""K' I for the reduced terms K = (kQ, kU, kV, rQ, rU, rV)."""
@inline function _reduced_product((kQ,kU,kV,rQ,rU,rV),(i,q,u,v))
    (kQ*q+kU*u+kV*v,kQ*i+rV*u-rU*v,kU*i-rV*q+rQ*v,kV*i+rU*q-rQ*u)
end

"""Solution x of (1 + a K') x = r. Gaussian elimination without pivoting: the leading minors of 1 + a K' are positive
for a propagation matrix (|η_{Q,U,V}| <= η_I) and a <= 1. At K' = 0 it returns r itself, exactly."""
@inline function _propagation_solve(a,(kQ,kU,kV,rQ,rU,rV),(r1,r2,r3,r4))
    aQ=a*kQ; aU=a*kU; aV=a*kV; bQ=a*rQ; bU=a*rU; bV=a*rV
    # column 1 (pivot 1)
    m22=1-aQ*aQ; m23=bV-aQ*aU; m24=-bU-aQ*aV; s2=r2-aQ*r1
    m32=-bV-aU*aQ; m33=1-aU*aU; m34=bQ-aU*aV; s3=r3-aU*r1
    m42=bU-aV*aQ; m43=-bQ-aV*aU; m44=1-aV*aV; s4=r4-aV*r1
    # column 2
    f3=m32/m22; m33-=f3*m23; m34-=f3*m24; s3-=f3*s2
    f4=m42/m22; m43-=f4*m23; m44-=f4*m24; s4-=f4*s2
    # column 3
    f=m43/m33; m44-=f*m34; s4-=f*s3
    x4=s4/m44; x3=(s3-m34*x4)/m33; x2=(s2-m23*x3-m24*x4)/m22
    (r1-aQ*x2-aU*x3-aV*x4,x2,x3,x4)
end

"""One DELO-linear step: the right-hand side (w1 - w2 K'_up) I + w2 S_up + w3 S_dn, then the solve with 1 + w3 K'_dn. For
I it adds in `ScalarFormalSolver`'s order."""
@inline function _delo_step((w1,w2,w3),I,Kup,Sup,Kdn,Sdn)
    KI=_reduced_product(Kup,I)
    rhs=map((i,ki,su,sd)->w1*i-w2*ki+w2*su+w3*sd,I,KI,Sup,Sdn)
    _propagation_solve(w3,Kdn,rhs)
end

"""
    formal_solve_stokes!(out, solver, χ, η, P, z; incident=nothing) -> out

(I, Q, U, V) emerging at point 1 into `out[l, 1:4]` (nλ x 4), from the scalar opacity and emissivity `χ`, `η` (nz x nλ:
the continuum and the unsplit lines) and the polarized line terms `P` (`polarized_opacity`, `POLARIZED_TERMS` x nz x
>= nλ), along the path `z` from the bottom point `nz` to the top point 1. The intensity entering at `nz` is the solution
for an infinitely deep medium of the bottom point's K and ε, (1 + K')⁻¹ ε/χ_I (`incident = nothing`), or the
unpolarized constant `incident`; a constant has no derivative. Sub-steps, weights and the order of the scalar sums are
`formal_solve!`'s with `ScalarFormalSolver`.
"""
function formal_solve_stokes!(out,::DELOLinearSolver,χ,η,P,z;incident=nothing)
    nz,nλ=size(χ); length(z)==nz || throw(DimensionMismatch("z column length mismatch"))
    size(η)==(nz,nλ) || throw(DimensionMismatch("χ and η differ in shape"))
    size(P,1)==length(POLARIZED_TERMS) && size(P,2)==nz && size(P,3)>=nλ ||
        throw(DimensionMismatch("polarized opacity buffer is not terms × levels × wavelengths"))
    size(out,1)>=nλ && size(out,2)==4 || throw(DimensionMismatch("Stokes output is not wavelengths × 4"))
    @inbounds for l in 1:nλ
        cb=χ[nz,l]+P[1,nz,l]; eb=η[nz,l]+P[8,nz,l]
        K=_reduced_matrix(P,nz,l,cb); E=_reduced_emission(P,nz,l,cb)
        source=(eb/cb,E...)
        I=incident===nothing ? _propagation_solve(one(cb),K,source) :
            (oftype(source[1],incident),zero(source[1]),zero(source[1]),zero(source[1]))
        for k in nz-1:-1:1
            ca=cb; ea=eb; Ka=K; Ea=E
            cb=χ[k,l]+P[1,k,l]; eb=η[k,l]+P[8,k,l]
            Kb=_reduced_matrix(P,k,l,cb); Eb=_reduced_emission(P,k,l,cb)
            m=_substeps(ca,cb,ea,eb)
            h=abs(z[k+1]-z[k])/m; chi_prev=ca
            for q in 1:m
                c=_substep_value(ca,cb,q,m); e=_substep_value(ea,eb,q,m)
                if q==m
                    Kq=Kb; Eq=Eb
                else
                    t=oftype(c,q/m); Kq=_lerp(Ka,Kb,t); Eq=_lerp(Ea,Eb,t)
                end
                next_source=(e/c,Eq...)
                I=_delo_step(_formal_weights(h*(chi_prev+c)/2),I,K,source,Kq,next_source)
                source=next_source; K=Kq; chi_prev=c
            end
            K=Kb; E=Eb
        end
        out[l,1],out[l,2],out[l,3],out[l,4]=I
    end
    out
end

"""`formal_column!` for Stokes: the native-axis weight scales the polarized terms as it does χ and η."""
function formal_column_stokes!(out,solver::AbstractStokesSolver,chi,eta,P,atmosphere,x,y,work::ColumnWorkspace)
    _axis_integration(atmosphere) ||
        return formal_solve_stokes!(out,solver,chi,eta,P,_geometric_path!(work.path,atmosphere,x,y))
    coordinate=_axis_coordinate!(work.coordinate,atmosphere,x,y)
    weight=_axis_weight!(work.weight,atmosphere,x,y)
    chi.*=weight; eta.*=weight
    @inbounds for l in axes(chi,2), k in axes(chi,1), j in axes(P,1)
        P[j,k,l]*=weight[k]
    end
    formal_solve_stokes!(out,solver,chi,eta,P,coordinate)
end

"""The Stokes buffers of a synthesis workspace for `nz` levels and `nλ` wavelengths (allocated once per size)."""
function _stokes_buffers!(work::SynthesisCache{T},nz,nλ) where T
    size(work.polarized,2)==nz && size(work.polarized,3)>=nλ ||
        (work.polarized=zeros(T,length(POLARIZED_TERMS),nz,max(nλ,size(work.extinction,2))))
    length(work.field)==nz || resize!(work.field,nz)
    size(work.stokes,1)>=nλ || (work.stokes=zeros(T,max(nλ,size(work.extinction,2)),4))
    work
end

"""Contributor opacities and the Stokes formal solution of column (x, y) into `stokes` (nλ x 4). The Zeeman lines add
their polarized terms when the atmosphere has a magnetic field (`field` holds it on the column), their field-free
opacity otherwise. `contributors` is a tuple (`Tuple(model.contributors)`): each opacity call is then compiled for its
model, and nothing is allocated (a loop over the abstract vector boxes the buffers at every call)."""
function _stokes_column!(stokes,solver,contributors::Tuple,chi,eta,P,field,wavelength,atmosphere,x,y,populations,work)
    fill!(chi,zero(eltype(chi))); fill!(eta,zero(eltype(eta))); fill!(P,zero(eltype(P)))
    magnetic=atmosphere.magnetic_field!==nothing
    magnetic && ray_field!(field,atmosphere,x,y)
    _add_stokes_opacities!(chi,eta,P,contributors,magnetic,wavelength,atmosphere,x,y,populations,field,work)
    formal_column_stokes!(stokes,solver,chi,eta,P,atmosphere,x,y,work)
end
@inline _add_stokes_opacities!(chi,eta,P,::Tuple{},magnetic,wavelength,atmosphere,x,y,populations,field,work)=nothing
@inline function _add_stokes_opacities!(chi,eta,P,contributors::Tuple,magnetic,wavelength,atmosphere,x,y,populations,field,work)
    c=first(contributors); p=c.populations===nothing ? populations : c.populations
    _add_stokes_opacity!(chi,eta,P,c.model,magnetic,wavelength,atmosphere,x,y,p,field,work)
    _add_stokes_opacities!(chi,eta,P,Base.tail(contributors),magnetic,wavelength,atmosphere,x,y,populations,field,work)
end
@inline _add_stokes_opacity!(chi,eta,P,model,magnetic,wavelength,atmosphere,x,y,populations,field,work)=
    _add_opacity!(chi,eta,model,wavelength,atmosphere,x,y,populations,work)
@inline _add_stokes_opacity!(chi,eta,P,model::ZeemanLine,magnetic,wavelength,atmosphere,x,y,populations,field,work)=
    magnetic ? add_polarized_opacity!(P,model,wavelength,atmosphere,x,y,populations,field;work) :
               _add_opacity!(chi,eta,model,wavelength,atmosphere,x,y,populations,work)

"""The cube's Stokes components (`stokes`, in I, Q, U, V order) of every column."""
function _synthesize_mixed!(data,wavelength,model::MixedIntensitySynthesizer{<:AbstractStokesSolver},atmosphere,
                            populations,threaded;label="wavelengths=$(length(wavelength))",stokes=(:I,))
    nx,ny=size(data,3),size(data,4); nλ=length(wavelength); ncolumns=nx*ny; nz=size(atmosphere.temperature,1)
    size(data,1)==nλ || throw(DimensionMismatch("spectral slice and wavelength grid differ"))
    size(data,2)==length(stokes) || throw(DimensionMismatch("Stokes axis and components differ"))
    index=map(s->findfirst(==(s),VALID_STOKES),stokes)
    foreach(w->_stokes_buffers!(w,nz,nλ),threaded.workspaces)
    progress=Progress(ncolumns;desc="Synthesis $label (rank-0 slab) ",dt=10,output=stdout,
                      enabled=SYNTHESIS_PROGRESS[])
    _stokes_columns!(data,index,model.solver,Tuple(model.contributors),wavelength,atmosphere,populations,threaded,progress)
    finish!(progress)
    data
end
function _stokes_columns!(data,index,solver,contributors,wavelength,atmosphere,populations,threaded,progress)
    nx,ny=size(data,3),size(data,4); nλ=length(wavelength)
    Threads.@threads :static for column in 1:nx*ny
        x=(column-1)%nx+1; y=(column-1)÷nx+1
        work=threaded.workspaces[Threads.threadid()]
        out=@view(work.stokes[1:nλ,:])
        _stokes_column!(out,solver,contributors,@view(work.extinction[:,1:nλ]),@view(work.emissivity[:,1:nλ]),
            @view(work.polarized[:,:,1:nλ]),work.field,wavelength,atmosphere,x,y,populations,work.column)
        for (i,s) in enumerate(index), l in 1:nλ
            data[l,i,x,y]=out[l,s]
        end
        next!(progress)
    end
end
