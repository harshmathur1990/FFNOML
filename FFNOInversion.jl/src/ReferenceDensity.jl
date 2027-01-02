# ---------------------------------------------------------------------------------------------------------------------
# ReferenceDensityBackend: a density correction relative to an HSE or MHS reference ([density] reference = "hse" | "mhs").
#
# Every evaluation: HSEMHS (column HSE or MHS, the HSEMHSBackend of the run's [equilibrium]) reconstructs the reference
# state from T (and B) on its own view of the atmosphere (`reference_distributed`: the same T, velocity and field
# arrays, its own output fields): ρ_ref, P_h, nₑ_h, χ_h, z_h (and log τ_h). It is never run on the corrected density,
# which keeps the correction an independent degree of freedom. Two density pipelines (DensityCorrectionBackend with an
# external reference, each on its own view) then take ρ_ref: `corrected` with ρ = ρ_ref 10^q (q = delta_logrho, the
# control) and `base` with ρ_ref itself. The run's state is the reference corrected by their difference:
#   ρ = ρ_ref 10^q,   X = X_h · X_c / X_b  for X = P, nₑ, χ₅₀₀ (positive),   z = z_h + (z_c − z_b),   log τ likewise,
# so q = 0 gives X_c = X_b bitwise, a ratio of exactly 1 and a difference of exactly 0: the state, its tangent and its
# adjoint are HSEMHS's, bitwise (the zero-correction regression), whatever the conventions of the two pipelines (their
# quadrature, anchors and χ₅₀₀ cancel; only their response to q remains).
#
# Derivatives (chain through HSEMHS's tangent and adjoint):
#   tangent  δ(ρ_ref, X_h, z_h) = HSEMHS(δT, δB);  the pipelines with δρ_ref (δρ_c = 10^q δρ_ref + ρ ln 10 δq,
#            δρ_b = δρ_ref);  δX = X (δX_h/X_h + δX_c/X_c − δX_b/X_b),  δz = δz_h + δz_c − δz_b,  δρ = δρ_c
#   adjoint  X̄_h = X̄ X/X_h, X̄_c = X̄ X/X_c, X̄_b = −X̄ X/X_b, z̄_h = z̄_c = z̄, z̄_b = −z̄;  the pipelines' adjoints give
#            T̄, B̄, q̄ and ρ̄_ref (from c and b); ρ's own cotangent adds 10^q ρ̄ to ρ̄_ref and ρ ln 10 ρ̄ to q̄; HSEMHS's
#            adjoint takes ρ̄_ref with X̄_h, z̄_h and adds T̄, B̄. Every q-dependent term is a factor exactly 1 or a sum
#            exactly 0 at q = 0 (the pipelines' T̄ and B̄ are summed apart first), so the derivatives are HSEMHS's there.
# The two pipelines share the frozen boundary values (P_ref, gauge, m₁, reference heights): those of `base`, copied into
# `corrected` at preparation and after a restart, so their anchors cancel at q = 0 too.
# ---------------------------------------------------------------------------------------------------------------------

mutable struct ReferenceDensityBackend{H,C,B,D,HT,CT} <: AbstractEquilibriumBackend
    reference::H                     # HSEMHSBackend: the HSE or MHS reference
    reference_distributed::D         # its view of the atmosphere (T, v, B shared with the run's atmosphere)
    corrected::C                     # DensityCorrectionBackend, ρ = ρ_ref 10^q
    corrected_distributed::D
    base::B                          # DensityCorrectionBackend, ρ = ρ_ref
    base_distributed::D
    kind::Symbol                     # :hse or :mhs
    href::HT                         # tangent and cotangent scratch of the three (their input fields alias the caller's)
    cref::CT
    bref::HT
    # the two pipelines' own T̄ and B̄ (their adjoints accumulate there; the sum, exactly 0 at q = 0, is added to the caller's)
    corrected_bar::HT
    base_bar::HT
    # z axis with an inclined main view: HSEMHS's slanted-ray τ₅₀₀ (inclined_tau!) of the two pipelines' χ₅₀₀, so that the
    # log τ₅₀₀ correction runs along the same rays as the reference's; buffers in HSEMHS's (nz, ny, nx) layout. nothing
    # otherwise (log τ and log m axes, or a vertical or plane-parallel view: the pipelines' own τ is consistent there)
    ray::Any
    provenance::Dict{String,Any}
end

"""A view of `a` for an inner backend: the same T, velocity, field (and density correction) arrays, its own outputs."""
function _reference_view(a::Atmosphere3D;rho=nothing,delta_logrho=nothing)
    Atmosphere3D(a.grid,a.temperature,a.vx,a.vy,a.vz,a.vturb;magnetic_field=a.magnetic_field,rho,delta_logrho,
        z=a.column_heights ? copy(a.z) : vertical_coordinate(a.grid)===:z_m ? copy(a.z) : nothing,column_heights=a.column_heights)
end
_distributed_view(d::DistributedAtmosphere,a)=DistributedAtmosphere(a,d.global_grid,d.tile)

"""
    prepare_reference_density_equilibrium(eq, distributed, context; synthesis_eos=nothing) -> ReferenceDensityBackend

Collective, once. `eq` is a `[density]` configuration with reference "hse" or "mhs" (its `density.hsemhs` the HSEMHS
equilibrium). Prepares HSEMHS on its view of the atmosphere, reconstructs the reference once, prepares the two density
pipelines from it (the base first; its frozen boundary values are copied into the corrected one) and writes the initial
state into the atmosphere.
"""
function prepare_reference_density_equilibrium(eq::EquilibriumConfig,distributed::DistributedAtmosphere,context::ParallelContext;
        synthesis_eos=nothing,view::ViewGeometry=distributed.global_grid.view)
    d=eq.density; a=distributed.local_atmosphere
    d.reference in (:hse,:mhs) || throw(ArgumentError("reference density \"$(d.reference)\" is not an HSE or MHS reference"))
    a.delta_logrho===nothing && throw(ArgumentError("an HSE or MHS reference density needs the density correction (delta_logrho)"))
    # HSEMHS solves on the common axis: per-column heights would be dropped from the reference and cancel in the correction
    a.column_heights && throw(ArgumentError("per-column heights (z_columns_m) are not supported with an HSE or MHS reference density"))
    hview=_distributed_view(distributed,_reference_view(a))
    reference=prepare_equilibrium(d.hsemhs,hview,context;synthesis_eos,view)
    outcome=reconstruct_equilibrium!(reference,hview,context)
    outcome.valid || throw(ArgumentError("the initial atmosphere has no $(uppercase(String(d.reference))) reference state: "*
        "$(outcome.reason); $(join(outcome.messages,"; "))"))
    ha=hview.local_atmosphere
    bview=_distributed_view(distributed,_reference_view(a;rho=copy(ha.rho)))
    cview=_distributed_view(distributed,_reference_view(a;rho=copy(ha.rho),delta_logrho=a.delta_logrho))
    local options                                # the per-column maps: read on every rank, a failure on one is an error on all
    _density_agree(()->(options=density_backend_options(eq,length(distributed.global_grid.x),length(distributed.global_grid.y))),
        context,"reading the density backend's inputs")
    inner(correction)=DensityBackendOptions((n===:reference ? :prescribed : n===:correction ? correction :
        n===:external_reference ? true : getfield(options,n) for n in fieldnames(DensityBackendOptions))...)
    base=prepare_density_equilibrium(inner(:none),bview,context;synthesis_eos)
    corrected=prepare_density_equilibrium(inner(:delta_logrho),cview,context;synthesis_eos)
    _copy_frozen_values!(corrected,base)
    reconstruct_equilibrium!(corrected,cview,context).valid || throw(ArgumentError(
        "the initial atmosphere's corrected density has no state in the EOS or continuum tables"))
    provenance=merge(Dict{String,Any}(),base.provenance)
    provenance["density_reference"]="$(d.reference): $(reference.provenance["mode"]) (HSEMHS), reconstructed from T"*
        (d.reference===:mhs ? " and B" : "")*" at every evaluation"
    provenance["density_correction"]="delta_logrho: rho = rho_ref 10^q; P, ne, chi500 = the reference's times the "*
        "corrected/uncorrected ratio, z = the reference's plus the corrected minus uncorrected difference (exact at q = 0)"
    provenance["hsemhs_mode"]=reference.provenance["mode"]
    b=ReferenceDensityBackend(reference,hview,corrected,cview,base,bview,d.reference,AtmosphereCotangent(ha),
        AtmosphereCotangent(cview.local_atmosphere),AtmosphereCotangent(bview.local_atmosphere),AtmosphereCotangent(ha),
        AtmosphereCotangent(ha),_ray_buffers(reference,distributed),provenance)
    if b.ray!==nothing
        b.provenance["logtau500_correction"]="along the main view's slanted rays (HSEMHS inclined_tau!), as the reference's"
        # τ₅₀₀ is along the view's slanted rays here; m stays the vertical columns' (the pipelines' convention)
        b.provenance["mu_convention"]="z the grid (vertical); tau500 along the main view's slanted rays (mu = $(b.reference.workspace.view.mu), "*
            "HSEMHS's, for the reference and the correction); column mass m along the vertical columns: dm = rho |dz|"
        _ray_logtau500!(b)
    end
    folded=allreduce_sum(_combine_reference_state!(b,a),context)
    folded==0 || throw(ArgumentError("the initial atmosphere's combined heights fold in $folded column(s): the reference's "*
        "heights plus the corrected minus the uncorrected are not strictly decreasing"))
    _log_line(context,"EQUILIBRIUM density backend: $(provenance["density_reference"]); correction delta_logrho relative to it")
    b
end

"""The slanted-ray buffers (z axis, inclined main view), else nothing."""
function _ray_buffers(reference,distributed)
    vertical_coordinate(distributed.global_grid)===:z_m || return nothing
    ws=reference.workspace; HSEMHS.slant(ws.view)==(0.0,0.0) && return nothing
    nz,nx,ny=size(distributed.local_atmosphere.temperature)
    (chi=zeros(nz,ny,nx),tau=zeros(nz,ny,nx),zt1=zeros(ny,nx),ttm=zeros(UInt8,ny,nx))
end
"""The two pipelines' log τ₅₀₀ along HSEMHS's slanted rays of their χ₅₀₀, with HSEMHS's top closure (collective)."""
function _ray_logtau500!(b::ReferenceDensityBackend)
    ws=b.reference.workspace; r=b.ray
    for view in (b.corrected_distributed,b.base_distributed)
        a=view.local_atmosphere
        permutedims!(r.chi,a.chi500,(1,3,2))
        HSEMHS.inclined_tau!(r.tau,r.zt1,r.ttm,ws.par,r.chi,ws.axis,ws.dx,ws.dy,ws.view.mu,HSEMHS.slant(ws.view);
            top=ws.column.tau_top,H_max=ws.column.H_max)
        permutedims!(a.logtau500,r.tau,(1,3,2)); a.logtau500.=log10.(a.logtau500)
    end
    nothing
end

"""The frozen boundary values of `src` (anchor, m₁) into `dst`, a pipeline of the same mode and anchor."""
function _copy_frozen_values!(dst::DensityCorrectionBackend,src::DensityCorrectionBackend)
    dst.mode===src.mode && typeof(dst.anchor)===typeof(src.anchor) || throw(ArgumentError("the two density pipelines differ"))
    copyto!(dst.vertical.m_top,src.vertical.m_top)
    a=dst.anchor; s=src.anchor
    if a isa TotalPressureAnchor
        a.ln_reference=s.ln_reference; a.gauge=s.gauge
    elseif a isa NativeLevelAnchor
        dst.anchor=NativeLevelAnchor(dst.mode,dst.axis,s.value,copy(s.z_reference);source=s.source)
    elseif a isa TopAnchor
        dst.anchor=TopAnchor(copy(s.z_reference);source=s.source)
    end
    dst.run_state=src.run_state; dst.stamped=false
    dst
end

"""The run's state from the three: ρ = ρ_c; P, nₑ, χ₅₀₀ = X_h (X_c/X_b); z and log τ = h + (c − b). Returns the number of
this rank's columns whose combined z is not strictly decreasing (a sum of three monotonic height grids need not be);
the caller reduces it. No allocation."""
function _combine_reference_state!(b::ReferenceDensityBackend,a)
    h=b.reference_distributed.local_atmosphere; c=b.corrected_distributed.local_atmosphere; r=b.base_distributed.local_atmosphere
    T=a.temperature
    copyto!(_density_field!(a,:rho,T),c.rho)
    # the fields are taken by name (Union-typed): the element loops behind typed function barriers
    _ratio_combine!(_density_field!(a,:pgas,T),h.pgas,c.pgas,r.pgas)
    _ratio_combine!(_density_field!(a,:ne,T),h.ne,c.ne,r.ne)
    _ratio_combine!(_density_field!(a,:chi500,T),h.chi500,c.chi500,r.chi500)
    _difference_combine!(_density_field!(a,:z,T),h.z,c.z,r.z)
    _difference_combine!(_density_field!(a,:logtau500,T),h.logtau500,c.logtau500,r.logtau500)
    _folded_columns(a.z)
end
function _ratio_combine!(out::Array{Float64,3},xh::Array{Float64,3},xc::Array{Float64,3},xb::Array{Float64,3})
    @inbounds for i in eachindex(out,xh,xc,xb); out[i]=xh[i]*(xc[i]/xb[i]); end
    out
end
function _difference_combine!(out::Array{Float64,3},xh::Array{Float64,3},xc::Array{Float64,3},xb::Array{Float64,3})
    @inbounds for i in eachindex(out,xh,xc,xb); out[i]=xh[i]+(xc[i]-xb[i]); end
    out
end
"""Columns of `z` (nz, nx, ny) that are not strictly decreasing from the top."""
function _folded_columns(z)
    n=0
    @inbounds for y in axes(z,3),x in axes(z,2)
        for k in 2:size(z,1); z[k,x,y]<z[k-1,x,y] || (n+=1; break); end
    end
    n
end

"""
    reconstruct_equilibrium!(backend::ReferenceDensityBackend, distributed, context) -> EquilibriumOutcome

Collective. The reference (HSEMHS), then the two pipelines from its ρ_ref, then the combination. An invalid reference or
pipeline is that outcome (rejected as a trial as its backend rejects it); the atmosphere's fields are then not to be used.
"""
function reconstruct_equilibrium!(b::ReferenceDensityBackend,distributed::DistributedAtmosphere,context::ParallelContext)
    started=time()
    outcome=reconstruct_equilibrium!(b.reference,b.reference_distributed,context)
    outcome.valid || return outcome
    rho_ref=b.reference_distributed.local_atmosphere.rho
    set_density_reference!(b.base,rho_ref); set_density_reference!(b.corrected,rho_ref)
    for (p,view) in ((b.base,b.base_distributed),(b.corrected,b.corrected_distributed))
        o=reconstruct_equilibrium!(p,view,context)
        o.valid || return o
    end
    b.ray===nothing || _ray_logtau500!(b)
    # the combined heights must be a height grid in every column of every rank: else the trial is rejected
    folded=allreduce_sum(_combine_reference_state!(b,distributed.local_atmosphere),context)
    folded==0 || return EquilibriumOutcome(false,:folded_column,:density,outcome.effective_mode,outcome.steps,time()-started,
        ["the combined heights fold in $folded column(s) (reference + corrected − uncorrected not strictly decreasing)"],nothing)
    EquilibriumOutcome(true,:converged,:density,outcome.effective_mode,outcome.steps,time()-started,outcome.messages,outcome.detail)
end

equilibrium_rejects_trial(b::ReferenceDensityBackend,outcome::EquilibriumOutcome)=outcome.reason in (:eos_out_of_envelope,:folded_column) ||
    equilibrium_rejects_trial(b.reference,outcome)
supports_equilibrium_adjoint(b::ReferenceDensityBackend)=supports_equilibrium_adjoint(b.reference)
supports_equilibrium_tangent(b::ReferenceDensityBackend)=supports_equilibrium_tangent(b.reference)
set_equilibrium_record!(b::ReferenceDensityBackend,on::Bool)=(set_equilibrium_record!(b.reference,on); b)
equilibrium_recording(b::ReferenceDensityBackend)=equilibrium_recording(b.reference)
equilibrium_recorded(b::ReferenceDensityBackend)=equilibrium_recorded(b.reference)
synthesis_hydrogen(b::ReferenceDensityBackend)=synthesis_hydrogen(b.corrected)
close_equilibrium!(b::ReferenceDensityBackend)=close_equilibrium!(b.reference)
equilibrium_run_state(b::ReferenceDensityBackend)=equilibrium_run_state(b.base)
function restore_equilibrium_run_state!(b::ReferenceDensityBackend,state,distributed,context)
    restored=restore_equilibrium_run_state!(b.base,state,b.base_distributed,context)
    _copy_frozen_values!(b.corrected,b.base)
    _restored_provenance!(b.corrected)
    # only the restored boundary values' entries (the composite's own reference, correction and conventions stay)
    for (k,v) in b.base.provenance
        (startswith(k,"ptot_") || startswith(k,"anchor") || startswith(k,"reference_heights") || k in ("top_column_mass",
            "boundary_values_source")) && (b.provenance[k]=v)
    end
    haskey(b.base.provenance,"ptot_columns_below") || (delete!(b.provenance,"ptot_columns_below"); delete!(b.provenance,"ptot_columns_above"))
    restored
end
"""The corrected pipeline's column mass [kg m⁻²] (from the corrected ρ), with the reference backend's attributes."""
function gather_equilibrium_outputs(b::ReferenceDensityBackend,distributed,context)
    out=gather_equilibrium_outputs(b.corrected,b.corrected_distributed,context)
    out===nothing || (out["attributes"]=density_output_attributes(b.provenance))
    out
end

"""X̄_h = X̄ X/X_h (exactly X̄ at q = 0); X̄_c = −X̄_b = X̄ X/X_c at q = 0 (their shares then cancel exactly)."""
function _ratio_shares!(oh::Array{Float64,3},oc::Array{Float64,3},ob::Array{Float64,3},g::Array{Float64,3},x::Array{Float64,3},
        xh::Array{Float64,3},xc::Array{Float64,3},xb::Array{Float64,3})
    @inbounds for i in eachindex(oh,oc,ob,g,x,xh,xc,xb); oh[i]=g[i]*(x[i]/xh[i]); oc[i]=g[i]*(x[i]/xc[i]); ob[i]=-(g[i]*(x[i]/xb[i])); end
    nothing
end
function _difference_shares!(oh::Array{Float64,3},oc::Array{Float64,3},ob::Array{Float64,3},g::Array{Float64,3})
    @inbounds for i in eachindex(oh,oc,ob,g); z=g[i]; oh[i]=z; oc[i]=z; ob[i]=-z; end
    nothing
end
"""ρ̄_ref = (the pipelines' ρ̄_ref) + 10^q ρ̄, q̄ += ρ ln 10 ρ̄, T̄ += the pipelines' T̄ (their sum first)."""
function _reference_rho_bar!(hr::Array{Float64,3},q::Array{Float64,3},Tb::Array{Float64,3},rc::Array{Float64,3},rb::Array{Float64,3},
        rho::Array{Float64,3},rref::Array{Float64,3},rhobar::Array{Float64,3},ct::Array{Float64,3},bt::Array{Float64,3})
    @inbounds for i in eachindex(hr,q,Tb,rc,rb,rho,rref,rhobar,ct,bt)
        hr[i]=(rc[i]+rb[i])+(rho[i]/rref[i])*rhobar[i]
        q[i]+=rho[i]*log(10.0)*rhobar[i]
        Tb[i]+=ct[i]+bt[i]
    end
    nothing
end
function _add_sum!(out::Array{Float64,3},u::Array{Float64,3},v::Array{Float64,3})
    @inbounds for i in eachindex(out,u,v); out[i]+=u[i]+v[i]; end
    out
end

"""Point `t`'s input fields (temperature, field, density correction) at `d`'s arrays; its outputs stay its own."""
function _alias_inputs!(t,d)
    t.temperature=d.temperature; t.magnetic_field=d.magnetic_field
    t.delta_logrho===nothing || (t.delta_logrho=d.delta_logrho)
    t
end

"""
    equilibrium_jvp!(d, backend::ReferenceDensityBackend, distributed, context) -> d

From δT (δB, δq): HSEMHS's tangent, then each pipeline's with its δρ_ref, then the combination (file header).
"""
function equilibrium_jvp!(d,b::ReferenceDensityBackend,distributed,context)
    hd=_alias_inputs!(b.href,d)
    equilibrium_jvp!(hd,b.reference,b.reference_distributed,context)
    copyto!(b.base.rho_ref_tangent,hd.rho); copyto!(b.corrected.rho_ref_tangent,hd.rho)
    cd=_alias_inputs!(b.cref,d); bd=_alias_inputs!(b.bref,d)
    equilibrium_jvp!(cd,b.corrected,b.corrected_distributed,context)
    equilibrium_jvp!(bd,b.base,b.base_distributed,context)
    a=distributed.local_atmosphere; h=b.reference_distributed.local_atmosphere; c=b.corrected_distributed.local_atmosphere
    r=b.base_distributed.local_atmosphere
    copyto!(d.rho,cd.rho)
    _ratio_tangent!(d.pgas,a.pgas,h.pgas,c.pgas,r.pgas,hd.pgas,cd.pgas,bd.pgas)
    _ratio_tangent!(d.ne,a.ne,h.ne,c.ne,r.ne,hd.ne,cd.ne,bd.ne)
    _ratio_tangent!(d.chi500,a.chi500,h.chi500,c.chi500,r.chi500,hd.chi500,cd.chi500,bd.chi500)
    _difference_combine!(d.z,hd.z,cd.z,bd.z)
    d
end
"""δX = δX_h (X/X_h) + X (δX_c/X_c − δX_b/X_b): at q = 0 exactly δX_h (X/X_h = 1 and the bracket 0, bitwise)."""
function _ratio_tangent!(out::Array{Float64,3},x::Array{Float64,3},xh::Array{Float64,3},xc::Array{Float64,3},xb::Array{Float64,3},
        th::Array{Float64,3},tc::Array{Float64,3},tb::Array{Float64,3})
    @inbounds for i in eachindex(out,x,xh,xc,xb,th,tc,tb); out[i]=th[i]*(x[i]/xh[i])+x[i]*(tc[i]/xc[i]-tb[i]/xb[i]); end
    out
end

"""
    equilibrium_vjp!(bar, backend::ReferenceDensityBackend, distributed, context) -> HSEMHS's status

The pipelines' adjoints with their shares of the cotangent (T̄, B̄, q̄ into `bar`, ρ̄_ref into their `rho_ref_bar`), then
HSEMHS's with its share and ρ̄_ref (file header). `bar`'s output fields are not changed.
"""
function equilibrium_vjp!(bar,b::ReferenceDensityBackend,distributed,context)
    a=distributed.local_atmosphere; h=b.reference_distributed.local_atmosphere; c=b.corrected_distributed.local_atmosphere
    r=b.base_distributed.local_atmosphere
    # the pipelines' T̄ and B̄ in their own scratch, q̄ into the caller's; HSEMHS's T̄ and B̄ straight into the caller's
    cb=b.cref; bb=b.bref; cs=b.corrected_bar; bs=b.base_bar
    fill!(cs.temperature,0.0); fill!(bs.temperature,0.0)
    if cs.magnetic_field!==nothing
        for n in (:Bx,:By,:Bz); fill!(getfield(cs.magnetic_field,n),0.0); fill!(getfield(bs.magnetic_field,n),0.0); end
    end
    cb.temperature=cs.temperature; cb.magnetic_field=cs.magnetic_field; cb.delta_logrho=bar.delta_logrho
    bb.temperature=bs.temperature; bb.magnetic_field=bs.magnetic_field
    hb=_alias_inputs!(b.href,bar)
    _ratio_shares!(hb.pgas,cb.pgas,bb.pgas,bar.pgas,a.pgas,h.pgas,c.pgas,r.pgas)
    _ratio_shares!(hb.ne,cb.ne,bb.ne,bar.ne,a.ne,h.ne,c.ne,r.ne)
    _ratio_shares!(hb.chi500,cb.chi500,bb.chi500,bar.chi500,a.chi500,h.chi500,c.chi500,r.chi500)
    _difference_shares!(hb.z,cb.z,bb.z,bar.z)
    # ρ = ρ_ref 10^q: its own cotangent is added here (ρ̄_ref += 10^q ρ̄, q̄ += ρ ln 10 ρ̄), not through the pipelines, so that
    # their ρ̄_ref shares cancel exactly at q = 0
    fill!(cb.rho,0.0); fill!(bb.rho,0.0)
    equilibrium_vjp!(cb,b.corrected,b.corrected_distributed,context)
    equilibrium_vjp!(bb,b.base,b.base_distributed,context)
    _reference_rho_bar!(hb.rho,bar.delta_logrho,bar.temperature,b.corrected.rho_ref_bar,b.base.rho_ref_bar,c.rho,h.rho,bar.rho,
        cs.temperature,bs.temperature)
    if bar.magnetic_field!==nothing && cs.magnetic_field!==nothing
        _add_sum!(bar.magnetic_field.Bx,cs.magnetic_field.Bx,bs.magnetic_field.Bx)
        _add_sum!(bar.magnetic_field.By,cs.magnetic_field.By,bs.magnetic_field.By)
        _add_sum!(bar.magnetic_field.Bz,cs.magnetic_field.Bz,bs.magnetic_field.Bz)
    end
    equilibrium_vjp!(hb,b.reference,b.reference_distributed,context)
end
