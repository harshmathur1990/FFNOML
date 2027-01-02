using Test, FFNOInversion, LinearAlgebra, Random
import Muspel
import WittBifrostEOS

# Inversions with the prescribed-density backend, end to end, on each native coordinate (density_inversion_fixtures.jl:
# the population mesh, Muspel Hα and Ca II 8542): the adjoint objective gradient against central differences, the
# residual JVP/VJP dot test, matrix-free LM with accepted and rejected steps and the invariants after each, restart
# equivalence with P_ref and m₁ restored from the checkpoint, an inclined main view, two cameras, and the bytes per call
# and persistent memory of the backend's hot paths. MPI: mpi_density_inversion_worker.jl.

const DIN=FFNOInversion
const DIN_TABLE=get(ENV,"HSEMHS_EOS_TABLE","")
isdefined(Main,:density_inversion_problem) || include("density_inversion_fixtures.jl")

_din_rel(a,b)=norm(a.-b)/max(norm(b),eps())
# Central differences with one Richardson step at scaled steps 2e-3 and 1e-3 (2 K and 1 K): the forward model rounds the
# line opacities in Float32 (Muspel), so smaller steps see its rounding, not the derivative
function _din_oracle(problem,layout,p,ctx;h=1e-3)
    g(h)=_din_quiet(()->objective_gradient!(FiniteDifferenceObjectiveGradient(step=h),problem,layout,p,ctx)).gradient
    (4 .*g(h).-g(2h))./3
end
function _din_directional(problem,layout,p,v,ctx)
    x=scaled_parameters(layout,p)
    J(e)=_din_quiet(()->evaluate_objective!(problem,layout,DIN._physical_from_scaled(layout,x.+e.*v),ctx)).components.total
    d(h)=(J(h)-J(-h))/(2h)
    (4d(1e-3)-d(2e-3))/3
end
# Hα's opacity and its tangent are Float32 in Muspel: its residual products agree to 1e-8 to 4e-5 (Ca II 8542's to 1e-13)
const DIN_DOT_TOLERANCE=1e-4
_din_bytes(f)=(f(); f(); minimum(@allocated(f()) for _ in 1:3))
function _din_quiet(f)
    local value
    mktemp() do _,io; redirect_stdout(io) do; value=f(); end; end
    value
end

"""Bytes per call after warm-up of the backend's hot paths and the full residual (in a function: no global boxing)."""
function density_inversion_bytes(f)
    p=f.problem; b=f.backend; d=f.distributed; ctx=f.context; a=d.local_atmosphere
    params=initial_parameters(f.layout).+50.0
    lin=_din_quiet(()->DIN.coupled_residual_linearization(p,f.layout,params,ctx))
    t=AtmosphereCotangent(a); t.temperature.=0.01 .* a.temperature
    bar=AtmosphereCotangent(a); bar.pgas.=1 ./a.pgas; bar.chi500.=1 ./a.chi500; bar.z.=1e-5
    v=sin.(1:length(params)); w=cos.(1:length(lin.residual))
    kernel()=(DIN._density_state!(b,a.temperature,a.delta_logrho); DIN._density_reduce!(b.counts,ctx); DIN._density_finish!(b,a); nothing)
    r=(reconstruction_kernel=_din_bytes(kernel),
       equilibrium_jvp=_din_bytes(()->equilibrium_jvp!(t,b,d,ctx)),
       equilibrium_vjp=_din_bytes(()->equilibrium_vjp!(bar,b,d,ctx)),
       residual_evaluation=_din_bytes(()->_din_quiet(()->evaluate_objective!(p,f.layout,params,ctx))),
       residual_jvp=_din_bytes(()->DIN.residual_jvp(lin,v)),
       residual_vjp=_din_bytes(()->DIN.residual_vjp(lin,w)))
    r
end

if isfile(DIN_TABLE)
mktempdir() do dir
tab=WittBifrostEOS.load_table(DIN_TABLE)
eos=WittmannEOS(WittBifrostEOS.build_libwitt(dir),joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
CASES=[(:log10tau500,"total pressure",(;)),(:log10tau500,"total pressure, inclined main view, field",(view=ViewGeometry(0.7,30.0,:inclined),field=true)),
       (:log10m,"total pressure, field",(field=true,)),(:log10m,"native level",(anchor=:native_level,)),(:z_m,"grid",(;)),
       # nₑ from the EOS ([electron_density] source = "eos"): δnₑ reaches the network inputs and the opacities
       (:log10tau500,"total pressure, EOS ne",(options=(electron_density=:eos,),)),
       (:log10m,"total pressure, field, EOS ne",(field=true,options=(electron_density=:eos,))),(:z_m,"grid, EOS ne",(options=(electron_density=:eos,),))]

# Ca II 8542 alone for the comparisons with finite differences: its forward model is smooth, so they converge as h²
# to the adjoint. Hα's Muspel opacity takes the Voigt profile from a Float32 table (kinks at the table's nodes) and its
# tangent is evaluated in Float32: with Hα the residual products agree to DIN_DOT_TOLERANCE only.
@testset "Density inversion: gradient, residual products ($kind, $name)" for (kind,name,opts) in CASES
    p=[5060.0,4960.0,5030.0,5050.0,4980.0,5040.0,5025.0,4965.0]
    for lines in ((:CA,),(:H,:CA))
        f=_din_quiet(()->density_inversion_problem(tab,eos,kind;lines,id="din-$kind-$name-$lines",opts...))
        lin=_din_quiet(()->DIN.coupled_residual_linearization(f.problem,f.layout,p,f.context))
        v=sin.(1:length(p)); w=cos.(1:length(lin.residual))
        jv=DIN.residual_jvp(lin,v); vjw=DIN.residual_vjp(lin,w)
        dot_rel=abs(dot(jv,w)-dot(v,vjw))/max(abs(dot(jv,w)),abs(dot(v,vjw)))
        if lines==(:CA,)
            adjoint=_din_quiet(()->objective_gradient!(HybridAdjointObjectiveGradient(),f.problem,f.layout,p,f.context))
            oracle=_din_oracle(f.problem,f.layout,p,f.context)
            # J^T r of the linearization is half the objective gradient (in scaled controls)
            g_lin=2 .*DIN.residual_vjp(lin,lin.residual)
            directional=_din_directional(f.problem,f.layout,p,v,f.context)
            @info "density inversion derivatives, Ca II 8542 ($kind, $name)" adjoint_vs_central_fd=_din_rel(adjoint.gradient,oracle) residual_dot_rel=dot_rel jtr_directional_rel=abs(dot(g_lin,v)-directional)/abs(directional) objective=lin.evaluation.components.total
            @test norm(oracle)>0 && _din_rel(adjoint.gradient,oracle)<1e-5
            @test _din_rel(g_lin,adjoint.gradient)<1e-10
            @test abs(dot(g_lin,v)-directional)<=1e-5*abs(directional)
            @test dot_rel<1e-10
        else
            @info "density inversion residual products, Hα + Ca II 8542 ($kind, $name)" residual_dot_rel=dot_rel
            @test dot_rel<DIN_DOT_TOLERANCE
        end
    end
end

@testset "Density inversion: matrix-free LM, accepted and rejected steps, invariants, restart ($kind, $name)" for (kind,name,opts) in CASES
    f=_din_quiet(()->density_inversion_problem(tab,eos,kind;id="lm-$kind-$name",opts...))
    b=f.backend; a=f.distributed.local_atmosphere; frozen=density_frozen_values(b)
    p0=initial_parameters(f.layout)
    base=_din_quiet(()->evaluate_objective!(f.problem,f.layout,p0,f.context)); start=(T=copy(a.temperature),z=copy(a.z),pgas=copy(a.pgas),
        out=copy(f.workspace.output.data))
    @test isempty(density_invariant_failures(b,a,frozen))
    # a rejected trial (outside the EOS table) and a worse one: J = Inf and a larger J; the invariants hold after each, and
    # the start comes back bitwise (no cumulative correction)
    bad=copy(p0); bad[1]=p0[1]-4990.0; bad[5]=p0[5]-4990.0          # T held at the 10 K bound: below the table
    rejected=_din_quiet(()->evaluate_objective!(f.problem,f.layout,bad,f.context))
    @test !isfinite(rejected.components.total) && equilibrium_rejects_trial(b,rejected.equilibrium)
    worse=_din_quiet(()->evaluate_objective!(f.problem,f.layout,p0.-800.0,f.context))
    @test worse.components.total>base.components.total && isempty(density_invariant_failures(b,a,frozen))
    again=_din_quiet(()->evaluate_objective!(f.problem,f.layout,p0,f.context))
    @test again.components.total==base.components.total && a.z==start.z && a.pgas==start.pgas && f.workspace.output.data==start.out
    @test isempty(density_invariant_failures(b,a,frozen))
    # LM: a high acceptance ratio rejects the first undamped steps; after each iteration (run one at a time through the
    # checkpoint) the invariants hold
    path=joinpath(dir,"lm_$(kind)_$(hash(name)).checkpoint")
    options=LMSolverOptions(linear_solver=:krylov,max_iterations=1,cg_max_iterations=20,curvature_probes=0,initial_damping=1e-6,
        acceptance_ratio=kind===:log10m ? 0.9999 : 0.99,maximum_scaled_step=2.0,checkpoint_path=path,objective_tolerance=0.0,gradient_tolerance=0.0)
    history=Any[]
    one=_din_quiet(()->lm_invert!(f.problem,f.layout,f.context;options))
    append!(history,one.state.history); @test isempty(density_invariant_failures(b,a,frozen))
    for it in 2:3
        r=_din_quiet(()->lm_invert!(f.problem,f.layout,f.context;restart=true,options=DIN._with_options(options;max_iterations=it)))
        @test isempty(density_invariant_failures(b,a,frozen))
        history=r.state.history; one=r
    end
    accepted=count(r->r.accepted,history); rejected_steps=count(r->!r.accepted,history)
    @info "density inversion LM ($kind, $name)" objective_start=base.components.total objective_end=one.state.objective accepted rejected_steps
    @test accepted>=1 && one.state.objective<base.components.total
    # rejected LM steps: the high acceptance ratio rejects early undamped steps with a prescribed nₑ; with the EOS's nₑ
    # they can all pass (the rejected trial above covers the rejection path in every case)
    get(get(opts,:options,(;)),:electron_density,:prescribed)===:eos || @test rejected_steps>=1
    # no cumulative correction: back at the start parameters, the start's fields bitwise
    _din_quiet(()->evaluate_objective!(f.problem,f.layout,p0,f.context))
    @test a.temperature==start.T && a.z==start.z && a.pgas==start.pgas && f.workspace.output.data==start.out
    # restart equivalence: 3 iterations at once equal 2 + a restart, also when the restarted run's backend was prepared with
    # other frozen values (they come back from the checkpoint, they are not recomputed)
    straight_path=joinpath(dir,"straight_$(kind)_$(hash(name)).checkpoint")
    options=DIN._with_options(options;acceptance_ratio=0.75)
    g=_din_quiet(()->density_inversion_problem(tab,eos,kind;id="lm-$kind-$name",opts...))
    straight=_din_quiet(()->lm_invert!(g.problem,g.layout,g.context;options=DIN._with_options(options;max_iterations=3,checkpoint_path=straight_path)))
    two=_din_quiet(()->density_inversion_problem(tab,eos,kind;id="lm-$kind-$name",opts...))
    _din_quiet(()->lm_invert!(two.problem,two.layout,two.context;options=DIN._with_options(options;max_iterations=2,checkpoint_path=straight_path*".2")))
    h=_din_quiet(()->density_inversion_problem(tab,eos,kind;id="lm-$kind-$name",opts...))
    hb=h.backend; kind===:log10m || (hb.vertical.m_top.*=1.25)
    hb.anchor isa TotalPressureAnchor && (hb.anchor.ln_reference+=0.3; hb.anchor.gauge+=500.0)
    hb.anchor isa NativeLevelAnchor && (hb.anchor.z_reference.+=700.0)
    resumed=_din_quiet(()->lm_invert!(h.problem,h.layout,h.context;restart=true,options=DIN._with_options(options;max_iterations=3,checkpoint_path=straight_path*".2")))
    @test isequal(density_frozen_values(hb),density_frozen_values(g.backend))                # restored, not recomputed
    attributes=DIN.density_output_attributes(hb.provenance)                                     # the output metadata says so
    @test occursin("checkpoint",attributes["density_boundary_values_source"])
    hb.anchor isa TotalPressureAnchor && @test attributes["density_ptot_reference_pa"]==exp(g.backend.anchor.ln_reference) &&
        attributes["density_ptot_gauge_m"]==g.backend.anchor.gauge
    @test resumed.state.parameters≈straight.state.parameters rtol=1e-10
    @test resumed.state.objective≈straight.state.objective rtol=1e-10
    @test resumed.state.history[end].accepted==straight.state.history[end].accepted
    @test isempty(density_invariant_failures(hb,h.distributed.local_atmosphere,density_frozen_values(g.backend)))
end

# a density correction: T and q = delta_logrho controls, the density regularization block (zero, vertical, horizontal)
DCASES=[(:log10tau500,"total pressure",(;)),(:log10tau500,"native level, inclined main view, field",
            (anchor=:native_level,view=ViewGeometry(0.7,30.0,:inclined),field=true)),
        (:log10m,"total pressure, field",(field=true,)),(:log10m,"native level",(anchor=:native_level,)),
        (:z_m,"grid, EOS ne",(options=(electron_density=:eos,),))]
_din_p(layout)=(p0=initial_parameters(layout); p0.+[i<=8 ? 40.0*sin(i) : 0.06*cos(1.7i) for i in eachindex(p0)])

@testset "Density inversion, correction: gradient, residual products ($kind, $name)" for (kind,name,opts) in DCASES
    f=_din_quiet(()->density_inversion_problem(tab,eos,kind;lines=(:CA,),density_control=true,id="dinq-$kind-$name",opts...))
    @test [s.variable for s in f.layout.specs]==[:temperature,:delta_logrho]
    p=_din_p(f.layout)
    lin=_din_quiet(()->DIN.coupled_residual_linearization(f.problem,f.layout,p,f.context))
    v=sin.(1:length(p)); w=cos.(1:length(lin.residual))
    jv=DIN.residual_jvp(lin,v); vjw=DIN.residual_vjp(lin,w)
    dot_rel=abs(dot(jv,w)-dot(v,vjw))/max(abs(dot(jv,w)),abs(dot(v,vjw)))
    adjoint=_din_quiet(()->objective_gradient!(HybridAdjointObjectiveGradient(),f.problem,f.layout,p,f.context))
    # h = 1e-4 (0.1 K): steps of 1 K cross cells of the EOS table's nₑ interpolant, whose derivative jumps there
    oracle=_din_oracle(f.problem,f.layout,p,f.context;h=1e-4)
    g_lin=2 .*DIN.residual_vjp(lin,lin.residual)
    directional=_din_directional(f.problem,f.layout,p,v,f.context)
    terms=lin.evaluation.components
    @info "density inversion derivatives with a correction, Ca II 8542 ($kind, $name)" adjoint_vs_central_fd=_din_rel(adjoint.gradient,oracle) q_part=_din_rel(adjoint.gradient[9:16],oracle[9:16]) residual_dot_rel=dot_rel jtr_directional_rel=abs(dot(g_lin,v)-directional)/abs(directional) objective=terms.total
    @test norm(oracle[9:16])>0 && _din_rel(adjoint.gradient,oracle)<1e-5 && _din_rel(adjoint.gradient[9:16],oracle[9:16])<1e-5
    @test _din_rel(g_lin,adjoint.gradient)<1e-10
    @test abs(dot(g_lin,v)-directional)<=1e-5*abs(directional)
    @test dot_rel<1e-10
end

@testset "Density inversion, correction: LM, invariants, no accumulation, restart ($kind, $name)" for (kind,name,opts) in DCASES
    f=_din_quiet(()->density_inversion_problem(tab,eos,kind;density_control=true,id="lmq-$kind-$name",opts...))
    b=f.backend; a=f.distributed.local_atmosphere; frozen=density_frozen_values(b); rho_ref=copy(b.rho_reference)
    p0=initial_parameters(f.layout)
    base=_din_quiet(()->evaluate_objective!(f.problem,f.layout,p0,f.context)); start=(rho=copy(a.rho),z=copy(a.z),pgas=copy(a.pgas))
    @test a.rho==rho_ref && isempty(density_invariant_failures(b,a,frozen))          # q = 0: ρ = ρ_ref exactly
    # the layout check serializes the layout once: the problem's own layout is not serialized per evaluation, an equal copy
    # is checked once and cached, another layout is refused
    @test first(f.problem.checked_layout[])===f.layout
    DIN._layout_signature(f.problem,f.layout); lookup=@allocated DIN._layout_signature(f.problem,f.layout)
    @test lookup<length(DIN._layout_signature(f.layout))                             # the cached signature, not a copy
    # applying the controls: no control-sized allocation (node buffers reused, coordinates not materialized); what
    # remains is the node fields' small bookkeeping (their node vectors), the same for any number of controls
    DIN.apply_control_maps!(f.problem,f.layout,p0); bytes=@allocated DIN.apply_control_maps!(f.problem,f.layout,p0)
    @info "apply_control_maps! bytes per call after warm-up ($kind, $name)" bytes lookup
    @test bytes<=2048
    copy_layout=ControlMapLayout(copy(f.layout.specs)); DIN.apply_control_maps!(f.problem,copy_layout,p0)
    @test first(f.problem.checked_layout[])===copy_layout
    other=ControlMapLayout([f.layout.specs[1],ControlMapSpec(:delta_logrho,NodeField(zeros(2,2,2),DIF_NODES[kind],kind);
        lower=-1.0,upper=1.0,scale=0.2)])
    @test_throws ArgumentError DIN.apply_control_maps!(f.problem,other,p0)
    @test first(f.problem.checked_layout[])===copy_layout
    DIN.apply_control_maps!(f.problem,f.layout,p0)
    # a uniform q: ρ = ρ_ref 10^q everywhere; ρ_ref untouched; back at the start, the start's fields bitwise
    p1=copy(p0); p1[9:16].=0.2
    _din_quiet(()->evaluate_objective!(f.problem,f.layout,p1,f.context))
    @test isapprox(a.rho,rho_ref .* exp10(0.2);rtol=1e-13)
    @test b.rho_reference==rho_ref && isempty(density_invariant_failures(b,a,frozen))
    kind===:log10tau500 && @test all(a.logtau500[k,x,y]===b.axis[k] for k in axes(a.logtau500,1),x in axes(a.logtau500,2),y in axes(a.logtau500,3))
    again=_din_quiet(()->evaluate_objective!(f.problem,f.layout,p0,f.context))
    @test again.components.total==base.components.total && a.rho==start.rho && a.z==start.z && a.pgas==start.pgas
    # the density regularization is part of the objective: zero at q = 0 (no horizontal or vertical structure either)
    @test get(base.components.regularization_terms,:delta_logrho,0.0)==0.0
    pen=_din_quiet(()->evaluate_objective!(f.problem,f.layout,_din_p(f.layout),f.context))
    @test get(pen.components.regularization_terms,:delta_logrho,0.0)>0
    # LM: 3 iterations at once equal 2 + a restart; the invariants hold after each
    path=joinpath(dir,"lmq_$(kind)_$(hash(name)).checkpoint")
    options=LMSolverOptions(linear_solver=:krylov,max_iterations=3,cg_max_iterations=20,curvature_probes=0,initial_damping=1e-3,
        acceptance_ratio=0.5,maximum_scaled_step=2.0,checkpoint_path=path,objective_tolerance=0.0,gradient_tolerance=0.0)
    straight=_din_quiet(()->lm_invert!(f.problem,f.layout,f.context;options))
    @test isempty(density_invariant_failures(b,a,frozen)) && straight.state.objective<base.components.total
    two=_din_quiet(()->density_inversion_problem(tab,eos,kind;density_control=true,id="lmq-$kind-$name",opts...))
    _din_quiet(()->lm_invert!(two.problem,two.layout,two.context;options=DIN._with_options(options;max_iterations=2,checkpoint_path=path*".2")))
    h=_din_quiet(()->density_inversion_problem(tab,eos,kind;density_control=true,id="lmq-$kind-$name",opts...))
    resumed=_din_quiet(()->lm_invert!(h.problem,h.layout,h.context;restart=true,options=DIN._with_options(options;checkpoint_path=path*".2")))
    @info "density inversion LM with a correction ($kind, $name)" objective_start=base.components.total objective_end=straight.state.objective q_nodes=straight.state.parameters[9:16]
    @test resumed.state.parameters≈straight.state.parameters rtol=1e-10
    @test resumed.state.objective≈straight.state.objective rtol=1e-10
end

@testset "Density inversion: two cameras accumulate through the backend" begin
    f=_din_quiet(()->density_inversion_problem(tab,eos,:log10tau500;lines=(:CA,),field=true,id="din-cameras"))
    d=f.distributed; ctx=f.context; a=d.local_atmosphere; wave=DIF_WAVE_CA; nλ=length(wave)
    views=[ViewGeometry(0.8,0.0,:inclined),ViewGeometry(0.9,35.0,:inclined)]
    heights=collect(range(maximum(a.z)-1.0,minimum(a.z)+1.0;length=24))
    base=only(f.model.synthesizer).synthesizer
    synth=DIN.MultiViewSynthesizer(base,d,ctx,views,wave,heights,4.8e4,4.8e4)
    ds=CameraDataset[]
    for (i,v) in enumerate(views)
        camera=CameraMap(d.global_grid.x,d.global_grid.y,4.8e4,4.8e4,v,CameraGeometry(pixel_m=4.8e4))
        push!(ds,CameraDataset("view$i",i,collect((i-1)*nλ+1:i*nλ),Matrix{Float64}(I,nλ,nλ),camera,ones(1,1),1,wave,ones(nλ)))
    end
    nx,ny=size(a.temperature,2),size(a.temperature,3)
    op=CameraObservation(ds,(2nλ,1,nx,ny)); intrinsic=SpectralCube(zeros(2nλ,1,nx,ny),repeat(wave,2),StokesSet(:I))
    out=SpectralCube(zeros(op.packed_shape),collect(Float64,1:op.packed_shape[1]),StokesSet(:I))
    ws=HybridForwardWorkspace(f.workspace.populations,intrinsic,out,ThreadedSynthesisCache(Float64,size(a.temperature,1),nλ))
    model=HybridForwardModel(f.model.populations,NonPRD(),synth,op,f.backend,CapabilityManifest())
    T0=copy(a.temperature); a.temperature.=_dif_truth(T0); _din_quiet(()->forward!(ws,model,d,ctx)); data=copy(out.data)
    weights=zeros(op.packed_shape); for r in op.ranges; weights[r].=1; end
    obs=ObservationCube(SpectralCube(data,out.wavelength_m,out.stokes),max.(abs.(data).*0.01,1e-12),weights)
    a.temperature.=T0
    problem=DistributedInversionProblem(model,ws,d,obs,f.problem.regularization,4.8e4,4.8e4,ctx;control_layout=f.layout,reference_id="din-cameras")
    p=initial_parameters(f.layout).+[40.0,-30.0,20.0,10.0,-15.0,25.0,30.0,-10.0]
    adjoint=_din_quiet(()->objective_gradient!(HybridAdjointObjectiveGradient(),problem,f.layout,p,ctx))
    oracle=_din_oracle(problem,f.layout,p,ctx)
    lin=_din_quiet(()->DIN.coupled_residual_linearization(problem,f.layout,p,ctx))
    v=sin.(1:length(p)); w=cos.(1:length(lin.residual))
    dot_rel=abs(dot(DIN.residual_jvp(lin,v),w)-dot(v,DIN.residual_vjp(lin,w)))/abs(dot(v,DIN.residual_vjp(lin,w)))
    @info "density inversion, two cameras (Ca II 8542)" adjoint_vs_central_fd=_din_rel(adjoint.gradient,oracle) residual_dot_rel=dot_rel
    # the cameras sample the columns linearly on their ray height mesh, which the moving τ-grid heights cross: the
    # differences see those kinks (1.5e-5 at 1-2 K steps), the residual products are exact
    @test norm(oracle)>0 && _din_rel(adjoint.gradient,oracle)<1e-4 && dot_rel<1e-10
end

@testset "Density inversion: bytes per call and persistent memory ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    f=_din_quiet(()->density_inversion_problem(tab,eos,kind;field=kind!==:z_m,id="bytes-$kind"))
    r=density_inversion_bytes(f)
    nz,nx,ny=size(f.distributed.local_atmosphere.temperature)
    per_point=DIN.density_backend_bytes(f.backend)/(nz*nx*ny)
    @info "density inversion bytes per call after warm-up ($kind)" threads=Threads.nthreads() r...
    @info "density backend persistent memory ($kind)" bytes_per_voxel=per_point GiB_for_252x252x452=per_point*252*252*452/2^30
    if Threads.nthreads()==1
        @test r.reconstruction_kernel==0 && r.equilibrium_jvp==0 && r.equilibrium_vjp==0
    else
        @test r.reconstruction_kernel<=3*16_384 && r.equilibrium_jvp<=2*16_384 && r.equilibrium_vjp<=16_384
    end
    @test per_point<=200
end
end
else
    @info "HSEMHS EOS table not found; skipping the density inversion tests" DIN_TABLE
end
