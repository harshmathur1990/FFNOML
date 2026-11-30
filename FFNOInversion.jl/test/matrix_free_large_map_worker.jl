# Opt-in CPU storage/scaling check. Manufactured populations and equilibrium; no claim about solar accuracy.
using FFNOInversion
ENV["FFNO_ANALYTIC_FIXTURES_ONLY"]="1";ENV["FFNO_MF_FIXTURES_ONLY"]="1"
include("matrix_free_lm.jl")
F=FFNOInversion
nx=parse(Int,get(ENV,"LM_LARGE_NX","252"));ny=nx;nz=95;nodes=collect(range(-8.,1.5;length=10))
context=initialize_parallel(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
axis=collect(range(-8.,1.5;length=nz));shape=(nz,nx,ny)
grid=Grid3D(axis,40e3 .*collect(0:nx-1),40e3 .*collect(0:ny-1))
atmosphere=Atmosphere3D(grid,fill(5000.,shape),zeros(shape),zeros(shape),zeros(shape),fill(1000.,shape))
distributed=distribute_atmosphere(Float64,atmosphere,context)
wave=collect(range(656.27e-9,656.29e-9;length=3))
workspace=HybridForwardWorkspace(Float64,distributed,wave,StokesSet(:I),1)
model=HybridForwardModel(RootDistributedPopulationModel(CoupledAnalyticPopulation(),1),NonPRD(),
    MockIntensitySynthesizer(),IdentityObservation(),AnalyticFixtureEquilibrium(),CapabilityManifest())
truth=forward!(workspace,model,distributed,context)
observation=ObservationCube(SpectralCube(copy(workspace.output.data),wave,StokesSet(:I)),
    ones(size(workspace.output.data)),ones(size(workspace.output.data)))
specs=ControlMapSpec{Float64}[]
for variable in (:temperature,:vx,:vy,:vz,:vturb)
    value=variable===:temperature ? 4900. : variable===:vturb ? 1000. : 0.
    lower=variable===:temperature ? 2500. : variable===:vturb ? 0. : -30000.
    upper=variable===:temperature ? 150000. : variable===:vturb ? 20000. : 30000.
    push!(specs,ControlMapSpec(variable,NodeField(fill(value,10,nx,ny),nodes);lower,upper,scale=1000.))
end
layout=ControlMapLayout(specs)
regularization=RegularizationSpec(VerticalRegularizationSpec(ntuple(_->0,7),0.,ntuple(_->1.,7)),Dict{Symbol,Float64}(),Dict{Symbol,Float64}(),1)
problem=DistributedInversionProblem(model,workspace,distributed,observation,regularization,40e3,40e3,context)
initial=evaluate_objective!(problem,layout,initial_parameters(layout),context).components.total
result=lm_invert!(problem,layout,context;options=LMSolverOptions(linear_solver=:krylov,max_iterations=1,
    initial_damping=1e-6,curvature_probes=0,cg_max_iterations=3,cg_relative_tolerance=0.1,
    gradient_tolerance=1e-12,objective_tolerance=0.0))
result.state.objective<initial || error("large manufactured map did not improve")
println("MATRIX_FREE_LARGE_MAP_OK nx=$nx ny=$ny controls=$(layout.parameter_count) initial=$initial final=$(result.state.objective) jvps=$(result.state.jvp_evaluations) adjoints=$(result.state.adjoint_evaluations)")
