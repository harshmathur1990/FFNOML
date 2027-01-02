# Inversion problems with the prescribed-density backend (density_inversion.jl and mpi_density_inversion_worker.jl): an
# atmosphere of density_backend_atmospheres.jl on a native axis, the backend prepared from it, the population mesh with a
# smooth CPU stand-in of the FFNO (exact JVP and VJP, heights included) for H and Ca, and Muspel's Hα and Ca II 8542 with
# the EOS continuum, as build_synthesis_setup builds them. Temperature node corrections on a 2 x 2 control grid.
using Test, FFNOInversion, LinearAlgebra
import Muspel
import WittBifrostEOS
isdefined(Main,:SmoothMeshTestPopulations) || include(joinpath(@__DIR__,"population_mesh_fixtures.jl"))
isdefined(Main,:density_test_atmosphere) || include(joinpath(@__DIR__,"density_backend_atmospheres.jl"))

# its JVP and VJP are exact (population_mesh_fixtures.jl), as the FFNO's analytic passes
FFNOInversion.supports_analytic_derivatives(::SmoothMeshTestPopulations)=true

const DIF_ATOMS=joinpath(@__DIR__,"..","..","inputs","atoms")
# the fixed mesh with cubic interpolation, as an inversion configures it (linear interpolation kinks where a moving
# column level crosses a mesh point)
const DIF_MESH=PopulationMeshConfig(bottom_m=-1e6,top_m=3e6,uniform_top_m=2e6,spacing_m=2e4,stretch=1.05,max_spacing_m=1e5,
    interpolation=:cubic)
# six levels each: populations near 10¹³ (H) and 10¹⁰ m⁻³ (Ca) through log10 nₑ/20, falling with the level, so the lines
# absorb; the height term makes the populations follow z (the mesh's height derivative is exercised)
const DIF_A_H=[[1.5 0.1 -0.1 0.2 37.0-2l 0.6] for l in 1:6]
const DIF_A_CA=[[1.0 0.05 0.1 -0.1 30.0-1.5l 0.8] for l in 1:6]
const DIF_WAVE_H=collect(range(656.20e-9,656.36e-9;length=9))
const DIF_WAVE_CA=collect(range(854.13e-9,854.29e-9;length=9))
const DIF_NODES=Dict(:log10tau500=>[-4.0,0.5],:log10m=>[-3.0,1.0],:z_m=>[1.0e6,0.0])

"""The truth of the synthetic observations: the start's T times 1.04 ± 0.02 (smooth in depth and across the map); (x0, y0)
the tile's offset in the global map, so that every decomposition observes the same truth."""
_dif_truth(T,x0=0,y0=0)=T.*[1.04+0.02sin(0.15k+0.9(x+x0)-0.6(y+y0)) for k in axes(T,1),x in axes(T,2),y in axes(T,3)]

"""
    density_inversion_problem(tab, eos, kind; context, view, field, nx, ny, lines, anchor, populations, id) -> NamedTuple

Collective. `tab` the LTE EOS table, `eos` the WittmannEOS of the synthesis (and of the backend's hydrogen); `kind` the
native axis; `view` the main view (on log τ and log m an inclined one makes the columns its rays, `[atmosphere]
columns = "main"`: the mesh model moves them to vertical columns); `lines` (:H, :CA) or (:H,); `populations` :smooth (the
CPU stand-in on every rank's mesh columns) or a `(root_model, features)` pair (a service on rank 0); `density_control`: a
density correction too (q = delta_logrho at 2 x 2 x 2 nodes, zero at the start, with its regularization block). Returns the problem
(corrections of T at 2 x 2 x 2 nodes, observations of `_dif_truth`), its layout, backend, model, workspace, distributed
atmosphere and the observation's data.
"""
function density_inversion_problem(tab,eos,kind;context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads())),
        view=ViewGeometry(),field=false,nx=4,ny=3,lines=(:H,:CA),anchor=:default,populations=:smooth,id="density-$kind",
        options=(;),density_control=false)
    root=isroot(context)
    atmosphere=root ? density_test_atmosphere(tab,kind;nx,ny,view,field) : nothing
    root && (atmosphere.vturb.=1.5e3; atmosphere.vz.=[300sin(0.2k+x-y) for k in axes(atmosphere.vz,1),x in 1:nx,y in 1:ny])
    root && get(options,:electron_density,:prescribed)===:eos && (atmosphere.ne=nothing)      # nₑ from the EOS
    # a density correction: q (the control) zero at the start; ρ = ρ_ref 10^q in the backend
    density_control && (options=merge(options,(correction=:delta_logrho,)))
    root && density_control && (atmosphere.delta_logrho=zeros(size(atmosphere.temperature)))
    d=distribute_atmosphere(Float64,atmosphere,context)
    backend=prepare_density_equilibrium(DensityBackendOptions(;eos_table=tab,anchor,options...),d,context;synthesis_eos=eos)
    a=d.local_atmosphere
    levels=Dict(s=>6 for s in lines)
    wave=vcat((s===:H ? DIF_WAVE_H : DIF_WAVE_CA for s in lines)...)
    ws=HybridForwardWorkspace(Float64,d,wave,StokesSet(:I),levels)
    mesh_options=(config=DIF_MESH,eos_table_file="",eos_model="lte",gravity=274.0,native_z=kind===:z_m,slant=slant(view),
        dx=4.8e4,dy=4.8e4)
    pmodels=Dict{Symbol,Any}()
    for s in lines
        if populations===:smooth
            A=reduce(vcat,s===:H ? DIF_A_H : DIF_A_CA); B=s===:H ? fill(0.3,6) : fill(-0.2,6)
            mesh=FFNOInversion.wrap_population_mesh(SmoothMeshTestPopulations(A,B),mesh_options,tab;log=false)
            features=root ? mesh : FFNOInversion.wrap_population_mesh(FFNOInversion.MeshFeaturesOnly(),mesh_options,tab;log=false)
            pmodels[s]=RootDistributedPopulationModel(root ? mesh : nothing,6,features)
        else
            pmodels[s]=populations(s,mesh_options)
        end
    end
    pops=CompositeDistributedPopulationModel(Dict(pmodels...))
    # the Muspel setups of build_synthesis_setup: the EOS continuum at each region's centre, the FFNO line on its populations
    predict_distributed_populations!(ws.populations,pops,d,context)
    state=FFNOInversion.WittmannKuruczState(eos)
    setups=map(lines) do s
        w=s===:H ? DIF_WAVE_H : DIF_WAVE_CA
        file,index,lower,upper=s===:H ? ("atom.h6_tiago2.yaml",5,2,3) : ("atom.ca2.yaml",5,3,5)
        line=build_muspel_line_model(a,joinpath(DIF_ATOMS,file),index,lower,upper;neutral_hydrogen=state,population_limit=1.09)
        FFNOInversion.RegionSynthesisSetup(w,w,MixedIntensitySynthesizer(OpacityContributor[
            OpacityContributor(build_muspel_continuum_model(w[(length(w)+1)÷2]*1e9;eos=state)),OpacityContributor(line,ws.populations[s])]))
    end
    model=HybridForwardModel(pops,NonPRD(),collect(setups),IdentityObservation(),backend,CapabilityManifest())
    # observations of the truth, then the start back
    T0=copy(a.temperature); a.temperature.=_dif_truth(T0,first(d.tile.xrange)-1,first(d.tile.yrange)-1)
    @test reconstruct_equilibrium!(backend,d,context).valid
    data=copy(forward!(ws,model,d,context).spectrum.data)
    a.temperature.=T0; @test reconstruct_equilibrium!(backend,d,context).valid
    observation=ObservationCube(SpectralCube(data,wave,StokesSet(:I)),fill(1e-2*FFNOInversion.allreduce_max(maximum(abs,data),context),size(data)),
        ones(size(data)))
    nodes=NodeField(fill(5000.0,2,2,2),DIF_NODES[kind],kind)
    layout=density_control ? ControlMapLayout([ControlMapSpec(:temperature,nodes;lower=10.0,upper=3.0e4,scale=1000.0),
            ControlMapSpec(:delta_logrho,NodeField(zeros(2,2,2),DIF_NODES[kind],kind);lower=-1.0,upper=1.0,scale=0.1)]) :
        ControlMapLayout(ControlMapSpec(:temperature,nodes;lower=10.0,upper=3.0e4,scale=1000.0))
    regularization=RegularizationSpec(vertical=VerticalRegularizationSpec((1,0,0,0,0,0,1),1e-5,ntuple(_->1.0,7);
            length_scale_m=kind===:z_m ? 1e5 : nothing),
        horizontal=density_control ? Dict(:temperature=>1e-6,:delta_logrho=>1e-5) : Dict(:temperature=>1e-6),
        scales=Dict(:temperature=>1000.0,:pgas_boundary=>1.0),horizontal_order=1,
        density_zero=density_control ? 1e-2 : 0.0,density_vertical=density_control ? 1e-4 : 0.0)
    problem=DistributedInversionProblem(model,ws,d,observation,regularization,4.8e4,4.8e4,context;control_layout=layout,reference_id=id)
    (;problem,layout,backend,model,workspace=ws,distributed=d,context,data)
end

"""The coordinate invariants of the backend's last valid reconstruction against its references (returns a list of the
broken ones, empty when all hold): ρ bitwise the prescribed one, nₑ the prescribed one or the EOS's of that state; log τ bitwise the axis (τ mode); z bitwise the grid
(z mode); m₁ (τ, z) and the anchor's frozen values bitwise `frozen`."""
function density_invariant_failures(b,a,frozen)
    broken=String[]
    a.rho==(isempty(b.correction) ? b.rho_reference : b.correction) || push!(broken,"rho")
    a.ne==(isempty(b.electron) ? b.ne_reference : b.electron.ne) || push!(broken,"ne")
    b.mode===:log10tau500 && (all(a.logtau500[k,x,y]===b.axis[k] for k in axes(a.logtau500,1),x in axes(a.logtau500,2),y in axes(a.logtau500,3)) ||
        push!(broken,"logtau500 axis"))
    b.mode===:z_m && (all(a.z[k,x,y]===b.axis[k] for k in axes(a.z,1),x in axes(a.z,2),y in axes(a.z,3)) || push!(broken,"z grid"))
    isequal(density_frozen_values(b),frozen) || push!(broken,"frozen boundary values")
    broken
end
"""The backend's frozen values: m₁ and the anchor's P_ref, gauge, level and reference heights."""
density_frozen_values(b)=(m1=copy(b.vertical.m_top),
    ln=b.anchor isa TotalPressureAnchor ? b.anchor.ln_reference : NaN,gauge=b.anchor isa TotalPressureAnchor ? b.anchor.gauge : NaN,
    value=b.anchor isa NativeLevelAnchor ? b.anchor.value : NaN,
    zref=b.anchor isa Union{NativeLevelAnchor,TopAnchor} ? copy(b.anchor.z_reference) : nothing)
