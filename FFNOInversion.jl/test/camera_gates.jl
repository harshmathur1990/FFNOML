using Test, LinearAlgebra, Random, FFNOInversion
# The validation gates of docs/views.md that camera_observations.jl does not cover:
# independent quadrature of the instrument responses, the Airy kernel, analytic ray sampling, the line-of-sight velocity
# on rays, a steep view, masks and padding, duplicate datasets and the HDF5 products of a TOML-driven run.
const CG=FFNOInversion

# independent quadrature: a dense trapezoidal rule of the analytic transmission times the analytic spectrum
function _independent_response(transmission,spectrum,a,b;n=200_001)
    λ=collect(range(a,b;length=n));w=fill(step(range(a,b;length=n)),n);w[1]/=2;w[end]/=2
    t=transmission.(λ);sum(w.*t.*spectrum.(λ))/sum(w.*t)
end

@testset "Instrument spectral responses against independent quadrature" begin
    spectrum(λ)=1+0.3sin(2pi*(λ-6562e-10)/0.37e-10)+0.1((λ-6562e-10)/1e-10)^2
    for intrinsic in (collect(range(6560e-10,6564e-10;length=2001)),          # uniform
                      sort(vcat(range(6560e-10,6562e-10;length=1201),range(6562.002e-10,6564e-10;length=901))))   # nonuniform
        measured=[6561.2e-10,6561.95e-10,6562.4e-10,6563.1e-10]                # nonuniform measured samples
        fwhm=0.07e-10;R=spectral_response(intrinsic,measured;type=:gaussian,fwhm_m=fwhm)
        for (i,m) in enumerate(measured)
            reference=_independent_response(λ->exp(-4log(2)*((λ-m)/fwhm)^2),spectrum,first(intrinsic),last(intrinsic))
            # the trapezoidal error of a 2 mÅ grid across a 70 mÅ FWHM (second order: see the convergence check below)
            @test (R*spectrum.(intrinsic))[i]≈reference rtol=1e-5
        end
        # an asymmetric tabulated filter (as HMI's): the rows are the tabulated values with trapezoidal weights
        asym(λ,m)=max(0.0,1-abs(λ-m)/0.2e-10)*(1+5e9*(λ-m))
        table=[asym(λ,m) for m in measured,λ in intrinsic]
        R=spectral_response(intrinsic,measured;type=:filters,transmission=table)
        for (i,m) in enumerate(measured)
            @test (R*spectrum.(intrinsic))[i]≈_independent_response(λ->asym(λ,m),spectrum,first(intrinsic),last(intrinsic)) rtol=1e-5
        end
    end
    # the response is at least second-order quadrature: halving the intrinsic step divides the error by 4 or more
    m=6562.13e-10;fwhm=0.07e-10;g(λ)=exp(-4log(2)*((λ-m)/fwhm)^2)
    reference=_independent_response(g,spectrum,6560e-10,6564e-10;n=400_001)
    quadrature_error(n)=begin grid=collect(range(6560e-10,6564e-10;length=n))
        abs(only(spectral_response(grid,[m];type=:gaussian,fwhm_m=fwhm)*spectrum.(grid))-reference) end
    @test quadrature_error(501)/quadrature_error(1001)>3.5
    # measured samples outside the synthesized window are refused for linear sampling
    @test_throws ArgumentError spectral_response([1.,2.].*1e-7,[3.0e-7])
end

@testset "Airy kernel against 2 J1(x)/x" begin
    λ=6e-7;aperture=1.0;distance=1.5e11
    pixel=2λ*distance/(pi*aperture)                            # one pixel off axis is x = 2
    kernel=CG.camera_psf(Dict("psf"=>"airy","wavelength_m"=>λ,"aperture_m"=>aperture,"observer_distance_m"=>distance,
        "airy_radius_lambdad"=>3.0),pixel)
    c=(size(kernel,1)+1)÷2
    J1_2=0.5767248077568734                                     # J1(2)
    @test kernel[c+1,c]/kernel[c,c]≈(2J1_2/2)^2 rtol=1e-9
    @test kernel[c,c+1]==kernel[c+1,c] && kernel[c-1,c]==kernel[c+1,c]
    @test sum(kernel)≈1
end

@testset "Ray sampling: exact for linear fields, identity for vertical rays on the native mesh" begin
    rng=MersenneTwister(5);nz,nx,ny=6,8,7;dx=dy=50e3
    z0=collect(range(1.0e6,0.0;length=nz));heights=repeat(reshape(z0,:,1,1),1,nx,ny)
    heights.+=reshape(2e3 .*randn(rng,nx*ny),1,nx,ny)          # every column moved by the equilibrium
    grid=Grid3D(VerticalAxis(:log10tau500,collect(range(-6.0,1.0;length=nz))),collect(0:nx-1).*dx,collect(0:ny-1).*dy)
    shape=(nz,nx,ny);a=Atmosphere3D(grid,fill(5000.0,shape),zeros(shape),zeros(shape),zeros(shape),zeros(shape);z=heights)
    # linear in z: exact at every target height inside the columns, for any view
    zaxis=collect(range(8.5e5,1.5e5;length=5));f=3.0 .+2e-6 .*heights
    for view in (ViewGeometry(0.8,30.0,:inclined),ViewGeometry(0.3,200.0,:inclined))
        plan=CG.RaySamplingPlan(a,zaxis,view,dx,dy)
        @test CG._ray_field(plan,f)≈repeat(3.0 .+2e-6 .*zaxis,1,nx,ny) rtol=1e-12
        @test CG._ray_field(plan,exp.(f);logarithmic=true)≈repeat(exp.(3.0 .+2e-6 .*zaxis),1,nx,ny) rtol=1e-12
    end
    # linear in x along x-tilted rays, away from the periodic seam: the ray moves t_x z across columns
    flat=Atmosphere3D(grid,fill(5000.0,shape),zeros(shape),zeros(shape),zeros(shape),zeros(shape);z=repeat(reshape(z0,:,1,1),1,nx,ny))
    view=ViewGeometry(0.9,0.0,:inclined);tx=CG.slant(view)[1];za=[3e5,1e5,0.0]
    plan=CG.RaySamplingPlan(flat,za,view,dx,dy)
    g=repeat(reshape(collect(0:nx-1).*dx,1,nx,1),nz,1,ny)       # g = x
    sampled=CG._ray_field(plan,g)
    for (k,z) in enumerate(za),i in 1:3                          # rays that stay inside one period
        @test sampled[k,i,1]≈(i-1)*dx+tx*z rtol=1e-12
    end
    # vertical view on the native mesh of identical columns: the identity
    vertical=CG.RaySamplingPlan(flat,z0,ViewGeometry(),dx,dy);h=randn(rng,shape)
    @test CG._ray_field(vertical,h)==h
end

@testset "Rays carry the line-of-sight velocity n·v" begin
    nz,nx,ny=4,3,3;dx=dy=40e3;shape=(nz,nx,ny);z0=[3e5,2e5,1e5,0.0]
    grid=Grid3D(VerticalAxis(:log10tau500,[-4.,-3.,-2.,-1.]),collect(0:nx-1).*dx,collect(0:ny-1).*dy)
    vx,vy,vz=1200.0,-700.0,2500.0
    a=Atmosphere3D(grid,fill(5000.0,shape),fill(vx,shape),fill(vy,shape),fill(vz,shape),fill(1e3,shape);
        pgas=fill(1e4,shape),rho=fill(1e-4,shape),ne=fill(1e19,shape),z=repeat(reshape(z0,:,1,1),1,nx,ny))
    for view in (ViewGeometry(0.7,15.0,:inclined),ViewGeometry(0.3,250.0,:inclined))
        plan=CG.RaySamplingPlan(a,z0,view,dx,dy);ray=CG._ray_atmosphere(a,plan,z0,view)
        n=view_direction(view)
        # positive n·v moves toward the observer and is a blue shift (view_angle.jl tests the line models)
        @test all(los_velocity(ray,k,i,j)≈n[1]*vx+n[2]*vy+n[3]*vz for k in 1:nz,i in 1:nx,j in 1:ny)
        @test ray.grid.view==view
    end
end

# The objective-gradient and product checks of camera_observations.jl at a steep view (μ = 0.3) and at two views.
if !isdefined(Main,:camera_solver_fixture)
    include("camera_observations.jl")
end
# `fitted`: the views with a dataset; the others are synthesized and skipped by the derivatives
function steep_camera_fixture(views;fitted=eachindex(views))
    f=analytic_lm_fixture();base=f.problem;dist=base.distributed;grid=dist.global_grid;context=f.context
    wave=base.workspace.intrinsic.wavelength_m;n=length(wave)
    synth=CG.MultiViewSynthesizer(base.model.synthesizer,dist,context,views,wave,[180e3,120e3,60e3,0.],40e3,40e3;
        active=[i in fitted for i in eachindex(views)])
    nx,ny=size(dist.local_atmosphere.temperature)[2:3]
    datasets=[CameraDataset("c$i",i,collect((i-1)*n+1:i*n),[.2 .6 .2;.5 .3 .2],
        CameraMap(grid.x,grid.y,40e3,40e3,v,CameraGeometry(pixel_m=40e3)),ones(1,1),1,wave[1:2],ones(n)) for (i,v) in enumerate(views) if i in fitted]
    op=CameraObservation(datasets,(length(views)*n,1,length(grid.x),length(grid.y)))
    ws=HybridForwardWorkspace(base.workspace.populations,SpectralCube(zeros(length(views)*n,1,nx,ny),repeat(wave,length(views)),StokesSet(:I)),
        SpectralCube(zeros(op.packed_shape[1],1,nx,ny),collect(Float64,1:op.packed_shape[1]),StokesSet(:I)),base.workspace.synthesis_cache)
    model=HybridForwardModel(base.model.populations,NonPRD(),synth,op,base.model.equilibrium,CapabilityManifest())
    forward!(ws,model,dist,context)
    weights=zeros(op.packed_shape);for r in op.ranges;weights[r].=1;end
    obs=ObservationCube(SpectralCube(1.01 .*ws.output.data,ws.output.wavelength_m,ws.output.stokes),ones(size(ws.output.data)),weights)
    (;problem=DistributedInversionProblem(model,ws,dist,obs,base.regularization,40e3,40e3,context),layout=f.layout,context,op)
end

@testset "Camera residual Jacobian at μ = 0.3, 0.7 and 0.9, with the normal view fitted or not" begin
    for (views,fitted) in (([ViewGeometry(0.3,20.0,:inclined)],[1]),([ViewGeometry(0.9,0.0,:inclined),ViewGeometry(0.7,110.0,:inclined)],[1,2]),
            ([ViewGeometry(),ViewGeometry(0.7,110.0,:inclined)],[1,2]),([ViewGeometry(),ViewGeometry(0.7,110.0,:inclined)],[1]),
            ([ViewGeometry(),ViewGeometry(0.7,110.0,:inclined)],[2]))
        f=steep_camera_fixture(views;fitted);p=initial_parameters(f.layout);rng=MersenneTwister(77)
        linear=CG.coupled_residual_linearization(f.problem,f.layout,p,f.context)
        v=randn(rng,length(p));w=randn(rng,length(linear.residual))
        @test dot(CG.residual_jvp(linear,v),w)≈dot(v,CG.residual_vjp(linear,w)) rtol=1e-10 atol=1e-11
        x=scaled_parameters(f.layout,p);h=1e-5
        ep=evaluate_objective!(f.problem,f.layout,CG._physical_from_scaled(f.layout,x.+h.*v),f.context)
        em=evaluate_objective!(f.problem,f.layout,CG._physical_from_scaled(f.layout,x.-h.*v),f.context)
        lin=CG.coupled_residual_linearization(f.problem,f.layout,p,f.context)
        @test dot(2CG.residual_vjp(lin,lin.residual),v)≈(ep.components.total-em.components.total)/(2h) rtol=1e-6 atol=1e-9
    end
end

@testset "The observation file fits the normal view; output-only views change nothing" begin
    f=analytic_lm_fixture();base=f.problem;dist=base.distributed;context=f.context;p=initial_parameters(f.layout)
    wave=base.workspace.intrinsic.wavelength_m;n=length(wave);nx,ny=size(dist.local_atmosphere.temperature)[2:3]
    reference=evaluate_objective!(base,f.layout,p,context).components
    grad=objective_gradient!(HybridAdjointObjectiveGradient(),base,f.layout,p,context).gradient
    views=[ViewGeometry(),ViewGeometry(0.6,30.0,:inclined)]
    synth=CG.MultiViewSynthesizer(base.model.synthesizer,dist,context,views,wave,[180e3,120e3,60e3,0.],40e3,40e3;active=[true,false])
    obs=CG.PrimaryViewObservation(base.model.observation,n,SpectralCube(zeros(n,1,nx,ny),wave,StokesSet(:I)),zeros(n,1,nx,ny))
    ws=HybridForwardWorkspace(base.workspace.populations,SpectralCube(zeros(2n,1,nx,ny),repeat(wave,2),StokesSet(:I)),
        SpectralCube(zeros(n,1,nx,ny),wave,StokesSet(:I)),base.workspace.synthesis_cache)
    model=HybridForwardModel(base.model.populations,NonPRD(),synth,obs,base.model.equilibrium,CapabilityManifest())
    problem=DistributedInversionProblem(model,ws,dist,base.observation,base.regularization,40e3,40e3,context)
    @test evaluate_objective!(problem,f.layout,p,context).components.total==reference.total
    @test any(!iszero,ws.intrinsic.data[n+1:end,:,:,:])                   # the inclined view is synthesized
    @test objective_gradient!(HybridAdjointObjectiveGradient(),problem,f.layout,p,context).gradient≈grad rtol=1e-13
end

@testset "Masks and padding contribute exactly zero; duplicate datasets weigh predictably" begin
    f=steep_camera_fixture([ViewGeometry(0.8,45.0,:inclined)]);p=initial_parameters(f.layout)
    base=evaluate_objective!(f.problem,f.layout,p,f.context).components.data
    obs=f.problem.observation;weights=obs.inversion_weights
    # changing the data where the weight is zero (padding of the packed layout) changes nothing
    padding=findall(iszero,weights)
    @test !isempty(padding)
    obs.spectrum.data[padding].=1e30
    @test evaluate_objective!(f.problem,f.layout,p,f.context).components.data==base
    # a dataset given twice at half weight: the same weighted sum over twice the active samples, so half the data term
    g=steep_camera_fixture([ViewGeometry(0.8,45.0,:inclined),ViewGeometry(0.8,45.0,:inclined)])
    w2=g.problem.observation.inversion_weights;w2[w2.>0].=sqrt(0.5)   # the active count (nonzero weights) is unchanged
    @test evaluate_objective!(g.problem,g.layout,p,g.context).components.data≈base/2 rtol=1e-12
end

# A TOML-driven forward run writes each dataset's camera images; an inversion reads them back as observations (julia
# storage order) at the same atmosphere, so its data term must vanish: the file contract, shapes, orientation and
# wavelengths round trip. A legacy configuration with [outputs.camera] at μ = 1 and pixel = dx writes the footprint image.
isdefined(Main,:fake_fsdp_population_backend) || include("fake_fsdp_backend.jl")
if !isdefined(Main,:ForbiddenForwardGradient)
    struct ForbiddenForwardGradient <: AbstractObjectiveGradient end
    FFNOInversion.objective_gradient!(::ForbiddenForwardGradient,args...)=error("forward run attempted a gradient")
end
begin
@testset "Camera datasets through TOML: forward products, read back as observations" begin
    F=FFNOInversion;context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
    nx,ny=14,12;grid=Grid3D([-5.0,-3.0,-1.0],collect(0:nx-1).*40e3,collect(0:ny-1).*40e3);shape=(3,nx,ny)
    temperature=repeat(reshape(4500.0 .+100.0 .*(1:nx).+37.0 .*(1:ny)',1,nx,ny),3,1,1)   # constant in depth, so value nodes reproduce it
    atmosphere()=Atmosphere3D(grid,copy(temperature),zeros(shape),zeros(shape),zeros(shape),zeros(shape))
    factory(server)=InversionModelFactory(1,(cfg,dist,ws,ctx)->begin
        backend,task=fake_fsdp_population_backend(value=1.0f0,temperature_scaled=true);server[]=task
        HybridForwardModel(backend,NonPRD(),MockIntensitySynthesizer(),IdentityObservation(),AnalyticFixtureEquilibrium(),CapabilityManifest())
    end)
    mktempdir() do directory
        document=F.TOML.parsefile(joinpath(@__DIR__,"configs","example_intensity_nonprd.toml"))
        foreach(k->delete!(document,k),("regions","view"))
        document["observation"]=Dict("stokes"=>["I"])
        document["grid"]=Dict("dx_m"=>40e3,"dy_m"=>40e3)
        document["lines"]=[Dict("name"=>"mock","start_angstrom"=>6562.6,"step_angstrom"=>0.05,"count"=>9,"normalization"=>1.0,
            "sources"=>[Dict("mode"=>"ffno")])]
        document["views"]=[Dict("name"=>"earth","mu"=>0.8,"azimuth_deg"=>30.0),Dict("name"=>"orbiter","mu"=>0.6,"azimuth_deg"=>200.0)]
        document["camera_rays"]=Dict("z_m"=>[180e3,100e3,20e3])
        datasets=[Dict{String,Any}("name"=>"a","view"=>"earth","lines"=>["mock"],"weight"=>1.0,
                "spectral_response"=>Dict("type"=>"gaussian","fwhm_angstrom"=>0.12),"spatial"=>Dict("pixel_m"=>40e3)),
            Dict{String,Any}("name"=>"b","view"=>"orbiter","lines"=>["mock"],"weight"=>0.5,
                "spectral_response"=>Dict("type"=>"sst_fpi"),
                "spatial"=>Dict("pixel_m"=>60e3,"roll_deg"=>25.0,"flip"=>"x","psf"=>"gaussian","fwhm_m"=>30e3,"integration_subpixels"=>2))]
        document["regularization"]=Dict("vertical"=>Dict("types"=>zeros(Int,7),"regularize"=>0.0))
        document["parallel"]=Dict("enabled"=>false,"threads_per_rank"=>Threads.nthreads())
        write_config(name,doc)=(path=joinpath(directory,name);open(io->F.TOML.print(io,doc),path,"w");path)

        # sst_fpi through the TOML: the profile is made for the line's own grid
        sst=deepcopy(document);sst["mode"]="forward";sst["outputs"]=Dict("synthesis_file"=>joinpath(directory,"sst","synthesis.h5"),
            "atmosphere_file"=>joinpath(directory,"sst","atmosphere.h5"))
        sst["datasets"]=[merge(datasets[1],Dict("wavelength_angstrom"=>[6562.75,6562.8],"spectral_response"=>Dict("type"=>"sst_fpi")))]
        sst_config=FFNOInversion.load_expanded_config(write_config("sst.toml",sst));sst_wave=sst_config.synthesis.wavelength_m
        chosen=F._sst_response(only(sst_config.multi_camera.datasets),sst_wave)
        @test only(F._build_camera_operator(sst_config,grid).datasets).response≈spectral_response(sst_wave,
            [6562.75e-10,6562.8e-10];type=:fpi,profile=chosen.profile,prefilter=chosen.prefilter)
        @test chosen.instrument===:crisp && chosen.prefilter[1]≈6563.1e-10

        # forward: measured wavelengths given in the datasets, detector extent automatic
        forward=deepcopy(document);forward["mode"]="forward"
        forward["datasets"]=[merge(d,Dict("wavelength_angstrom"=>[6562.71,6562.83,6562.9])) for d in datasets]
        forward["outputs"]=Dict("synthesis_file"=>joinpath(directory,"forward","synthesis.h5"),
            "atmosphere_file"=>joinpath(directory,"forward","atmosphere.h5"))
        config=FFNOInversion.load_expanded_config(write_config("forward.toml",forward))
        @test config.multi_camera!==nothing && length(config.multi_camera.datasets)==2
        # Fine detector sampling must warn at operator construction, then use the
        # same conservative map and its exact transpose without refining the cube.
        fine=deepcopy(forward)
        fine["datasets"]=fine["datasets"][1:1]
        fine["datasets"][1]["spatial"]["pixel_m"]=20e3
        fine_config=FFNOInversion.load_expanded_config(write_config("fine.toml",fine))
        fine_operator=@test_logs (:warn,r"Camera pixels are finer") F._build_camera_operator(fine_config,grid)
        @test only(fine_operator.datasets).camera.geometry.pixel_m==20e3
        server=Ref{Any}()
        result=run_inversion!(config,F.InversionInputBundle(atmosphere(),nothing),factory(server),context)
        wait(server[]);write_inversion_outputs(config,result)
        images=Dict{String,Array{Float64,5}}();my=mx=0
        F.HDF5.h5open(config.outputs.atmosphere_file,"r") do file
            # the datasets see only the inclined views: the normal view is computed but not written
            @test !haskey(file,"temperature") && size(read(file["views"]["earth"]["temperature"]))==(1,3,ny,nx)
        end
        F.HDF5.h5open(config.outputs.synthesis_file,"r+") do file
            @test !haskey(file,"intensity") && haskey(file["views"],"orbiter")
            for d in datasets
                g=file["datasets"][d["name"]];image=read(g["intensity"]);images[d["name"]]=image
                @test size(image,1)==1 && size(image,2)==1 && size(image,3)==3 && all(isfinite,image) && all(>(0),image)
                @test read(F.HDF5.attributes(g)["view"])==d["view"]
                @test read(F.HDF5.attributes(g)["pixel_m"])≈d["spatial"]["pixel_m"]
                @test read(g["wavelength_m"])≈[6562.71,6562.83,6562.9].*1e-10
                @test length(read(g["x_m"]))==size(image,5) && length(read(g["y_m"]))==size(image,4)
                @test size(read(g["coverage"]))==size(image)[4:5]
                g["sigma"]=0.01 .*image
            end
            # dataset b observed 2 % brighter than the model: every active residual is -2 sigma
            file["datasets"]["b"]["intensity_bright"]=1.02 .*images["b"]
            # a masked, invalid sample in dataset a
            my,mx=size(images["a"],4)÷2,size(images["a"],5)÷2           # a sample in the middle of dataset a
            masked=copy(images["a"]);masked[1,1,2,my,mx]=NaN;file["datasets"]["a"]["intensity_masked"]=masked
            mask=ones(size(masked));mask[1,1,2,my,mx]=0;file["datasets"]["a"]["mask"]=mask
        end

        # inversion against those images, at the same atmosphere
        inversion=deepcopy(document);inversion["mode"]="inversion"
        file=config.outputs.synthesis_file
        inversion["datasets"]=[merge(d,Dict("file"=>file,"storage_order"=>"julia","intensity_dataset"=>"datasets/$(d["name"])/"*(d["name"]=="a" ? "intensity_masked" : "intensity_bright"),
            "sigma_dataset"=>"datasets/$(d["name"])/sigma","wavelength_dataset"=>"datasets/$(d["name"])/wavelength_m"),
            d["name"]=="a" ? Dict("mask_dataset"=>"datasets/a/mask") : Dict{String,Any}()) for d in datasets]
        inversion["inversion"]=Dict("node_model"=>"value","controls"=>[Dict("variable"=>"temperature",
            "log_tau_nodes"=>[-5.,-1.],"control_nx"=>nx,"control_ny"=>ny,"lower"=>3000.,"upper"=>8000.,"scale"=>1000.)])
        inversion["solver"]=Dict("method"=>"lm","max_iterations"=>1,"checkpoint_path"=>joinpath(directory,"lm.checkpoint"))
        inversion["outputs"]=Dict("synthesis_file"=>joinpath(directory,"inversion","synthesis.h5"),
            "atmosphere_file"=>joinpath(directory,"inversion","atmosphere.h5"))
        config=FFNOInversion.load_expanded_config(write_config("inversion.toml",inversion))
        observations=F._read_camera_observations(config)
        @test observations[1].mask[2,1,mx,my]==0 && observations[1].intensity[2,1,mx,my]==0    # the NaN, zeroed under its mask
        result=run_inversion!(config,F.InversionInputBundle(atmosphere(),observations),factory(server),context;
            gradient_backend=ForbiddenForwardGradient())
        wait(server[])
        write_inversion_outputs(config,result)
        F.HDF5.h5open(config.outputs.synthesis_file,"r") do out
            a=out["datasets"]["a"];b=out["datasets"]["b"]
            @test read(a["intensity"])≈images["a"] rtol=1e-12
            @test read(b["intensity"])≈images["b"] rtol=1e-12
            ma=read(a["active_mask"]).==1;mb=read(b["active_mask"]).==1
            @test !ma[1,1,2,my,mx]
            @test ma[1,1,1,my,mx]
            @test count(ma)>0
            @test count(mb)>0
            @test maximum(abs,read(a["residual_sigma"])[ma])<1e-8
            @test read(b["residual_sigma"])[mb]≈fill(-2.0,count(mb)) rtol=1e-10    # (I - 1.02 I)/(0.01 I)
            # data term: the weighted mean (weights 1 and 0.5) of the datasets' own mean squared residuals
            expected=0.5/1.5*sum(abs2,read(b["residual_sigma"])[mb])/count(mb)
            @test read(out["objective_data"])≈expected rtol=1e-10
            @test read(a["objective_contribution"])+read(b["objective_contribution"])≈read(out["objective_data"]) rtol=1e-12
            @test read(b["chi2_unweighted"])≈sum(abs2,read(b["residual_sigma"])[mb]) rtol=1e-12
        end
    end
end

@testset "Views: the normal view always, [[views]] along rays, written per view" begin
    F=FFNOInversion;context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
    grid=Grid3D([-5.0,-3.0,-1.0],[0.0,40e3,80e3,120e3],[0.0,40e3,80e3]);shape=(3,4,3)
    a()=Atmosphere3D(grid,repeat(reshape(4800.0 .+37.0 .*(1:12),1,4,3),3,1,1),zeros(shape),zeros(shape),zeros(shape),zeros(shape))
    mktempdir() do directory
        document=F.TOML.parsefile(joinpath(@__DIR__,"configs","example_intensity_nonprd.toml"))
        document["mode"]="forward";document["grid"]=Dict("dx_m"=>40e3,"dy_m"=>40e3)
        document["regions"]=[Dict("start_angstrom"=>6562.6,"step_angstrom"=>0.05,"count"=>5,"normalization"=>2.0,
            "psf_type"=>"none","sources"=>[Dict("mode"=>"ffno")])]
        document["observation"]=Dict("stokes"=>["I"]);document["parallel"]=Dict("enabled"=>false)
        function run(name;views=nothing,normal=nothing)
            doc=deepcopy(document)
            doc["outputs"]=Dict{String,Any}("synthesis_file"=>joinpath(directory,name,"synthesis.h5"),
                "atmosphere_file"=>joinpath(directory,name,"atmosphere.h5"))
            normal===nothing || (doc["outputs"]["normal_view"]=normal)
            views===nothing || (doc["views"]=views; doc["camera_rays"]=Dict("z_m"=>[180e3,120e3,60e3,0.0]))
            path=joinpath(directory,"$name.toml");open(io->F.TOML.print(io,doc),path,"w")
            config=FFNOInversion.load_expanded_config(path);server=Ref{Any}()
            factory=InversionModelFactory(1,(cfg,dist,ws,ctx)->begin
                backend,task=fake_fsdp_population_backend(value=1.0f0,temperature_scaled=true);server[]=task
                HybridForwardModel(backend,NonPRD(),MockIntensitySynthesizer(),IdentityObservation(),AnalyticFixtureEquilibrium(),CapabilityManifest())
            end)
            result=run_inversion!(config,F.InversionInputBundle(a(),nothing),factory,context);wait(server[])
            write_inversion_outputs(config,result);config
        end
        limb=[Dict("name"=>"limb","mu"=>0.6,"azimuth_deg"=>40.0)]
        alone=run("alone");both=run("both";views=limb,normal=true);inclined=run("inclined";views=limb)
        @test !inclined.multi_camera.normal_output && both.multi_camera.normal_output
        normal=F.HDF5.h5open(f->read(f["intensity"]),alone.outputs.synthesis_file)
        F.HDF5.h5open(both.outputs.synthesis_file,"r") do f
            @test read(f["intensity"])==normal                            # the normal view is the vertical code path
            v=f["views"]["limb"]
            @test size(read(v["intensity"]))==size(normal) && all(isfinite,read(v["intensity"]))
            @test read(F.HDF5.attributes(v)["view_mu"])==0.6 && read(F.HDF5.attributes(v)["view_columns"])=="rays"
            @test read(F.HDF5.attributes(f)["views"])=="normal,limb" && read(F.HDF5.attributes(f)["normal_view_written"])==1
        end
        F.HDF5.h5open(both.outputs.atmosphere_file,"r") do f
            @test haskey(f,"temperature") && haskey(f,"populations")
            v=f["views"]["limb"]
            @test read(v["z_m"])==[180e3,120e3,60e3,0.0]
            @test size(read(v["temperature"]))==(1,4,3,4) && all(>(0),read(v["temperature"]))
            @test size(read(v["populations"]))==(1,4,3,4)
        end
        F.HDF5.h5open(inclined.outputs.synthesis_file,"r") do f
            @test !haskey(f,"intensity") && haskey(f["views"],"limb")
            @test read(F.HDF5.attributes(f)["normal_view_written"])==0
            @test read(f["views"]["limb"]["intensity"])==F.HDF5.h5open(g->read(g["views"]["limb"]["intensity"]),both.outputs.synthesis_file)
        end
        F.HDF5.h5open(inclined.outputs.atmosphere_file,"r") do f
            @test !haskey(f,"temperature") && haskey(f["views"],"limb") && haskey(f,"x_m")
        end
    end
end
end

# Allocation regression: the camera route keeps its buffers (allocated once, sizes logged) and allocates nothing that
# grows with the problem per evaluation. Measured inside functions after a warm-up call.
function _camera_route_bytes(nx)
    F=FFNOInversion;context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()));nz=30;dx=40e3
    grid=Grid3D(collect(range(-6.0,1.0;length=nz)),collect(0:nx-1).*dx,collect(0:nx-1).*dx);shape=(nz,nx,nx)
    a=Atmosphere3D(grid,fill(5000.0,shape).+reshape(collect(1.0:prod(shape)),shape)./prod(shape),zeros(shape),zeros(shape),zeros(shape),zeros(shape))
    dist=distribute_atmosphere(Float64,a,context);reconstruct_equilibrium!(AnalyticFixtureEquilibrium(),dist,context)
    wave=collect(range(656.20e-9,656.36e-9;length=21));n=length(wave);pops=reshape(dist.local_atmosphere.temperature./1000,nz,nx,nx,1)
    views=[ViewGeometry(0.7,20.0,:inclined),ViewGeometry(0.9,200.0,:inclined)]
    synth=F.MultiViewSynthesizer(MockIntensitySynthesizer(),dist,context,views,wave,collect(range(2e5,0.0;length=nz)),dx,dx)
    cube=SpectralCube(zeros(2n,1,nx,nx),repeat(wave,2),StokesSet(:I))
    tangent=F.AtmosphereCotangent(dist.local_atmosphere);tangent.temperature.=1.0;pd=zeros(size(pops));out=zeros(2n,1,nx,nx)
    forward()=synthesize!(cube,synth,NonPRD(),dist.local_atmosphere,pops)
    jvp()=F.synthesis_jvp!(out,synth,dist.local_atmosphere,pops,tangent,pd,wave)
    ds=[CameraDataset("c$i",i,collect((i-1)*n+1:i*n),F.spectral_response(wave,wave[5:5:15];type=:gaussian,fwhm_m=0.01e-9),
        CameraMap(grid.x,grid.y,dx,dx,v,CameraGeometry(pixel_m=dx)),[1. 2 1;2 4 2;1 2 1]./16,1,wave[5:5:15],ones(n)) for (i,v) in enumerate(views)]
    op=CameraObservation(ds,(2n,1,nx,nx));input=rand(2n,1,nx,nx);packed=F._camera_forward(op,input);bar=zeros(size(input))
    camera_forward()=F._camera_forward!(packed,op,input);camera_transpose()=F._camera_transpose!(bar,op,packed)
    for f in (forward,jvp,camera_forward,camera_transpose);f();end
    (forward=(@allocated forward()),jvp=(@allocated jvp()),camera_forward=(@allocated camera_forward()),
        camera_transpose=(@allocated camera_transpose()),cube_bytes=sizeof(cube.data))
end
@testset "Camera route: no per-evaluation allocations that grow with the problem" begin
    # 9 times the columns: the per-evaluation allocations stay the same fixed overhead (threaded task setup, array
    # wrappers; measured 7 Dec 2026: forward ~130 kB, JVP ~140 kB, camera operator ~10 kB), never cube-sized
    small=_camera_route_bytes(12);large=_camera_route_bytes(36)
    for key in (:forward,:jvp,:camera_forward,:camera_transpose)
        @test getfield(large,key)<=getfield(small,key)+32768
    end
    # the fixed part is threaded task setup, which scales with the number of threads, not with the problem
    per_thread=Threads.nthreads()*4096
    @test large.forward<256*1024+per_thread && large.jvp<256*1024+per_thread
    @test large.camera_forward<8*1024+per_thread && large.camera_transpose<8*1024+per_thread
end
