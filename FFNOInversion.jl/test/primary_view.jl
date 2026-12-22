using Test, LinearAlgebra, Random, FFNOInversion, HDF5
import HSEMHS, WittBifrostEOS
# The main view ([observation] view): its configuration, columns along its lines of sight (HSEMHS's footprint grid),
# the population mesh moved to vertical columns and back (ShearedPopulationModel), and the other views sampled from
# inclined columns with their slant relative to the columns'.

isdefined(Main,:SmoothMeshTestPopulations) || include("population_mesh_fixtures.jl")
const PV=FFNOInversion

@testset "Main view: configuration" begin
    config(extra...;forward=true)=PV._multi_camera_config!(merge(Dict{String,Any}("regions"=>[Dict{String,Any}()]),
        Dict{String,Any}(extra...)),"/tmp";forward_only=forward)
    views=["views"=>[Dict{String,Any}("name"=>"limb","mu"=>0.5,"azimuth_deg"=>0.0),Dict{String,Any}("name"=>"side","mu"=>0.8,"azimuth_deg"=>90.0)]]
    limb=ViewGeometry(0.5,0.0,:inclined)
    # the default: the normal view first, as before
    mc=config(views...); @test mc.view_names==["normal","limb","side"] && primary_view(mc)==ViewGeometry() && mc.main_columns
    @test primary_view(nothing)==ViewGeometry() && column_view(nothing,:log10tau500)==ViewGeometry()
    # an inclined main view comes first; the normal view only when asked for or seen by a dataset
    mc=config(views...,"observation"=>Dict("view"=>"limb"))
    @test mc.view_names==["limb","side"] && primary_view(mc)==limb && mc.normal_output
    @test column_view(mc,:log10tau500)==limb && column_view(mc,:log10m)==limb && column_view(mc,:z_m)==ViewGeometry()
    @test !PV.has_ray_views(config("views"=>[Dict{String,Any}("name"=>"limb","mu"=>0.5)],"observation"=>Dict("view"=>"limb")),:log10tau500)
    @test PV.has_ray_views(config("views"=>[Dict{String,Any}("name"=>"limb","mu"=>0.5)],"observation"=>Dict("view"=>"limb")),:z_m)
    mc=config(views...,"observation"=>Dict("view"=>"limb"),"outputs"=>Dict("normal_view"=>true))
    @test mc.view_names==["limb","normal","side"] && mc.views[2]==ViewGeometry()
    # columns = "normal": vertical columns, the main view sampled along rays
    mc=config(views...,"observation"=>Dict("view"=>"limb"),"atmosphere"=>Dict("columns"=>"normal"))
    @test !mc.main_columns && column_view(mc,:log10tau500)==ViewGeometry() && PV.has_ray_views(mc,:log10tau500)
    @test_throws ArgumentError config(views...,"atmosphere"=>Dict("columns"=>"limb"))
    # unknown, missing and spherical main views
    @test_throws ArgumentError config(views...,"observation"=>Dict("view"=>"orbiter"))
    @test_throws ArgumentError config("observation"=>Dict("view"=>"limb"))
    @test config("observation"=>Dict("view"=>"normal"))===nothing
    # what columns along an inclined view need
    mc=config(views...,"observation"=>Dict("view"=>"limb"))
    vlos=[(variable=:vlos,)]
    @test PV._check_main_view(mc,:log10tau500,vlos)===nothing
    @test PV._check_main_view(mc,:z_m,vlos)===nothing       # vlos is along the main view (the grid's frame) on z too
    @test_throws ArgumentError PV._check_main_view(mc,:log10tau500,[];population_raw=Dict("enabled"=>false))
    @test PV._check_main_view(mc,:z_m,[];population_raw=Dict("enabled"=>false))===nothing
end

@testset "Main view: the level shear and its transpose" begin
    rng=MersenneTwister(3);nx,ny=7,5
    for t in ((0.9,-0.4),(-2.3,1.7)),s in (1,-1)
        plan=PV.ShearPlan([4e5,1e5,0.0,-2e5],4e4,3e4,t,s)
        for k in 1:4
            A=randn(rng,nx,ny);B=randn(rng,nx,ny);SA=zeros(nx,ny);STB=zeros(nx,ny)
            PV._shear_plane!(SA,A,plan,k,false);PV._shear_plane!(STB,B,plan,k,true)
            @test dot(SA,B)≈dot(A,STB) rtol=1e-13
        end
    end
    # a field linear in x, away from the seam: level k moves by s t_x z_k
    plan=PV.ShearPlan([2e5],4e4,4e4,(0.5,0.0),1);A=repeat(collect(0:nx-1).*4e4,1,ny);out=zeros(nx,ny)
    PV._shear_plane!(out,A,plan,1,false)
    @test out[1:4,:]≈A[1:4,:].+0.5*2e5 rtol=1e-13
    # to the vertical columns and back: identity at whole-cell shifts
    mesh=[8e4,4e4,0.0];m=ShearedPopulationModel(SmoothMeshTestPopulations(zeros(1,6),[0.0]),(1.0,0.5),4e4,4e4)
    P=randn(rng,3,nx,ny,2);V=similar(P);back=similar(P)
    m.to_vertical=PV.ShearPlan(mesh,4e4,4e4,(1.0,0.5),-1);m.to_columns=PV.ShearPlan(mesh,4e4,4e4,(1.0,0.5),1)
    PV._shear_populations!(V,P,m.to_vertical,false);PV._shear_populations!(back,V,m.to_columns,false)
    @test back[[1,3],:,:,:]≈P[[1,3],:,:,:] rtol=1e-13      # 1 and 0.5 cells: whole in x; y at z = 8e4 shifts one cell
end

"""A mesh atmosphere (z axis, top first) with fields that vary along x, y and z."""
function sheared_mesh_atmosphere(;nx=6,ny=5,mesh=collect(range(6e5,-1e5;length=9)),homogeneous=false)
    nm=length(mesh);f(g)=[homogeneous ? g(k,0,0) : g(k,x,y) for k in 1:nm,x in 1:nx,y in 1:ny]
    grid=Grid3D(VerticalAxis(:z_m,mesh),collect(0:nx-1).*4e4,collect(0:ny-1).*3e4)
    Atmosphere3D(grid,f((k,x,y)->5000+300sin(0.7x+0.4k)+80y),f((k,x,y)->1e3cos(x-y+k)),f((k,x,y)->-5e2sin(x+2y)),
        f((k,x,y)->2e3sin(0.3k+x)),zeros(nm,nx,ny);ne=f((k,x,y)->1e19*exp(-mesh[k]/2e5)*(1+0.1x)),
        rho=f((k,x,y)->3e-4*exp(-mesh[k]/1.5e5)*(1+0.05y)),z=repeat(reshape(mesh,nm,1,1),1,nx,ny))
end

@testset "Main view: FFNO on the vertical columns of the mesh (ShearedPopulationModel)" begin
    inner=SmoothMeshTestPopulations([0.8 0.1 -0.2 0.3 1.1 0.9; -0.5 0.2 0.1 -0.4 0.7 1.3],[0.4,-0.6])
    t=slant(ViewGeometry(0.6,30.0,:inclined))
    # a horizontally uniform atmosphere is the same on every line of sight
    a=sheared_mesh_atmosphere(homogeneous=true);model=ShearedPopulationModel(inner,t,4e4,3e4)
    p=zeros(size(a.temperature)...,2);q=similar(p)
    predict_populations!(p,model,a);predict_populations!(q,inner,a)
    @test p≈q rtol=1e-12
    # JVP against central differences of the features, VJP its transpose
    a=sheared_mesh_atmosphere();nm,nx,ny=size(a.temperature)
    predict_populations!(p,model,a)
    rng=MersenneTwister(11);fd=randn(rng,6,nm,nx,ny).*[50.0,100.0,100.0,100.0,0.02,0.02]
    jvp=zeros(nm,nx,ny,2);population_jvp!(jvp,model,a,fd)
    moved(h)=(b=deepcopy(a);b.temperature.+=h.*fd[1,:,:,:];b.vx.+=h.*fd[2,:,:,:];b.vy.+=h.*fd[3,:,:,:];b.vz.+=h.*fd[4,:,:,:];
        b.ne.*=exp10.(h.*fd[5,:,:,:]);b.rho.*=exp10.(h.*fd[6,:,:,:]);b)
    pp=zeros(size(p));pm=zeros(size(p));h=1e-5
    predict_populations!(pp,ShearedPopulationModel(inner,t,4e4,3e4),moved(h))
    predict_populations!(pm,ShearedPopulationModel(inner,t,4e4,3e4),moved(-h))
    @test jvp≈(pp.-pm)./(2h) rtol=1e-6
    bar=randn(rng,size(p));fb=zeros(6,nm,nx,ny);zb=zeros(nm,nx,ny)
    population_vjp!(fb,zb,model,a,bar)
    @test dot(fb,fd)≈dot(bar,jvp) rtol=1e-11
    @test all(iszero,zb)
    fb2=zeros(size(fb));FFNOInversion.population_vjp_fixed_heights!(fb2,zb,model,a,bar);@test fb2≈fb rtol=1e-14
    # the inner model sees the vertical columns: a field constant along each line of sight is uniform on each level
    lines=sheared_mesh_atmosphere(homogeneous=true);plan=PV.ShearPlan(native_depth(lines.grid),4e4,3e4,t,1)
    for k in 1:nm, field in (lines.temperature,lines.vx)
        lx=zeros(nx,ny);PV._shear_plane!(lx,field[k,:,:],plan,k,false);field[k,:,:].=lx
    end
    v=PV._vertical_mesh_atmosphere(ShearedPopulationModel(inner,t,4e4,3e4),lines)
    @test v.temperature≈lines.temperature rtol=1e-12      # uniform levels are shift invariant
end

@testset "Main view: the mesh model on inclined columns, VJP against central differences" begin
    if isfile(MESH_EOS_TABLE)
        eos=WittBifrostEOS.load_table(MESH_EOS_TABLE)
        config=PopulationMeshConfig(bottom_m=-1e6,top_m=3e6,spacing_m=2e4,uniform_top_m=2e6,stretch=1.05,max_spacing_m=1e5)
        inner=SmoothMeshTestPopulations([0.8 0.1 -0.2 0.3 1.1 0.9; -0.5 0.2 0.1 -0.4 0.7 1.3],[0.4,-0.6])
        options=(config=config,eos_table_file=MESH_EOS_TABLE,eos_model="lte",gravity=274.0,native_z=false,
            slant=slant(ViewGeometry(0.5,20.0,:inclined)),dx=4.8e4,dy=4.8e4)
        model=FFNOInversion.wrap_population_mesh(inner,options,eos;log=false)
        @test model.inner isa ShearedPopulationModel && FFNOInversion._unwrap_population_model(model)===inner
        atmos=mesh_test_atmosphere(;nx=4,ny=3);nz,nx,ny=size(atmos.temperature)
        # unequal level spacings: the fixture's equal ones sit on the kink of the height derivative there
        atmos.z.+=reshape(3e3 .*sin.(1.3 .*(1:nz*nx*ny)),nz,nx,ny)
        bar=reshape(cos.(1:nz*nx*ny*2),nz,nx,ny,2)
        objective(a)=(p=zeros(nz,nx,ny,2); predict_populations!(p,model,a); sum(bar.*p))
        feature_bar=zeros(6,nz,nx,ny);z_bar=zeros(nz,nx,ny)
        objective(atmos);population_vjp!(feature_bar,z_bar,model,atmos,bar)
        dT=reshape(0.01 .*sin.(1:nz*nx*ny),nz,nx,ny);dz=reshape(5.0 .*sin.(0.7 .*(1:nz*nx*ny)),nz,nx,ny)
        moved(h)=(a=deepcopy(atmos);a.temperature.*=1 .+h.*dT;a.z.+=h.*dz;a)
        h=1e-4;fd=(objective(moved(h))-objective(moved(-h)))/(2h)
        @test sum(feature_bar[1,:,:,:].*atmos.temperature.*dT)+sum(z_bar.*dz)≈fd rtol=1e-5
        # no slant: no wrapper
        @test !(FFNOInversion.wrap_population_mesh(inner,merge(options,(slant=(0.0,0.0),)),eos;log=false).inner isa ShearedPopulationModel)
    else
        @info "HSEMHS EOS table not found; skipping the inclined-column mesh test"
    end
end

@testset "Main view: other views sampled from inclined columns" begin
    # a field linear in z and x, given on the lines of sight of the columns' view: every other view reads it exactly
    nz,nx,ny=6,10,6;dx=dy=50e3;z0=collect(range(6e5,0.0;length=nz));columns=ViewGeometry(0.7,0.0,:inclined)
    grid=Grid3D(VerticalAxis(:log10tau500,collect(range(-6.0,1.0;length=nz))),collect(0:nx-1).*dx,collect(0:ny-1).*dy,columns)
    shape=(nz,nx,ny);heights=repeat(reshape(z0,:,1,1),1,nx,ny)
    a=Atmosphere3D(grid,fill(5000.0,shape),zeros(shape),zeros(shape),zeros(shape),zeros(shape);z=heights)
    tc=slant(columns)[1];x=collect(0:nx-1).*dx
    field(t)=[3.0+1e-6*z0[k]+2e-7*(x[i]+t*z0[k]) for k in 1:nz,i in 1:nx,j in 1:ny]   # at (ξ + t z, z)
    for view in (ViewGeometry(),ViewGeometry(0.9,0.0,:inclined),columns)
        tv=slant(view)[1];plan=PV.RaySamplingPlan(a,z0,view,dx,dy)
        @test PV.relative_slant(view,columns)==(tv-tc,0.0)
        sampled=PV._ray_field(plan,field(tc));expected=field(tv)
        # rays that stay inside one period
        inside=[i for i in 1:nx if all(0<=x[i]+(tv-tc)*z<=x[end] for z in z0)]
        @test sampled[:,inside,:]≈expected[:,inside,:] rtol=1e-12
    end
end

# the analytic fixture and its tangents (camera_observations.jl)
isdefined(Main,:camera_solver_fixture) || include("camera_observations.jl")
@testset "Main view: residual derivatives with columns along an inclined main view" begin
    # columns along the main view (μ = 0.6), the main view fitted on the columns themselves, the normal view and a
    # third view sampled with their slant relative to the columns'
    f=analytic_lm_fixture();base=f.problem;context=f.context
    main=ViewGeometry(0.6,25.0,:inclined)
    a=base.distributed.local_atmosphere
    tilted=Atmosphere3D(Grid3D(a.grid.vertical,a.grid.x,a.grid.y,main),copy(a.temperature),copy(a.vx),copy(a.vy),
        copy(a.vz),copy(a.vturb))
    dist=distribute_atmosphere(Float64,tilted,context)
    wave=base.workspace.intrinsic.wavelength_m;n=length(wave);nx,ny=size(dist.local_atmosphere.temperature)[2:3]
    views=[main,ViewGeometry(),ViewGeometry(0.8,200.0,:inclined)]
    synth=PV.MultiViewSynthesizer(base.model.synthesizer,dist,context,views,wave,[180e3,120e3,60e3,0.],40e3,40e3)
    grid=dist.global_grid
    datasets=[CameraDataset("c$i",i,collect((i-1)*n+1:i*n),[.2 .6 .2;.5 .3 .2],
        CameraMap(grid.x,grid.y,40e3,40e3,v,CameraGeometry(pixel_m=40e3)),ones(1,1),1,wave[1:2],ones(n)) for (i,v) in enumerate(views)]
    op=CameraObservation(datasets,(length(views)*n,1,nx,ny))
    ws=HybridForwardWorkspace(base.workspace.populations,SpectralCube(zeros(length(views)*n,1,nx,ny),repeat(wave,length(views)),StokesSet(:I)),
        SpectralCube(zeros(op.packed_shape[1],1,nx,ny),collect(Float64,1:op.packed_shape[1]),StokesSet(:I)),base.workspace.synthesis_cache)
    model=HybridForwardModel(base.model.populations,NonPRD(),synth,op,base.model.equilibrium,CapabilityManifest())
    forward!(ws,model,dist,context)
    @test synth.cache.slots==[0,1,2]                       # the main view on the columns, the others along rays
    weights=zeros(op.packed_shape);for r in op.ranges;weights[r].=1;end
    obs=ObservationCube(SpectralCube(1.01 .*ws.output.data,ws.output.wavelength_m,ws.output.stokes),ones(size(ws.output.data)),weights)
    problem=DistributedInversionProblem(model,ws,dist,obs,base.regularization,40e3,40e3,context)
    p=initial_parameters(f.layout);rng=MersenneTwister(91)
    linear=PV.coupled_residual_linearization(problem,f.layout,p,context)
    v=randn(rng,length(p));w=randn(rng,length(linear.residual))
    @test dot(PV.residual_jvp(linear,v),w)≈dot(v,PV.residual_vjp(linear,w)) rtol=1e-10 atol=1e-11
    x=scaled_parameters(f.layout,p);h=1e-5
    ep=evaluate_objective!(problem,f.layout,PV._physical_from_scaled(f.layout,x.+h.*v),context)
    em=evaluate_objective!(problem,f.layout,PV._physical_from_scaled(f.layout,x.-h.*v),context)
    lin=PV.coupled_residual_linearization(problem,f.layout,p,context)
    @test dot(2PV.residual_vjp(lin,lin.residual),v)≈(ep.components.total-em.components.total)/(2h) rtol=1e-6 atol=1e-9
end

const PV_EOS_TABLE=get(ENV,"HSEMHS_EOS_TABLE","")
if isfile(PV_EOS_TABLE)
@testset "Main view: HSEMHS on the main view's lines of sight" begin
    # a horizontally uniform atmosphere: column HSE along a line of sight at μ is the vertical one on the axis shifted by
    # log10 μ (τ_vertical = μ τ_LOS, HSEMHS design §4.1), in both geometries of HSEMHS and with FFNO passing the view
    context=initialize_parallel(options=ParallelOptions(enabled=false,decomposition=:x_slabs,min_columns_per_rank=1,threads_per_rank=Threads.nthreads()))
    nz,nx,ny=30,4,3
    axis=collect(range(-6.0,1.0;length=nz));mu=0.6;main=ViewGeometry(mu,40.0,:inclined)
    T(lt)=4500+1500*exp10(min(lt,0.5)/2)
    function solve(axis,view)
        grid=Grid3D(VerticalAxis(:log10tau500,axis),4e4 .*collect(0:nx-1),4e4 .*collect(0:ny-1),view)
        temp=repeat(reshape(T.(axis),:,1,1),1,nx,ny)
        a=Atmosphere3D(grid,temp,zeros(nz,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny))
        d=distribute_atmosphere(Float64,a,context)
        cfg=EquilibriumConfig("HSEMHS",:column_hse,:column_hse_ltau,274.,PV_EOS_TABLE,:reject_trial,HSEMHS.ColumnTauOptions(align="none"),nothing)
        backend=prepare_equilibrium(cfg,d,context)
        @test reconstruct_equilibrium!(backend,d,context).valid
        @test backend.workspace.view.mu==view.mu
        close_equilibrium!(backend);d.local_atmosphere
    end
    los=solve(axis,main)
    # the vertical run whose temperatures are those of the same τ_vertical
    shifted=axis.+log10(mu);grid=Grid3D(VerticalAxis(:log10tau500,shifted),4e4 .*collect(0:nx-1),4e4 .*collect(0:ny-1))
    vertical=let temp=repeat(reshape(T.(axis),:,1,1),1,nx,ny)
        a=Atmosphere3D(grid,temp,zeros(nz,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny));d=distribute_atmosphere(Float64,a,context)
        cfg=EquilibriumConfig("HSEMHS",:column_hse,:column_hse_ltau,274.,PV_EOS_TABLE,:reject_trial,HSEMHS.ColumnTauOptions(align="none"),nothing)
        b=prepare_equilibrium(cfg,d,context);reconstruct_equilibrium!(b,d,context);close_equilibrium!(b);d.local_atmosphere
    end
    @test los.pgas≈vertical.pgas rtol=1e-8
    @test los.rho≈vertical.rho rtol=1e-8
    # heights: the same up to the gauge (mean z(τ = 1) = 0 on each axis)
    dz=los.z.-vertical.z;@test maximum(abs.(dz.-dz[1]))<=1e-6*maximum(abs.(vertical.z))
    # a vertical HSEMHS view for columns along an inclined view is refused
    grid=Grid3D(VerticalAxis(:log10tau500,axis),4e4 .*collect(0:nx-1),4e4 .*collect(0:ny-1),main)
    a=Atmosphere3D(grid,repeat(reshape(T.(axis),:,1,1),1,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny))
    cfg=EquilibriumConfig("HSEMHS",:column_hse,:column_hse_ltau,274.,PV_EOS_TABLE,:reject_trial,HSEMHS.ColumnTauOptions(align="none"),nothing)
    @test_throws ArgumentError prepare_equilibrium(cfg,distribute_atmosphere(Float64,a,context),context;view=ViewGeometry())
end
end

@testset "Main view from the pointing: μ, the limbward direction and the alignment" begin
    R=FFNOInversion.SOLAR_RADIUS_M; AU=FFNOInversion.ASTRONOMICAL_UNIT_M; arcsec=FFNOInversion.ARCSEC
    rsun=asin(R/AU)/arcsec                                  # the angular radius of the disc [arcsec]
    for (center,angle) in (([0.6rsun,0.0],0.0),([0.0,0.6rsun],90.0),([-0.6rsun,0.0],180.0),([0.0,-0.6rsun],270.0))
        g=pointing_geometry(center,0.0,AU)
        @test g.limb_angle_deg≈angle atol=1e-6
        @test g.mu≈sqrt(1-0.6^2) rtol=1e-3                  # the finite observer distance shifts it by ~R/D
    end
    @test pointing_geometry([0.6rsun,0.0],30.0,AU).limb_angle_deg≈330.0 atol=1e-6   # image axes turned 30° from west
    @test_throws ArgumentError pointing_geometry([1.2rsun,0.0],0.0,AU)
    a=PV._main_view_alignment(2.0,0.5); @test a.limb_axis===:x && a.azimuth_deg==180.0 && a.delta_deg==-2.0
    a=PV._main_view_alignment(88.0,0.5); @test a.limb_axis===:y && a.azimuth_deg==270.0 && a.delta_deg==2.0
    a=PV._main_view_alignment(180.3,0.5); @test a.limb_axis===:x && a.azimuth_deg==0.0 && a.delta_deg==0.0
end

@testset "Main view: the observed pixels set the columns, the image is checked or rotated" begin
    R=FFNOInversion.SOLAR_RADIUS_M; AU=FFNOInversion.ASTRONOMICAL_UNIT_M; rsun=asin(R/AU)/FFNOInversion.ARCSEC
    config(view,obs;forward=true)=PV._multi_camera_config!(Dict{String,Any}("regions"=>[Dict{String,Any}()],
        "views"=>[merge(Dict{String,Any}("name"=>"obs"),view)],"observation"=>merge(Dict{String,Any}("view"=>"obs"),obs)),"/tmp";forward_only=forward)
    # limbward along +x: the columns are a pixel apart across the tilt and pixel/μ along it
    mc=config(Dict("center_hpc_arcsec"=>[0.5rsun,0.0]),Dict("pixel_m"=>3e4))
    g=mc.geometry; μ=pointing_geometry([0.5rsun,0.0],0.0,AU).mu
    @test primary_view(mc).mu≈μ && primary_view(mc).azimuth_deg==180.0 && g.limb_axis===:x && g.rotation_deg==0
    @test all(footprint_spacing(g).≈(3e4/μ,3e4))
    # explicit mu and azimuth: the azimuth points to disc centre, opposite to the limb
    g=config(Dict("mu"=>0.5,"azimuth_deg"=>90.0),Dict("pixel_m"=>3e4)).geometry
    @test g.limb_axis===:y && all(footprint_spacing(g).≈(3e4,6e4))
    # misaligned: the user is told the angle, or it is rotated here
    err=try config(Dict("center_hpc_arcsec"=>[0.5rsun,0.2rsun]),Dict("pixel_m"=>3e4)); "" catch e; sprint(showerror,e) end
    @test occursin("rotate the observation by",err)
    mc=config(Dict("center_hpc_arcsec"=>[0.5rsun,0.2rsun]),Dict("pixel_m"=>3e4,"rotation"=>"ffno","interpolation"=>"cubic"))
    @test isapprox(mc.geometry.rotation_deg,-atand(0.2/0.5);atol=1e-3) && mc.geometry.interpolation===:cubic
    @test_throws ArgumentError config(Dict("center_hpc_arcsec"=>[0.5rsun,0.0]),Dict())                      # no pixel size
    @test_throws ArgumentError config(Dict("center_hpc_arcsec"=>[0.5rsun,0.0],"mu"=>0.5),Dict("pixel_m"=>3e4))
    @test_throws ArgumentError config(Dict("mu"=>0.5),Dict("rotation"=>"ffno"))                              # no pixel size
    @test_throws ArgumentError config(Dict("mu"=>0.5),Dict("pixel_m"=>3e4,"interpolation"=>"spline"))
    # arcseconds: the pixel at the field centre's distance
    g=config(Dict("center_hpc_arcsec"=>[0.5rsun,0.0]),Dict("pixel_arcsec"=>0.06)).geometry
    @test isapprox(g.pixel_m,0.06*FFNOInversion.ARCSEC*(AU-R);rtol=1e-3)
end

@testset "Main view: image rotation, its inverse and the Stokes frame" begin
    nx,ny=9,7;A=[sin(0.4i)+cos(0.3j)+0.1i*j for i in 1:nx,j in 1:ny]
    # a quarter turn with the nearest pixel is a permutation: (i, j) -> (ny + 1 − j, i)
    r=ImageResampling((nx,ny),PV.rotated_shape(nx,ny,90.0),90.0,:nearest)
    @test r.target==(ny,nx) && all(r.inside)
    B=resample_image(A,r); @test B==[A[j,ny+1-i] for i in 1:ny,j in 1:nx]
    @test resample_image(B,inv(r))==A
    # linear and cubic interpolation reproduce a linear field inside the detector
    lin=[2.0+0.3i-0.7j for i in 1:nx,j in 1:ny]
    for scheme in (:linear,:cubic)
        r=ImageResampling((nx,ny),PV.rotated_shape(nx,ny,23.0),23.0,scheme);out=resample_image(lin,r)
        c=((nx+1)/2,(ny+1)/2);ct=((r.target[1]+1)/2,(r.target[2]+1)/2)
        exact=[(u=i-ct[1];v=j-ct[2];x=cosd(23)*u+sind(23)*v+c[1];y=-sind(23)*u+cosd(23)*v+c[2];2.0+0.3x-0.7y) for i in 1:r.target[1],j in 1:r.target[2]]
        inner=reshape(r.inside,r.target)
        scheme===:linear && @test out[inner]≈exact[inner] rtol=1e-12
        # cubic: exact where the whole 4x4 stencil is inside
        scheme===:cubic && (deep=[2<=x<=nx-1 && 2<=y<=ny-1 for (x,y) in ((cosd(23)*(i-ct[1])+sind(23)*(j-ct[2])+c[1],
            -sind(23)*(i-ct[1])+cosd(23)*(j-ct[2])+c[2]) for i in 1:r.target[1],j in 1:r.target[2])]; @test out[deep]≈exact[deep] rtol=1e-12)
    end
    # several images at once (leading dimensions), logarithmic for positive fields
    stack=permutedims(cat(exp.(A),2 .*exp.(A);dims=3),(3,1,2))
    r=ImageResampling((nx,ny),PV.rotated_shape(nx,ny,40.0),40.0,:linear);out=resample_image(stack,r;logarithmic=true)
    @test isapprox(out[2,:,:],2 .*out[1,:,:];rtol=1e-12) && all(>(0),out)
    # Q + iU turns by 2β with the image; vectors turn by β
    χ=20.0;β=35.0;cube=reshape([1.0,cosd(2χ),sind(2χ),0.3],1,4,1,1)
    PV.rotate_stokes_frame!(cube,StokesSet((:I,:Q,:U,:V)),β)
    @test cube[1,:,1,1]≈[1.0,cosd(2(χ+β)),sind(2(χ+β)),0.3] rtol=1e-12
    vx=[cosd(χ)];vy=[sind(χ)];PV.rotate_horizontal!(vx,vy,β);@test [vx[1],vy[1]]≈[cosd(χ+β),sind(χ+β)] rtol=1e-12
    @test_throws ArgumentError PV.rotate_stokes_frame!(reshape([1.0,0.1],1,2,1,1),StokesSet((:I,:Q)),30.0)
end

@testset "Main view: a rotated observation and atmosphere read from files" begin
    R=FFNOInversion.SOLAR_RADIUS_M; AU=FFNOInversion.ASTRONOMICAL_UNIT_M; rsun=asin(R/AU)/FFNOInversion.ARCSEC
    mktempdir() do directory
        nx,ny=8,6;logtau=[-5.0,-3.0,-1.0];shape=(3,nx,ny);python(v)=permutedims(v,reverse(1:ndims(v)))
        T=[5000.0+10i+3j+100k for k in 1:3,i in 1:nx,j in 1:ny]
        h5open(joinpath(directory,"initial.h5"),"w") do f
            f["logtau_500"]=logtau
            # the velocity in the observer's frame: an atmosphere rotated here gives its horizontal vectors on the sky
            for (name,v) in (("temperature",T),("vx_sky",fill(1e3,shape)),("vlos",fill(-5e2,shape)),("vturb",fill(800.0,shape)))
                f[name]=python(PV._with_time_zyx(v))
            end
        end
        nλ=4
        h5open(joinpath(directory,"observation.h5"),"w") do f
            f["intensity"]=PV._with_time_slyx(ones(nλ,1,nx,ny)); f["sigma"]=PV._with_time_slyx(fill(0.01,nλ,1,nx,ny))
            f["wavelength_weights"]=ones(nλ,1); f["spatial_weights"]=ones(ny,nx)
        end
        toml(observation)="""
[inputs]
observation_file = "$(joinpath(directory,"observation.h5"))"
initial_atmosphere_file = "$(joinpath(directory,"initial.h5"))"
[outputs]
synthesis_file = "$(joinpath(directory,"synthesis.h5"))"
atmosphere_file = "$(joinpath(directory,"atmosphere.h5"))"
[equilibrium]
backend = "HSEMHS"
model = "column_hse"
eos_table_file = "eos_table.h5"
[atmosphere]
storage_order = "python"
[atmosphere.datasets]
logtau500 = "logtau_500"
temperature = "temperature"
vturb = "vturb"
vx_sky = "vx_sky"
vlos = "vlos"
[[views]]
name = "obs"
center_hpc_arcsec = [$(0.5rsun), $(0.2rsun)]
[[regions]]
start_angstrom = 6562.4
step_angstrom = 0.1
count = $nλ
normalization = 1.0
psf_type = "none"
[physics]
redistribution = "non_prd"
[observation]
stokes = ["I"]
view = "obs"
pixel_m = 30000.0
$observation
[observation.datasets]
intensity = "intensity"
sigma = "sigma"
wavelength_weights = "wavelength_weights"
spatial_weights = "spatial_weights"
[regularization]
[regularization.vertical]
types = [0,0,0,0,0,0,0]
regularize = 0.0
weights = [1,1,1,1,1,1,1]
[inversion]
[[inversion.controls]]
variable = "temperature"
log_tau_nodes = [-5.0,-1.0]
control_nx = 1
control_ny = 1
lower = 3000.0
upper = 8000.0
scale = 1000.0
[solver]
method = "lbfgs"
"""
        path=joinpath(directory,"run.toml")
        write(path,toml("")); err=try FFNOInversion.load_expanded_config(path); "" catch e; sprint(showerror,e) end
        @test occursin("rotate the observation by",err)
        write(path,toml("rotation = \"ffno\"\ninterpolation = \"linear\""))
        config=FFNOInversion.load_expanded_config(path); g=config.observation_geometry
        @test isapprox(g.rotation_deg,-atand(0.2/0.5);atol=1e-3)
        @test (config.synthesis.dx_m,config.synthesis.dy_m)==footprint_spacing(g)
        inputs=read_inversion_inputs(config); a=inputs.atmosphere
        target=PV.rotated_shape(nx,ny,g.rotation_deg)
        @test size(a.temperature)==(3,target...) && size(inputs.observation.spectrum.data)[3:4]==target
        @test a.grid.view==primary_view(config.multi_camera) && a.grid.x[2]≈g.pixel_m/g.mu
        # the uniform sky velocity turns with the image: (1, 0) km/s -> (cos β, sin β); vlos is unchanged
        @test all(observer_velocity(a,:vx_sky).≈1e3*cosd(g.rotation_deg)) && all(observer_velocity(a,:vy_sky).≈1e3*sind(g.rotation_deg))
        @test all(observer_velocity(a,:vlos).≈-5e2)
        # pixels outside the detector carry no weight; inside ones keep theirs
        w=inputs.observation.inversion_weights
        @test any(iszero,w) && any(isone,w) && count(!iszero,w[1,1,:,:])<prod(target)
        # bilinear stencils inside the detector: about the (nx − 1)(ny − 1) cells between its pixel centres
        @test (nx-1)*(ny-1)-4<=count(!iszero,w[1,1,:,:])<=nx*ny
        # the inverse rotation back onto the detector for the outputs
        back=PV._detector_resampling(config); @test back.target==(nx,ny) && back.source==target
        Tback=resample_image(a.temperature,back;logarithmic=true)
        @test maximum(abs.(Tback[:,2:end-1,2:end-1].-T[:,2:end-1,2:end-1]))<5.0   # twice interpolated, a few K
    end
end

@testset "Observer frame: axes and the field's components" begin
    @test observer_axes(ViewGeometry())==((0.0,0.0,1.0),(1.0,0.0,0.0),(0.0,1.0,0.0))
    for v in (ViewGeometry(0.6,0.0,:inclined),ViewGeometry(0.4,130.0,:inclined),ViewGeometry(0.8,270.0,:inclined))
        n,e1,e2=observer_axes(v); d(a,b)=sum(a.*b)
        @test collect(n)≈collect(view_direction(v)) && abs(d(n,e1))<1e-14 && abs(d(n,e2))<1e-14 && abs(d(e1,e2))<1e-14
        @test d(e1,e1)≈1 && d(e2,e2)≈1 && collect(e2)≈[n[2]*e1[3]-n[3]*e1[2],n[3]*e1[1]-n[1]*e1[3],n[1]*e1[2]-n[2]*e1[1]]
        @test abs(e1[2]*(1-n[1]^2)+n[1]*n[2]*e1[1])<1e-14 && e1[1]>0                   # e1 ∥ x̂ − (x̂·n) n
        # (Blos, Bhor, azi) and back
        axes=observer_axes(v);b=(0.03,-0.012,0.021);l,h,az=FFNOInversion.observer_field(axes,b...)
        @test collect(FFNOInversion.local_field(axes,l,h,az))≈collect(b) rtol=1e-13
        @test l≈d(n,b) && h≈sqrt(d(b,b)-l^2)
    end
    # μ = 1: Blos = Bz, azi from +x
    @test all(FFNOInversion.observer_field(observer_axes(ViewGeometry()),0.0,0.02,0.01).≈(0.01,0.02,pi/2))
end

"""The analytic fixture on columns along an inclined main view (frame = view), with a magnetic field and velocities,
and observer-frame controls with their regularization."""
function observer_frame_fixture(variables;frame=ViewGeometry(0.6,30.0,:inclined),regularize=(0,1,0,1,1,1,0))
    context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
    grid=Grid3D(VerticalAxis(:log10tau500,[-5.0,-3.0,-1.0]),[0.0,40e3],[0.0,40e3],frame,frame); shape=(3,2,2)
    f(g)=[g(k,i,j) for k in 1:3,i in 1:2,j in 1:2]
    B=MagneticField3D(f((k,i,j)->0.02+0.003k-0.002i),f((k,i,j)->-0.01+0.004j),f((k,i,j)->0.015+0.002k*i))
    a=Atmosphere3D(grid,fill(5000.0,shape),f((k,i,j)->300.0k),f((k,i,j)->-200.0i),f((k,i,j)->100.0j),fill(500.0,shape);magnetic_field=B)
    dist=distribute_atmosphere(Float64,a,context)
    wave=collect(range(656.27e-9,656.29e-9;length=3))
    ws=HybridForwardWorkspace(Float64,dist,wave,StokesSet(:I),1)
    pops=RootDistributedPopulationModel(CoupledAnalyticPopulation(),1)
    model=HybridForwardModel(pops,NonPRD(),MockIntensitySynthesizer(),IdentityObservation(),AnalyticFixtureEquilibrium(),CapabilityManifest())
    bounds=Dict(:temperature=>(3000.,8000.,1000.),:vlos=>(-2e4,2e4,1e3),:vx_sky=>(-2e4,2e4,1e3),:vy_sky=>(-2e4,2e4,1e3),
        :Blos=>(-0.5,0.5,0.01),:Bhor=>(0.0,0.5,0.01),:azi=>(-4.0,4.0,0.1))
    specs=map(variables) do v
        start=FFNOInversion._control_values(a,v)
        values=cat((start[[1,3],:,:].+(v===:temperature ? reshape([-200.,100.,-50.,150.],1,2,2) : 0.0))...;dims=1)
        values=reshape(values,2,2,2)
        lo,hi,s=bounds[v]
        ControlMapSpec(v,NodeField(values,[-5.,-1.]);lower=lo,upper=hi,scale=s)
    end
    layout=ControlMapLayout(specs...)
    forward!(ws,model,dist,context)
    observation=ObservationCube(SpectralCube(1.01 .*ws.output.data,wave,StokesSet(:I)),ones(size(ws.output.data)),ones(size(ws.output.data)))
    reg=RegularizationSpec(VerticalRegularizationSpec(regularize,1e-2,ntuple(_->1.,7)),
        Dict(:temperature=>0.1,:Blos=>1e-2,:vx_sky=>1e-3,:Bhor=>1e-2),Dict(:temperature=>1000.,:vlos=>1000.,:B=>0.1,:inc=>1.,:azi=>1.,
            :Blos=>0.1,:Bhor=>0.1,:vx_sky=>1000.),1)
    problem=DistributedInversionProblem(model,ws,dist,observation,reg,40e3,40e3,context;control_layout=layout,reference_id="observer-frame")
    (;problem,layout,context,atmosphere=a)
end

@testset "Observer frame: controls, their gradients and Jacobian products" begin
    for frame in (ViewGeometry(0.6,30.0,:inclined),ViewGeometry())
        f=observer_frame_fixture([:temperature,:vlos,:vx_sky,:Blos,:Bhor,:azi];frame)
        problem,layout,context=f.problem,f.layout,f.context
        p=initial_parameters(layout);rng=MersenneTwister(17)
        # the controls set their components and leave the others: move every node and read them back
        moved=p.+0.05 .*randn(rng,length(p)).*vcat([fill(s.scale,length(r)) for (s,r) in zip(layout.specs,layout.ranges)]...)
        apply_control_maps!(problem,layout,moved);a=problem.distributed.local_atmosphere
        for (spec,r) in zip(layout.specs,layout.ranges)
            expected=problem.control_reference[spec.variable].+expand_nodes(NodeField(reshape(moved[r],size(spec.initial)).-spec.initial,
                spec.nodes,spec.kind),problem.distributed.global_grid,problem.distributed.tile)
            @test FFNOInversion._control_values(a,spec.variable)≈clamp.(expected,spec.lower,spec.upper) rtol=1e-10 atol=1e-12
        end
        @test FFNOInversion._control_values(a,:vy_sky)≈FFNOInversion._control_values(f.atmosphere,:vy_sky) rtol=1e-10 atol=1e-9
        # the adjoint gradient against central differences, and the residual JVP against its VJP and differences
        x=scaled_parameters(layout,p);v=randn(rng,length(p));h=1e-6
        g=objective_gradient!(HybridAdjointObjectiveGradient(),problem,layout,p,context).gradient
        e(s)=evaluate_objective!(problem,layout,FFNOInversion._physical_from_scaled(layout,x.+s.*v),context).components.total
        fd=(e(h)-e(-h))/(2h)
        @test dot(g,v)≈fd rtol=1e-5
        linear=FFNOInversion.coupled_residual_linearization(problem,layout,p,context)
        w=randn(rng,length(linear.residual))
        @test dot(FFNOInversion.residual_jvp(linear,v),w)≈dot(v,FFNOInversion.residual_vjp(linear,w)) rtol=1e-10
        @test dot(2FFNOInversion.residual_vjp(linear,linear.residual),v)≈fd rtol=1e-5
    end
    # a control and a local component of the same vector are refused
    @test_throws ArgumentError FFNOInversion._check_velocity_controls([:vlos,:vx])
    @test_throws ArgumentError FFNOInversion._check_velocity_controls([:Blos,:Bz])
end

@testset "Observer frame: input datasets and outputs" begin
    mktempdir() do directory
        nx,ny=4,3;logtau=[-5.0,-3.0,-1.0];shape=(3,nx,ny);python(v)=permutedims(v,reverse(1:ndims(v)))
        main=ViewGeometry(0.5,180.0,:inclined);n,e1,e2=observer_axes(main)
        vlos=fill(1e3,shape);vsx=fill(-2e3,shape);blos=fill(0.03,shape);bhor=fill(0.02,shape);azi=fill(0.7,shape)
        h5open(joinpath(directory,"initial.h5"),"w") do f
            f["logtau_500"]=logtau
            for (name,v) in (("temperature",fill(5500.0,shape)),("vlos",vlos),("vx_sky",vsx),("vturb",fill(800.0,shape)),
                    ("Blos",blos),("Bhor",bhor),("azi",azi))
                f[name]=python(PV._with_time_zyx(v))
            end
        end
        cfg="""
mode = "forward"
[inputs]
initial_atmosphere_file = "$(joinpath(directory,"initial.h5"))"
[outputs]
synthesis_file = "$(joinpath(directory,"synthesis.h5"))"
atmosphere_file = "$(joinpath(directory,"atmosphere.h5"))"
[equilibrium]
backend = "HSEMHS"
model = "column_hse"
eos_table_file = "eos_table.h5"
[atmosphere]
storage_order = "python"
vz_positive = "down"
[atmosphere.datasets]
logtau500 = "logtau_500"
temperature = "temperature"
vturb = "vturb"
vlos = "vlos"
vx_sky = "vx_sky"
Blos = "Blos"
Bhor = "Bhor"
azi = "azi"
[[views]]
name = "limb"
mu = 0.5
azimuth_deg = 180.0
[grid]
dx_m = 40000.0
dy_m = 40000.0
[[regions]]
start_angstrom = 6562.4
step_angstrom = 0.1
count = 3
normalization = 1.0
psf_type = "none"
[physics]
redistribution = "non_prd"
[observation]
view = "limb"
"""
        path=joinpath(directory,"run.toml");write(path,cfg)
        config=FFNOInversion.load_expanded_config(path);a=read_inversion_inputs(config).atmosphere
        @test config.atmosphere.observer_velocity && config.atmosphere.observer_field
        @test a.grid.frame==main && a.grid.view==main
        # the local fields are the observer's components along n, e1, e2 (vz_positive does not touch vlos)
        @test all(a.vx.≈1e3*n[1]-2e3*e1[1]) && all(a.vz.≈1e3*n[3]-2e3*e1[3]) && all(a.vy.≈1e3*n[2]-2e3*e1[2])
        @test all(observer_velocity(a,:vlos).≈1e3) && all(observer_velocity(a,:vx_sky).≈-2e3) && all(abs.(observer_velocity(a,:vy_sky)).<1e-9)
        @test all(observer_field_component(a,:Blos).≈0.03) && all(observer_field_component(a,:Bhor).≈0.02) && all(observer_field_component(a,:azi).≈0.7)
        # local and observer sets together are refused
        bad=replace(cfg,"vlos = \"vlos\""=>"vlos = \"vlos\"\nvz = \"vlos\"")
        write(path,bad); @test_throws ArgumentError FFNOInversion.load_expanded_config(path)
        @test_throws ArgumentError PV._vector_datasets(Dict("vlos"=>"a","Blos"=>"b","Bhor"=>"c"))
        # the outputs carry the observer's components and frame
        h5open(joinpath(directory,"out.h5"),"w") do f
            PV._write_observer_frame(f,a)
            @test read(f["Blos"])[1,1,1,1]≈0.03 && read(f["vlos"])[1,1,1,1]≈1e3 && read(attributes(f)["observer_frame_mu"])==0.5
        end
    end
end
