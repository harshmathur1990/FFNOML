"""Quadrature weights for tabulated spectral transmission (wavelengths in metres)."""
function _spectral_quadrature(wave)
    length(wave)==1 && return [1.0]
    all(>(0),diff(wave)) || throw(ArgumentError("response wavelengths must strictly increase"))
    d=diff(wave);vcat(d[1]/2,(d[1:end-1].+d[2:end])./2,d[end]/2)
end

"""Linear map from intrinsic intensities to instrument wavelength samples.

`transmission` is (measured wavelength, intrinsic wavelength), before wavelength
quadrature and row normalisation: filters/file use it. `:fpi` takes the instrument
`profile` and `prefilter` of a STiC profile file (`stic_response`). No instrument is
associated with a particular opacity source.
"""
function spectral_response(intrinsic,measured;type=:none,fwhm_m=0.0,transmission=nothing,profile=nothing,prefilter=nothing)
    type in (:none,:gaussian,:fpi,:filters,:file) || throw(ArgumentError("unsupported spectral response $type"))
    all(isfinite,intrinsic) && all(isfinite,measured) && all(>(0),intrinsic) && all(>(0),measured) || throw(ArgumentError("invalid spectral coordinates"))
    if type===:fpi
        profile===nothing && throw(ArgumentError("the fpi response needs a STiC profile file (iprof, pref)"))
        return stic_response(intrinsic,measured,profile,prefilter)
    end
    q=_spectral_quadrature(intrinsic);m=length(measured);n=length(intrinsic);R=zeros(m,n)
    if type===:none
        for i in 1:m
            # (data on the grid itself: its ends may differ by the rounding of the two axes)
            intrinsic[1]*(1-1e-12)<=measured[i]<=intrinsic[end]*(1+1e-12) || throw(ArgumentError("measured wavelength is outside the intrinsic window"))
            if n==1;R[i,1]=1;continue;end
            j=clamp(searchsortedlast(intrinsic,measured[i]),1,n-1);w=clamp((measured[i]-intrinsic[j])/(intrinsic[j+1]-intrinsic[j]),0,1)
            R[i,j]=1-w;R[i,j+1]=w
        end
        return R
    elseif transmission!==nothing
        size(transmission)==size(R) || throw(DimensionMismatch("transmission must be measured × intrinsic wavelength"))
        R.=transmission
    elseif type===:gaussian
        isfinite(fwhm_m) && fwhm_m>0 || throw(ArgumentError("Gaussian response needs positive fwhm_m"))
        R.=exp.(-4log(2).*((reshape(intrinsic,1,:).-measured)./fwhm_m).^2)
    else
        throw(ArgumentError("$type response requires tabulated transmission"))
    end
    all(isfinite,R) && all(>=(0),R) || throw(ArgumentError("transmissions must be finite and nonnegative"))
    R .*=transpose(q);s=sum(R;dims=2)
    all(>(0),s) || throw(ArgumentError("response has no support on the intrinsic window"))
    R./s
end

"""
STiC's `fpi` response (its src/fpi.cc) as a (measured, intrinsic) matrix: the spectrum times the prefilter, convolved
with the tabulated instrument profile, divided by the prefilter again. `profile` is sampled with the step of the
(uniform) intrinsic grid, centred, its last point dropped when their number is even, and normalised to unit sum; it ends
where its table does. Beyond the window the first and last points are repeated. `prefilter` = (centre [m], FWHM [m],
number of cavities): 1 / (1 + (2 (λ - centre) / FWHM)^(2 cavities)). A measured wavelength between two grid points takes
the linear interpolation of their responses (STiC's are on the grid).
"""
function stic_response(intrinsic,measured,profile,prefilter)
    n=length(intrinsic);n>=2 || throw(ArgumentError("the fpi response needs a grid of wavelengths"))
    step=(intrinsic[end]-intrinsic[1])/(n-1)
    all(i->abs(intrinsic[i]-intrinsic[1]-(i-1)*step)<=1e-3step,1:n) ||
        throw(ArgumentError("the fpi response convolves on a uniform wavelength grid"))
    all(isfinite,profile) && all(>=(0),profile) && !isempty(profile) || throw(ArgumentError("the fpi profile must be finite and nonnegative"))
    np=length(profile)-iseven(length(profile));total=sum(@view profile[1:np])
    total>0 || throw(ArgumentError("the fpi profile is empty"))
    centre,fwhm,cavities=prefilter
    isfinite(centre) && isfinite(cavities) && fwhm>0 && cavities>0 || throw(ArgumentError("invalid prefilter (centre, FWHM, cavities) = $prefilter"))
    pref=[1/(1+((2(λ-centre)/fwhm)^2)^cavities) for λ in intrinsic];c=np÷2
    R=zeros(length(measured),n)
    for (i,λ) in enumerate(measured)
        x=(λ-intrinsic[1])/step;-1e-3<=x<=n-1+1e-3 || throw(ArgumentError("measured wavelength is outside the intrinsic window"))
        x=abs(x-round(x))<=1e-3 ? round(x) : x
        k0=clamp(floor(Int,x),0,n-2)
        for (k,w) in ((k0,1-(x-k0)),(k0+1,x-k0))
            w==0 && continue
            for j in 0:np-1                            # the convolution: profile point j weights the grid point k - (j - c)
                l=clamp(k-(j-c),0,n-1)
                R[i,l+1]+=w*profile[j+1]/total*pref[l+1]/pref[k+1]
            end
        end
    end
    R
end

"""The instrument profile and the prefilter (centre [m, air], FWHM [m], cavities) of a STiC profile file (NetCDF-4:
`iprof`, and `pref` = centre [Å, air], FWHM [Å], cavities), as its `region` lines name them."""
function read_stic_profile(path)
    h5open(path,"r") do f
        haskey(f,"iprof") && haskey(f,"pref") || throw(ArgumentError("$path: a STiC fpi profile file holds iprof and pref"))
        p=vec(Float64.(read(f["pref"])));length(p)==3 || throw(ArgumentError("$path: pref must be (centre, FWHM, cavities)"))
        vec(Float64.(read(f["iprof"]))),(p[1]*1e-10,p[2]*1e-10,p[3])
    end
end

"""A normalised 2-D sky-plane PSF; file kernels may be nonseparable."""
function camera_psf(raw,pixel_m)
    typ=Symbol(get(raw,"psf","none"))
    typ===:none && return ones(1,1)
    if typ===:file
        kernel=h5open(raw["psf_file"],"r") do f; Float64.(read(f["kernel"]));end
        get(raw,"storage_order","python")=="python" && (kernel=permutedims(kernel))
    elseif typ===:gaussian
        fx=Float64(get(raw,"fwhm_x_m",get(raw,"fwhm_m",0.0)));fy=Float64(get(raw,"fwhm_y_m",fx))
        fx>0 && fy>0 || throw(ArgumentError("sky Gaussian FWHM must be positive"))
        r=ceil(Int,4max(fx,fy)/2.35482/pixel_m);angle=Float64(get(raw,"psf_angle_deg",0.0))
        kernel=[begin u=(i*cosd(angle)+j*sind(angle))*pixel_m;v=(-i*sind(angle)+j*cosd(angle))*pixel_m
            exp(-4log(2)*((u/fx)^2+(v/fy)^2)) end for i in -r:r,j in -r:r]
    elseif typ===:airy
        λ=Float64(raw["wavelength_m"]);aperture=Float64(raw["aperture_m"]);distance=Float64(raw["observer_distance_m"])
        λ>0 && aperture>0 && distance>0 || throw(ArgumentError("invalid Airy parameters"))
        lobes=Float64(get(raw,"airy_radius_lambdad",4.0));lobes>0 || throw(ArgumentError("Airy truncation radius must be positive"))
        radius=ceil(Int,lobes*λ*distance/aperture/pixel_m)
        # J1 integral representation, trapezoidal quadrature on a smooth periodic
        # integrand. This avoids a new special-function package dependency.
        besselj1(x)=sum(cos(t-x*sin(t)) for t in range(0,2pi;length=513)[1:end-1])/512
        kernel=[begin x=pi*aperture*hypot(i,j)*pixel_m/(λ*distance)
            x==0 ? 1.0 : (2besselj1(x)/x)^2 end for i in -radius:radius,j in -radius:radius]
    else
        throw(ArgumentError("unknown sky PSF $typ"))
    end
    ndims(kernel)==2 && all(isodd,size(kernel)) && all(isfinite,kernel) && all(>=(0),kernel) && sum(kernel)>0 || throw(ArgumentError("PSF must be a finite nonnegative odd-sized 2-D kernel"))
    kernel./sum(kernel)
end

"""The edge normalisation of the nonperiodic PSF on an nx × ny sky grid: the kernel weight inside the grid."""
function _psf_norm(kernel,nx,ny)
    rx,ry=(size(kernel).-1).÷2
    [sum(kernel[u+rx+1,v+ry+1] for u in -rx:rx,v in -ry:ry if 1<=i+u<=nx && 1<=j+v<=ny) for i in 1:nx,j in 1:ny]
end
# Nonperiodic, edge-normalised convolution, in place. The transpose scatters the identical weights.
function _sky_psf!(out,input,kernel,norm;transpose=false)
    if size(kernel)==(1,1);copyto!(out,input);return out;end
    fill!(out,0);rx,ry=(size(kernel).-1).÷2;nx,ny=size(input)[3:4]
    Threads.@threads for l in axes(input,1)
        @inbounds for s in axes(input,2),j in 1:ny,i in 1:nx
            for v in -ry:ry,u in -rx:rx
                1<=i+u<=nx && 1<=j+v<=ny || continue
                w=kernel[u+rx+1,v+ry+1]/norm[i,j]
                if transpose;out[l,s,i+u,j+v]+=w*input[l,s,i,j]
                else;out[l,s,i,j]+=w*input[l,s,i+u,j+v];end
            end
        end
    end
    out
end
_sky_psf(input,kernel;transpose=false)=_sky_psf!(zeros(eltype(input),size(input)),input,kernel,
    _psf_norm(kernel,size(input,3),size(input,4));transpose)

"""A dataset's work arrays and PSF normalisation, allocated once with the dataset."""
struct CameraDatasetWork
    source::Array{Float64,4}      # the selected intrinsic wavelengths, scaled (nλ, Stokes, nx, ny)
    spectral::Array{Float64,4}    # after the spectral response (measured, Stokes, nx, ny)
    sky::Array{Float64,4}         # on the (fine) sky grid
    psf::Array{Float64,4}
    image::Array{Float64,4}       # the dataset's detector image
    seed::Array{Float64,4}        # the adjoint's detector cotangent, turned back from the camera's Q/U axes
    norm::Matrix{Float64}         # PSF edge normalisation on the sky grid
end
"""A dataset of the camera operator: a Cartesian camera (`CameraDataset`) or a spherical view's detector
(`SphericalCameraDataset`, SphericalRuntime.jl)."""
abstract type AbstractCameraDataset end
struct CameraDataset <: AbstractCameraDataset
    name::String
    view_index::Int
    wavelength_indices::Vector{Int}
    response::Matrix{Float64}
    camera::CameraMap # fine sky grid; pixel integration happens after the PSF
    kernel::Matrix{Float64}
    integration::Int
    measured_m::Vector{Float64}
    scale::Vector{Float64}
    halo::Tuple{Int,Int}
    stokes::StokesSet             # the Stokes axis of the intrinsic cube and of the image
    work::CameraDatasetWork
end
CameraDataset(args::Vararg{Any,9};stokes=StokesSet(:I))=CameraDataset(args...,(0,0);stokes)
function CameraDataset(name,view_index,wavelength_indices,response,camera,kernel,integration,measured_m,scale,halo::Tuple{Int,Int};
        stokes=StokesSet(:I))
    nx,ny=camera.input_shape;sx,sy=camera.output_shape;m=size(response,1);k=integration;S=length(stokes.components)
    shape=(m,S,(sx-2halo[1])÷k,(sy-2halo[2])÷k)
    work=CameraDatasetWork(zeros(length(wavelength_indices),S,nx,ny),zeros(m,S,nx,ny),zeros(m,S,sx,sy),zeros(m,S,sx,sy),
        zeros(shape),zeros(shape),_psf_norm(kernel,sx,sy))
    CameraDataset(name,view_index,wavelength_indices,response,camera,kernel,integration,measured_m,scale,halo,stokes,work)
end
_dataset_shape(d::CameraDataset)=(length(d.measured_m),length(d.stokes.components),
    (d.camera.output_shape[1]-2d.halo[1])÷d.integration,(d.camera.output_shape[2]-2d.halo[2])÷d.integration)
"""The dataset's detector image of the intrinsic cube `input`, into `d.work.image` (returned): every Stokes parameter
through the same spectral response, camera map, PSF and pixel integration, then Q and U turned to the camera's axes
(roll and flip, `camera_stokes!`; they commute with the rest, which acts on each parameter alone)."""
function _dataset_forward!(d,input)
    w=d.work;k=d.integration
    @inbounds for j in axes(w.source,4),i in axes(w.source,3),s in axes(w.source,2),(q,index) in enumerate(d.wavelength_indices)
        w.source[q,s,i,j]=input[index,s,i,j]*d.scale[q]
    end
    mul!(reshape(w.spectral,size(d.response,1),:),d.response,reshape(w.source,size(w.source,1),:))
    camera_apply!(w.sky,d.camera,w.spectral);_sky_psf!(w.psf,w.sky,d.kernel,w.norm)
    out=w.image
    @inbounds for j in axes(out,4),i in axes(out,3),s in axes(out,2),l in axes(out,1)
        acc=0.0
        for b in d.halo[2]+(j-1)*k+1:d.halo[2]+j*k,a in d.halo[1]+(i-1)*k+1:d.halo[1]+i*k;acc+=w.psf[l,s,a,b];end
        out[l,s,i,j]=acc/k^2
    end
    camera_stokes!(out,d.stokes,d.camera.geometry)
end
"""out += the transpose of the dataset's operator applied to its detector cotangent `seed`."""
function _dataset_adjoint!(out,d,seed)
    w=d.work;k=d.integration;fill!(w.psf,0)
    seed=camera_stokes_adjoint!(copyto!(w.seed,seed),d.stokes,d.camera.geometry)
    @inbounds for j in axes(seed,4),i in axes(seed,3),s in axes(seed,2),l in axes(seed,1)
        v=seed[l,s,i,j]/k^2
        for b in d.halo[2]+(j-1)*k+1:d.halo[2]+j*k,a in d.halo[1]+(i-1)*k+1:d.halo[1]+i*k;w.psf[l,s,a,b]=v;end
    end
    _sky_psf!(w.sky,w.psf,d.kernel,w.norm;transpose=true);camera_adjoint!(w.spectral,d.camera,w.sky)
    mul!(reshape(w.source,size(w.source,1),:),transpose(d.response),reshape(w.spectral,size(d.response,1),:))
    @inbounds for j in axes(w.source,4),i in axes(w.source,3),s in axes(w.source,2),(q,index) in enumerate(d.wavelength_indices)
        out[index,s,i,j]+=w.source[q,s,i,j]*d.scale[q]
    end
    out
end
_dataset_forward(d,input)=copy(_dataset_forward!(d,input))
_dataset_adjoint(d,seed,input_shape)=_dataset_adjoint!(zeros(eltype(seed),input_shape),d,seed)

"""The pixels of a dataset that enter the objective: every pixel whose PSF support lies inside the camera's coverage."""
_dataset_valid(d::CameraDataset)=_detector_coverage(d).>=1-1e-8
"""Bytes of a dataset's buffers (logged)."""
_dataset_bytes(d::CameraDataset)=sum(sizeof(getfield(d.work,f)) for f in fieldnames(CameraDatasetWork))+sizeof(d.camera.weights.nzval)+
    sizeof(d.camera.weights.rowval)

"""Camera residuals packed into a padded cube on the MPI atmosphere tiling.

Padding has zero observation weights. It is an internal transport layout, never
an instrument image or a wavelength coordinate. Output files unpack datasets.
"""
function _detector_coverage(d::CameraDataset)
    raw=reshape(d.camera.coverage,1,1,d.camera.output_shape...)
    fine=_sky_psf!(zeros(size(raw)),raw,d.kernel,d.work.norm);k=d.integration;shape=_dataset_shape(d)
    [sum(@view(fine[1,1,d.halo[1]+(i-1)*k+1:d.halo[1]+i*k,d.halo[2]+(j-1)*k+1:d.halo[2]+j*k]))/k^2
        for i in 1:shape[3],j in 1:shape[4]]
end

"""The root's gathered intrinsic cube, packed output and their cotangents, and one MPI tile buffer: allocated on the
first evaluation (on the root only for the global arrays) and reused."""
mutable struct CameraObservationWork
    gathered::Array{Float64,4}
    packed::Array{Float64,4}
    inputbar::Array{Float64,4}
    packedbar::Array{Float64,4}
    scratch::Vector{Float64}
end
struct CameraObservation <: AbstractObservationModel
    datasets::Vector{AbstractCameraDataset}
    ranges::Vector{UnitRange{Int}}
    packed_shape::NTuple{4,Int}
    input_shape::NTuple{4,Int}
    work::CameraObservationWork
    data_signature::String        # of the observed data the datasets fit (`_camera_data_signature`): part of a checkpoint's identity
end
function CameraObservation(datasets,input_shape;data_signature::AbstractString="")
    offset=0;ranges=UnitRange{Int}[]
    for d in datasets
        n=prod(_dataset_shape(d));push!(ranges,offset+1:offset+n);offset+=n
    end
    nx,ny=input_shape[3:4];empty4()=zeros(0,0,0,0)
    # the packed cube is a transport layout: its Stokes axis is the input's so that it carries the run's Stokes set
    S=input_shape[2]
    CameraObservation(datasets,ranges,(cld(offset,S*nx*ny),S,nx,ny),input_shape,
        CameraObservationWork(empty4(),empty4(),empty4(),empty4(),Float64[]),String(data_signature))
end
function _camera_forward!(out,model::CameraObservation,input)
    fill!(out,0)
    for (d,r) in zip(model.datasets,model.ranges);copyto!(out,first(r),_dataset_forward!(d,input),1,length(r));end
    out
end
function _camera_transpose!(out,model::CameraObservation,seed)
    fill!(out,0)
    for (d,r) in zip(model.datasets,model.ranges)
        _dataset_adjoint!(out,d,reshape(view(seed,r),_dataset_shape(d)))
    end
    out
end
_camera_forward(model::CameraObservation,input)=_camera_forward!(zeros(eltype(input),model.packed_shape),model,input)
_camera_transpose(model::CameraObservation,seed)=_camera_transpose!(zeros(eltype(seed),model.input_shape),model,seed)

"""`[spherical]` and `[spherical.box]`: the solar radius, ray step (nothing: min(dx, dy)), the memory ceiling per rank,
the work-unit size, and the box centre (HGS [deg], or HPC [arcsec] seen from the view `center_view`; `center_frame`
nothing when the TOML gives no box), rotation and, optionally, nx and ny. `file_box` is the box the initial atmosphere
file records (`load_config`); the two must agree where both are given. `samples`: `[outputs] spherical_samples`, every
ray sample written, refused above `max_sample_output_gib`. `reference`: the spherical view whose observer's frame the
velocity and field controls, inputs and outputs use (nothing: the main view's, the box's own axes when vertical)."""
struct SphericalConfig
    rsun_m::Float64
    max_step_m::Union{Nothing,Float64}
    max_ray_memory_gib::Float64
    work_unit_cells::Int
    center_frame::Union{Nothing,Symbol}
    center::NTuple{2,Float64}
    center_view::Union{Nothing,String}
    rotation_deg::Float64
    nx::Union{Nothing,Int}
    ny::Union{Nothing,Int}
    file_box::Union{Nothing,SphericalBox}
    samples::Bool
    max_sample_output_gib::Float64
    reference::Union{Nothing,String}
end

"""A spherical view's observer from the TOML (`observer_hgs`: lon_deg, lat_deg, distance_au or distance_m), or nothing
when its datasets' FITS headers give it."""
struct SphericalViewConfig
    observer::Union{Nothing,NTuple{3,Float64}}       # lon [deg], lat [deg], distance [m]
end

"""The views of a run: `views[1]` is the main view (`[observation] view`, by default the normal view, μ = 1): the
observation file is fitted on it and the outputs' root holds it. Then the other Cartesian views (the normal view among
them when it is fitted or written), then the spherical ones (`spherical_views`, rays from an observer, docs/views.md;
`spherical` is `[spherical]`); the `[[datasets]]` fitted to them; `normal_output`: the main view's spectra and atmosphere
are written at the root (always for an inclined main view; for the normal view when the calculation uses it, else when
`[outputs] normal_view = true`); `main_columns`: on a log τ₅₀₀ or log m axis the columns run along the main view's
lines of sight (`[atmosphere] columns = "main"`, the default), else they stay vertical (`"normal"`)."""
struct MultiCameraConfig
    line_names::Vector{String}
    view_names::Vector{String}          # the main view, the other Cartesian views, then the spherical ones
    views::Vector{ViewGeometry}         # the main and the other Cartesian views (view_names[1:length(views)])
    datasets::Vector{Dict{String,Any}}
    ray_z_m::Union{Nothing,Vector{Float64}}
    base_directory::String
    normal_output::Bool
    spherical_views::Vector{SphericalViewConfig}   # view_names[length(views)+1:end]
    spherical::Union{Nothing,SphericalConfig}
    main_columns::Bool
    geometry::Union{Nothing,ObservationGeometry}   # the observation file's pixels and rotation (`_main_view_geometry`)
end
"""The configuration with another `[spherical]` (with the box of the initial atmosphere file, `_spherical_file_box`)."""
_with_spherical(mc::MultiCameraConfig,spherical)=MultiCameraConfig(mc.line_names,mc.view_names,mc.views,mc.datasets,
    mc.ray_z_m,mc.base_directory,mc.normal_output,mc.spherical_views,spherical,mc.main_columns,mc.geometry)
const NORMAL_VIEW="normal"
"""The main view of a run (`[observation] view`): the normal view without `[[views]]`."""
primary_view(mc)=mc===nothing ? ViewGeometry() : mc.views[1]
"""The view along which the atmosphere's columns run: the main view on a log τ₅₀₀ or log m axis (the nodes and the
equilibrium then follow its lines of sight, as HSEMHS's footprint grid) unless `[atmosphere] columns = "normal"`, else
vertical (a z axis: HSEMHS's height modes solve on (x, y, z) whatever the view)."""
column_view(mc,vertical_coordinate::Symbol)=vertical_coordinate===:z_m || mc===nothing || !mc.main_columns ? ViewGeometry() :
    primary_view(mc)
"""True when some view is sampled along rays through the columns (any view but the columns' own)."""
has_ray_views(mc,vertical_coordinate::Symbol)=mc!==nothing && any(!=(column_view(mc,vertical_coordinate)),mc.views)
"""True when the run computes views besides its main view."""
has_inclined_views(mc)=mc!==nothing && length(mc.views)>1
"""True when the run has spherical views (docs/views.md)."""
has_spherical_views(mc)=mc!==nothing && !isempty(mc.spherical_views)
"""True when the run fits camera datasets."""
has_datasets(mc)=mc!==nothing && !isempty(mc.datasets)
