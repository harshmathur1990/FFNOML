"""Quadrature weights for tabulated spectral transmission (wavelengths in metres)."""
function _spectral_quadrature(wave)
    length(wave)==1 && return [1.0]
    all(>(0),diff(wave)) || throw(ArgumentError("response wavelengths must strictly increase"))
    d=diff(wave);vcat(d[1]/2,(d[1:end-1].+d[2:end])./2,d[end]/2)
end

"""Linear map from intrinsic intensities to instrument wavelength samples.

`transmission` is (measured wavelength, intrinsic wavelength), before wavelength
quadrature and row normalisation. FPI/filters/file use measured transmissions;
FPI can alternatively use finesse and free_spectral_range_m. No instrument is
associated with a particular opacity source.
"""
function spectral_response(intrinsic,measured;type=:none,fwhm_m=0.0,transmission=nothing,
        finesse=0.0,free_spectral_range_m=0.0)
    type in (:none,:gaussian,:fpi,:filters,:file) || throw(ArgumentError("unsupported spectral response $type"))
    all(isfinite,intrinsic) && all(isfinite,measured) && all(>(0),intrinsic) && all(>(0),measured) || throw(ArgumentError("invalid spectral coordinates"))
    q=_spectral_quadrature(intrinsic);m=length(measured);n=length(intrinsic);R=zeros(m,n)
    if type===:none
        for i in 1:m
            intrinsic[1]<=measured[i]<=intrinsic[end] || throw(ArgumentError("measured wavelength is outside the intrinsic window"))
            if n==1;R[i,1]=1;continue;end
            j=clamp(searchsortedlast(intrinsic,measured[i]),1,n-1);w=(measured[i]-intrinsic[j])/(intrinsic[j+1]-intrinsic[j])
            R[i,j]=1-w;R[i,j+1]=w
        end
        return R
    elseif transmission!==nothing
        size(transmission)==size(R) || throw(DimensionMismatch("transmission must be measured × intrinsic wavelength"))
        R.=transmission
    elseif type===:gaussian
        isfinite(fwhm_m) && fwhm_m>0 || throw(ArgumentError("Gaussian response needs positive fwhm_m"))
        R.=exp.(-4log(2).*((reshape(intrinsic,1,:).-measured)./fwhm_m).^2)
    elseif type===:fpi
        finesse>0 && free_spectral_range_m>0 || throw(ArgumentError("FPI requires transmission or finesse and free_spectral_range_m"))
        R.=1 ./ (1 .+(2finesse/pi)^2 .* sinpi.((reshape(intrinsic,1,:).-measured)./free_spectral_range_m).^2)
    else
        throw(ArgumentError("$type response requires tabulated transmission"))
    end
    all(isfinite,R) && all(>=(0),R) || throw(ArgumentError("transmissions must be finite and nonnegative"))
    R .*=transpose(q);s=sum(R;dims=2)
    all(>(0),s) || throw(ArgumentError("response has no support on the intrinsic window"))
    R./s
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

# Nonperiodic, edge-normalised convolution. Transpose scatters the identical weights.
function _sky_psf(input,kernel;transpose=false)
    size(kernel)==(1,1) && return copy(input)
    out=zeros(eltype(input),size(input));rx,ry=(size(kernel).-1).÷2;nx,ny=size(input)[3:4]
    Threads.@threads for l in axes(input,1)
        for s in axes(input,2),j in 1:ny,i in 1:nx
            norm=sum(kernel[u+rx+1,v+ry+1] for u in -rx:rx,v in -ry:ry if 1<=i+u<=nx && 1<=j+v<=ny)
            for v in -ry:ry,u in -rx:rx
                1<=i+u<=nx && 1<=j+v<=ny || continue
                w=kernel[u+rx+1,v+ry+1]/norm
                if transpose;out[l,s,i+u,j+v]+=w*input[l,s,i,j]
                else;out[l,s,i,j]+=w*input[l,s,i+u,j+v];end
            end
        end
    end
    out
end

struct CameraDataset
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
end
CameraDataset(args::Vararg{Any,9})=CameraDataset(args...,(0,0))
_dataset_shape(d::CameraDataset)=(length(d.measured_m),1,(d.camera.output_shape[1]-2d.halo[1])÷d.integration,(d.camera.output_shape[2]-2d.halo[2])÷d.integration)
function _dataset_forward(d,input)
    source=input[d.wavelength_indices,:,:,:].*reshape(d.scale,:,1,1,1)
    spectral=reshape(d.response*reshape(source,size(source,1),:),size(d.response,1),size(source)[2:4]...)
    sky=_sky_psf(camera_apply(d.camera,spectral),d.kernel);k=d.integration
    k==1 && d.halo==(0,0) && return sky
    out=zeros(eltype(sky),_dataset_shape(d))
    for j in axes(out,4),i in axes(out,3),s in axes(out,2),l in axes(out,1)
        out[l,s,i,j]=sum(@view(sky[l,s,d.halo[1]+(i-1)*k+1:d.halo[1]+i*k,d.halo[2]+(j-1)*k+1:d.halo[2]+j*k]))/k^2
    end
    out
end
function _dataset_adjoint(d,seed,input_shape)
    k=d.integration;sky=zeros(eltype(seed),size(seed,1),size(seed,2),d.camera.output_shape...)
    for j in axes(seed,4),i in axes(seed,3)
        sky[:,:,d.halo[1]+(i-1)*k+1:d.halo[1]+i*k,d.halo[2]+(j-1)*k+1:d.halo[2]+j*k].=seed[:,:,i:i,j:j]./k^2
    end
    footprint=camera_adjoint(d.camera,_sky_psf(sky,d.kernel;transpose=true))
    spectral=reshape(transpose(d.response)*reshape(footprint,size(footprint,1),:),length(d.wavelength_indices),size(footprint)[2:4]...)
    out=zeros(eltype(seed),input_shape);out[d.wavelength_indices,:,:,:].=spectral.*reshape(d.scale,:,1,1,1);out
end

"""Camera residuals packed into a padded cube on the MPI atmosphere tiling.

Padding has zero observation weights. It is an internal transport layout, never
an instrument image or a wavelength coordinate. Output files unpack datasets.
"""
function _detector_coverage(d::CameraDataset)
    raw=reshape(d.camera.coverage,1,1,d.camera.output_shape...)
    fine=_sky_psf(raw,d.kernel);k=d.integration;shape=_dataset_shape(d)
    [sum(@view(fine[1,1,d.halo[1]+(i-1)*k+1:d.halo[1]+i*k,d.halo[2]+(j-1)*k+1:d.halo[2]+j*k]))/k^2
        for i in 1:shape[3],j in 1:shape[4]]
end

struct CameraObservation <: AbstractObservationModel
    datasets::Vector{CameraDataset}
    ranges::Vector{UnitRange{Int}}
    packed_shape::NTuple{4,Int}
    input_shape::NTuple{4,Int}
end
function CameraObservation(datasets,input_shape)
    offset=0;ranges=UnitRange{Int}[]
    for d in datasets
        n=prod(_dataset_shape(d));push!(ranges,offset+1:offset+n);offset+=n
    end
    nx,ny=input_shape[3:4];CameraObservation(datasets,ranges,(cld(offset,nx*ny),1,nx,ny),input_shape)
end
function _camera_forward(model::CameraObservation,input)
    out=zeros(eltype(input),model.packed_shape)
    for (d,r) in zip(model.datasets,model.ranges);out[r].=vec(_dataset_forward(d,input));end
    out
end
function _camera_transpose(model::CameraObservation,seed)
    out=zeros(eltype(seed),model.input_shape)
    for (d,r) in zip(model.datasets,model.ranges);out.+=_dataset_adjoint(d,reshape(seed[r],_dataset_shape(d)),model.input_shape);end
    out
end

struct MultiCameraConfig
    line_names::Vector{String}
    view_names::Vector{String}
    views::Vector{ViewGeometry}
    datasets::Vector{Dict{String,Any}}
    camera_output::Union{Nothing,Dict{String,Any}}
    ray_z_m::Union{Nothing,Vector{Float64}}
    base_directory::String
end
