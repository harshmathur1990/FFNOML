# Fixtures of the spherical-view tests (spherical_views.jl, spherical_inversion.jl, the MPI workers): a gray opacity with its
# tangent and pullback, mesh fields with horizontal structure, detectors pointed at the box, a test view, and runs from TOML.
using Random
import FFNOInversion as SG

"""A gray opacity with its tangent and pullback: χ = κρ and S = T."""
struct _GrayViewOpacity <: SG.AbstractLineOpacityModel
    kappa::Float64
end
function SG.add_opacity_emissivity!(χ, η, m::_GrayViewOpacity, wavelength, a, x, y, populations=nothing)
    for k in axes(χ, 1), l in axes(χ, 2)
        c = m.kappa * a.rho[k, x, y]; χ[k, l] += c; η[k, l] += c * a.temperature[k, x, y]
    end
end
function SG.add_opacity_emissivity_jvp!(cd, ed, m::_GrayViewOpacity, wavelength, a, p, d, pd, x, y, lookup)
    for k in axes(cd, 1), l in axes(cd, 2)
        cd[k, l] += m.kappa * d.rho[k, x, y]
        ed[k, l] += m.kappa * (d.rho[k, x, y] * a.temperature[k, x, y] + a.rho[k, x, y] * d.temperature[k, x, y])
    end
end
function SG.add_opacity_emissivity_vjp!(bar, pbar, lookup, χb, ηb, m::_GrayViewOpacity, wavelength, a, x, y, p)
    for k in axes(χb, 1), l in axes(χb, 2)
        bar.rho[k, x, y] += m.kappa * (χb[k, l] + ηb[k, l] * a.temperature[k, x, y])
        bar.temperature[k, x, y] += m.kappa * a.rho[k, x, y] * ηb[k, l]
    end
end

const _VIEW_OBSERVER = SG.SolarObserver(lon_deg=0.0, lat_deg=0.0)
const _VR = SG.SOLAR_RADIUS_M

"""The fields of a mesh from functions of (x, y, z); a population array (or a Dict of them) of `levels` levels."""
function _view_fields(box, z; seed=1)
    rng = MersenneTwister(seed); X(i) = (i - (box.nx + 1) / 2) * box.dx_m; Y(j) = (j - (box.ny + 1) / 2) * box.dy_m
    g(f) = [f(X(i), Y(j), z[k]) for k in eachindex(z), i in 1:box.nx, j in 1:box.ny]
    L = box.nx * box.dx_m
    T = g((x, y, zz) -> 5000 + 1500exp(-zz / 6e5) + 300sin(2pi * x / L) * cos(2pi * y / L))
    ρ = g((x, y, zz) -> 1e-4exp(-zz / 1.5e5) * (1 + 0.2cos(2pi * x / L) * sin(2pi * y / L)))
    v(f) = g(f) .+ 50 .* randn(rng, length(z), box.nx, box.ny)
    (T=T, rho=ρ, vx=v((x, y, zz) -> 2e3sin(2pi * y / L)), vy=v((x, y, zz) -> -1e3cos(2pi * x / L)),
     vz=v((x, y, zz) -> 1.5e3), vturb=g((x, y, zz) -> 1e3 + 0.5zz / 1e3), pgas=1e9 .* ρ, ne=1e17 .* (ρ ./ 1e-4) .^ 0.8,
     populations=cat(1e16 .* ρ ./ 1e-4, 1e14 .* (ρ ./ 1e-4) .^ 1.1; dims=4))
end
_view_mesh(z, f; populations=f.populations) = SG.SphericalMeshAtmosphere(z, f.T, f.vx, f.vy, f.vz, f.vturb, f.pgas, f.rho,
    f.ne; populations)

"""The mesh with every field moved along the dual direction t by ε (positive fields multiplicatively)."""
function _moved_mesh(z, f, t, ε)
    e(x, d) = x .* exp.(ε .* d); l(x, d) = x .+ ε .* d
    SG.SphericalMeshAtmosphere(z, e(f.T, t.log_temperature), l(f.vx, t.vx), l(f.vy, t.vy), l(f.vz, t.vz),
        l(f.vturb, t.vturb), e(f.pgas, t.log_pgas), e(f.rho, t.log_rho), e(f.ne, t.log_ne);
        populations=e(f.populations, t.log_populations))
end
function _random_dual(m, rng)
    # velocities enter as λ(1 + v/c): the direction's velocities are large (300 km/s), so that a finite-difference step
    # of 1e-6 moves λ by 1e-9 of itself, which double precision resolves to 2e-7 (with 300 m/s it would be 2e-4)
    d = SG.SphericalMeshDual(m); s(x, a) = (x .= a .* randn(rng, size(x)))
    s(d.log_temperature, 0.05); s(d.vx, 3e5); s(d.vy, 3e5); s(d.vz, 3e5); s(d.vturb, 1e5); s(d.log_pgas, 0.05)
    s(d.log_rho, 0.05); s(d.log_ne, 0.05); s(d.log_populations, 0.1); d
end
_dot(a::SG.SphericalMeshDual, b::SG.SphericalMeshDual) = sum(sum(getfield(a, f) .* getfield(b, f)) for f in
    (:log_temperature, :vx, :vy, :vz, :vturb, :log_pgas, :log_rho, :log_ne, :log_populations))

_forward_allocations(I, rw, model, m, λ, incident, p) =
    @allocated SG.ray_forward!(I, rw, model, m, λ, incident; populations=p)

"""A ray through box point (x, y) at z = 0."""
_box_ray(box, x, y) = SG.SolarRay(_VIEW_OBSERVER, SG.hgs_to_hpc(_VIEW_OBSERVER, SG.box_point(box, x, y, 0.0))[1:2]...)

"""A detector of nx × ny pixels of `pixel_arcsec` pointed at the box centre, as a FITS header would give it."""
function _detector_at(box, nx, ny; pixel_arcsec=0.5, integration=2, halo=(0, 0), rotation_deg=0.0)
    tx, ty = SG.hgs_to_hpc(_VIEW_OBSERVER, SG.box_point(box, 0.0, 0.0, 0.0))[1:2]
    h = Dict{String,Any}("CTYPE1" => "HPLN-TAN", "CTYPE2" => "HPLT-TAN", "CUNIT1" => "arcsec", "CUNIT2" => "arcsec",
        "CRPIX1" => (nx + 1) / 2, "CRPIX2" => (ny + 1) / 2, "CRVAL1" => tx / SG.ARCSEC, "CRVAL2" => ty / SG.ARCSEC,
        "CDELT1" => pixel_arcsec, "CDELT2" => pixel_arcsec, "CROTA2" => rotation_deg)
    SG.SphericalDetector(SG.ZenithalWCS(h), nx, ny; integration, halo)
end

"""A view of one detector on a box at `lon_deg` from disc centre, its mesh, and gray + line datasets."""
function _test_view(; lon_deg=72.5, n=24, detector=12, size_cells=4, periodic=true, derivatives=true, seed=1,
                    context=SG.serial_context())
    box = SG.SphericalBox(deg2rad(lon_deg), 0.0; dx_m=4e5, dy_m=4e5, nx=n, ny=n)
    z = collect(range(-5e5, 2.5e6; length=31)); f = _view_fields(box, z; seed); m = _view_mesh(z, f)
    det = _detector_at(box, detector, detector)
    v = SG.SphericalView(_VIEW_OBSERVER, box, z, [det]; periodic=[periodic])
    line = SG.FFNOTransition(:H, 656.28e-9, 1, 2, 0.64, 1.67e-27, 0.0)
    model = SG.MixedIntensitySynthesizer([SG.OpacityContributor(_GrayViewOpacity(1 / (1e-4 * 1.5e5))),
        SG.OpacityContributor(line)])
    λ = collect(range(656.2e-9, 656.36e-9; length=5))
    R = SG.spectral_response(λ, [656.25e-9, 656.28e-9, 656.31e-9])     # three measured samples, interpolated
    ds = SG.SphericalRayDataset(model, λ, R, fill(1e-3, 5))
    e = SG.SphericalViewEngine(v, [ds], context; levels=2, hydrogen=false, derivatives, size_cells)
    (; box, z, f, m, v, ds, e, det)
end

_measured_arrays(t) = [zeros(SG.measured_length(t.ds), prod(SG.fine_shape(d))) for d in t.v.detectors]

# ---------------------------------------------------------------------------------------------------------------------
# Runs from TOML (spherical_views.jl, spherical_inversion.jl, the MPI workers)
# ---------------------------------------------------------------------------------------------------------------------

isdefined(Main, :SmoothMeshTestPopulations) || include(joinpath(@__DIR__, "population_mesh_fixtures.jl"))

"""A detector header of `nx` × `ny` pixels of `pixel` arcsec at HPC `center` [arcsec], with the observer."""
_detector_header(center, nx, ny; pixel=0.03, rotation=0.0, observer=(0.0, 0.0, SG.ASTRONOMICAL_UNIT_M)) =
    Dict{String,Any}("CTYPE1" => "HPLN-TAN", "CTYPE2" => "HPLT-TAN", "CUNIT1" => "arcsec", "CUNIT2" => "arcsec",
        "CRPIX1" => (nx + 1) / 2, "CRPIX2" => (ny + 1) / 2, "CRVAL1" => center[1], "CRVAL2" => center[2],
        "CDELT1" => pixel, "CDELT2" => pixel, "CROTA2" => rotation, "HGLN_OBS" => observer[1],
        "HGLT_OBS" => observer[2], "DSUN_OBS" => observer[3])
"""Writes a FITS image HDU of `nx` × `ny` with the header `h` (keys absent from h are not written)."""
function _write_fits(path, h, nx, ny)
    keys = collect(Base.keys(h)); SG.FITSIO.FITS(path, "w") do f
        write(f, zeros(Float32, nx, ny); header=SG.FITSIO.FITSHeader(keys, [h[k] for k in keys], fill("", length(keys))))
    end
    path
end

"""An initial atmosphere file that records only its box (what `load_config` reads; the tests pass the atmosphere)."""
_box_file(path, box) = (SG.HDF5.h5open(f -> SG.write_spherical_box!(f, box), path, "w"); path)
const _DOCUMENT_BOX = SG.SphericalBox(deg2rad(20), deg2rad(5); rotation=deg2rad(10), dx_m=4.8e4, dy_m=4.8e4, nx=12, ny=10)

"""A spherical run's TOML document (forward, normal + an inclined Cartesian view + a spherical view), as a Dict; its
initial atmosphere file records the box of [spherical.box], with 12 × 10 columns."""
function _spherical_document(dir, fits)
    doc = SG.TOML.parsefile(joinpath(@__DIR__, "..", "configs", "example_intensity_nonprd.toml"))
    foreach(k -> delete!(doc, k), ("regions", "view"))
    doc["inputs"]["initial_atmosphere_file"] = _box_file(joinpath(dir, "box_atmosphere.h5"), _DOCUMENT_BOX)
    doc["mode"] = "forward"; doc["observation"] = Dict("stokes" => ["I"]); doc["grid"] = Dict("dx_m" => 4.8e4, "dy_m" => 4.8e4)
    doc["equilibrium"]["eos_table_file"] = MESH_EOS_TABLE
    doc["lines"] = [Dict("name" => "ha", "start_angstrom" => 6562.6, "step_angstrom" => 0.05, "count" => 5,
        "normalization" => 1.0, "sources" => [Dict("mode" => "ffno")])]
    doc["views"] = [Dict{String,Any}("name" => "incl", "mu" => 0.8, "azimuth_deg" => 30.0),
        Dict{String,Any}("name" => "sun", "geometry" => "spherical")]
    doc["spherical"] = Dict("box" => Dict("center_hgs_deg" => [20.0, 5.0], "rotation_deg" => 10.0))
    doc["datasets"] = [Dict{String,Any}("name" => "disk", "view" => "sun", "lines" => ["ha"], "include_periodic_fill" => true,
        "wavelength_angstrom" => [6562.65, 6562.7, 6562.75], "spatial" => Dict{String,Any}("wcs_fits" => fits,
        "integration_subpixels" => 2, "psf" => "gaussian", "fwhm_arcsec" => 0.05))]
    doc["population"] = Dict{String,Any}("mesh" => Dict{String,Any}("bottom_m" => -1e6, "top_m" => 3e6, "spacing_m" => 2e4, "uniform_top_m" => 2e6,
        "stretch" => 1.05, "max_spacing_m" => 5e4))
    doc["parallel"] = Dict("enabled" => false, "threads_per_rank" => Threads.nthreads())
    doc["outputs"] = Dict{String,Any}("synthesis_file" => joinpath(dir, "out", "synthesis.h5"),
        "atmosphere_file" => joinpath(dir, "out", "atmosphere.h5"), "normal_view" => true)
    doc
end
_write_document(dir, name, doc) = (path = joinpath(dir, name); open(io -> SG.TOML.print(io, doc), path, "w"); path)
