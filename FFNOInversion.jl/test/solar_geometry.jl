using Test
using HDF5
import FFNOInversion as SG

# Spherical geometry, Phase 1 (docs/views.md): frames, WCS and the STG box against
# SunPy and astropy.wcs (test/data/solar_geometry_fixtures.h5, made by test/scripts/make_geometry_fixtures.py), the
# round-off identities of the geometry, and the planar limit as a convergence test.

const GEOMETRY_FIXTURES = joinpath(@__DIR__, "data", "solar_geometry_fixtures.h5")
_header(g) = Dict{String,Any}(k => v isa AbstractString ? String(v) : v for (k, v) in attrs(g["header"]))
_rows(a) = [a[:, i] for i in axes(a, 2)]
_v(a) = (Float64(a[1]), Float64(a[2]), Float64(a[3]))
_angle_between(a, b) = SG._angle(_v(a), _v(b))
_sv(lon_deg, lat_deg) = SG.sphere_vector(deg2rad(lon_deg), deg2rad(lat_deg))

"""HGS point [m] where the line of sight (Tx, Ty) [arcsec] first meets the photosphere, in 256-bit arithmetic: the
near root of |O + t d̂| = R in HCC, then HCC → HGS."""
function _surface_reference(o, tx_arcsec, ty_arcsec)
    setprecision(BigFloat, 256) do
        D = big(o.distance_m); R = big(SG.SOLAR_RADIUS_M); a = big(pi) / (180 * 3600)
        tx = big(tx_arcsec) * a; ty = big(ty_arcsec) * a
        d = (cos(ty) * sin(tx), sin(ty), -cos(ty) * cos(tx)); od = D * d[3]
        t = -od - sqrt(od^2 - (D^2 - R^2)); P = (t * d[1], t * d[2], D + t * d[3])
        L = big(o.lon); B = big(o.lat)
        z = (cos(B) * cos(L), cos(B) * sin(L), sin(B)); x = (-sin(L), cos(L), big(0))
        y = (z[2] * x[3] - z[3] * x[2], z[3] * x[1] - z[1] * x[3], z[1] * x[2] - z[2] * x[1])
        Float64.(P[1] .* x .+ P[2] .* y .+ P[3] .* z)
    end
end

@testset "solar geometry: frames against SunPy" begin
    h5open(GEOMETRY_FIXTURES) do f
        @test attrs(f)["rsun_m"] == SG.SOLAR_RADIUS_M
        for name in keys(f["frames"])
            g = f["frames/$name"]; a = attrs(g)
            o = SG.SolarObserver(lon_deg=a["lon_deg"], lat_deg=a["lat_deg"], distance_m=a["distance_m"])
            hgs = read(g["hgs"]); hcc = read(g["hcc"]); hpc = read(g["hpc"])
            for i in axes(hgs, 2)
                p = SG.hgs_cartesian(deg2rad(hgs[1, i]), deg2rad(hgs[2, i]), hgs[3, i])
                q = SG.hgs_to_hcc(o, p)
                @test maximum(abs.(q .- _v(hcc[:, i]))) < 1e-3
                @test maximum(abs.(SG.hcc_to_hgs(o, q) .- p)) < 1e-3
                tx, ty, d = SG.hcc_to_hpc(o, q)
                @test abs(tx / SG.ARCSEC - hpc[1, i]) < 1e-9 && abs(ty / SG.ARCSEC - hpc[2, i]) < 1e-9
                @test abs(d - hpc[3, i]) < 1e-3
            end
            # lines of sight onto the photosphere: to 1e-5 m of a 256-bit reference. SunPy's near root solves the
            # quadratic in D, which cancels for D ≫ R and carries up to ~2 cm of round-off itself, so SunPy is
            # checked only at that level.
            los = read(g["surface_hpc"]); hit = read(g["surface_hgs"])
            for i in axes(los, 2)
                p = SG.hpc_to_hgs_surface(o, los[1, i] * SG.ARCSEC, los[2, i] * SG.ARCSEC)
                q = SG.hgs_cartesian(deg2rad(hit[1, i]), deg2rad(hit[2, i]), hit[3, i])
                @test maximum(abs.(p .- _surface_reference(o, los[1, i], los[2, i]))) < 1e-5
                @test maximum(abs.(p .- q)) < 0.05
            end
            @test SG.hpc_to_hgs_surface(o, 0.0, 1.01 * asin(SG.SOLAR_RADIUS_M / o.distance_m)) === nothing
        end
    end
end

@testset "solar geometry: detector TAN WCS against astropy.wcs" begin
    h5open(GEOMETRY_FIXTURES) do f
        for name in keys(f["tan"])
            g = f["tan/$name"]; w = SG.ZenithalWCS(_header(g)); pix = read(g["pix"]); world = read(g["world_deg"])
            @test w.projection === :TAN && w.frame === :hpc
            for i in axes(pix, 2)
                tx, ty = SG.pixel_to_world(w, pix[1, i], pix[2, i])
                # astropy gives longitudes in [0°, 360°), these are in (−180°, 180°]
                @test abs(rem(rad2deg(tx) - world[1, i], 360, RoundNearest)) * 3600 < 1e-9
                @test abs(rad2deg(ty) - world[2, i]) * 3600 < 1e-9
                p1, p2 = SG.world_to_pixel(w, tx, ty)
                @test abs(p1 - pix[1, i]) < 1e-9 && abs(p2 - pix[2, i]) < 1e-9
            end
        end
        h = _header(f["tan/0"])
        @test_throws ArgumentError SG.ZenithalWCS(merge(h, Dict("PV2_1" => 0.0)))
        @test_throws ArgumentError SG.ZenithalWCS(merge(h, Dict("LONPOLE" => 0.0)))
        @test_throws ArgumentError SG.ZenithalWCS(merge(h, Dict("CTYPE1" => "HPLN-SIN", "CTYPE2" => "HPLT-SIN")))
    end
end

@testset "solar geometry: the STG box against astropy.wcs" begin
    h5open(GEOMETRY_FIXTURES) do f
        for name in keys(f["stg"])
            g = f["stg/$name"]; a = attrs(g); header = _header(g)
            pix = read(g["pix"]); world = read(g["world_deg"])
            box = SG.SphericalBox(deg2rad(a["lon_deg"]), deg2rad(a["lat_deg"]); rotation=deg2rad(a["rotation_deg"]),
                dx_m=a["dx_m"], dy_m=a["dy_m"], nx=a["nx"], ny=a["ny"])
            w = SG.ZenithalWCS(header)
            # any header is read as FITS defines it
            for i in axes(pix, 2)
                @test _angle_between(_sv(world[1, i], world[2, i]), SG.sphere_vector(SG.pixel_to_world(w, pix[1, i],
                    pix[2, i])...)) < deg2rad(1e-9)
            end
            if haskey(a, "sheared")
                # CDELT + PC with dx ≠ dy under rotation: astropy's cells are not the box's (sheared, not orthogonal)
                mid = (w.crpix[1], w.crpix[2])
                e1 = SG._sub(SG.sphere_vector(SG.pixel_to_world(w, mid[1] + 1, mid[2])...), w.c)
                e2 = SG._sub(SG.sphere_vector(SG.pixel_to_world(w, mid[1], mid[2] + 1)...), w.c)
                @test abs(SG._dot(e1, e2)) / (SG._norm(e1) * SG._norm(e2)) > 0.1
                x, y = (pix[1, 1] - w.crpix[1]) * box.dx_m, (pix[2, 1] - w.crpix[2]) * box.dy_m
                @test _angle_between(_sv(world[1, 1], world[2, 1]), SG.box_direction(box, x, y)) > deg2rad(1e-3)
                continue
            end
            # the box's own header is the fixture's CD-matrix header, and the box map is astropy's
            bh = SG.box_wcs_header(box)
            for (k, v) in header
                @test v isa Number ? isapprox(bh[k], v; rtol=1e-14, atol=1e-12) : bh[k] == v
            end
            for i in axes(pix, 2)
                x, y = (pix[1, i] - w.crpix[1]) * box.dx_m, (pix[2, i] - w.crpix[2]) * box.dy_m
                @test _angle_between(_sv(world[1, i], world[2, i]), SG.box_direction(box, x, y)) < deg2rad(1e-9)
            end
            # cells orthogonal at the centre, with the nominal spacings, for any dx/dy and rotation (central
            # differences of the map over 10⁻³ of a cell, scaled to a cell)
            e1 = SG._scale(500.0, SG._sub(SG.box_point(box, 1e-3box.dx_m, 0.0, 0.0), SG.box_point(box, -1e-3box.dx_m, 0.0, 0.0)))
            e2 = SG._scale(500.0, SG._sub(SG.box_point(box, 0.0, 1e-3box.dy_m, 0.0), SG.box_point(box, 0.0, -1e-3box.dy_m, 0.0)))
            @test abs(SG._dot(e1, e2)) / (SG._norm(e1) * SG._norm(e2)) < 1e-6
            @test isapprox(SG._norm(e1), box.dx_m; rtol=1e-6) && isapprox(SG._norm(e2), box.dy_m; rtol=1e-6)
        end
    end
end

_boxes() = [SG.SphericalBox(deg2rad(lon), deg2rad(lat); rotation=deg2rad(rot), dx_m=dx, dy_m=dy, nx=64, ny=48)
            for (lon, lat, rot, dx, dy) in ((0.0, 0.0, 0.0, 48e3, 48e3), (20.0, -15.0, 30.0, 48e3, 96e3),
                (75.0, 10.0, 90.0, 150e3, 50e3), (45.0, 90.0, 0.0, 48e3, 48e3), (-120.0, -90.0, -135.0, 96e3, 48e3))]

@testset "solar geometry: box identities (round-off)" begin
    R = SG.SOLAR_RADIUS_M
    for box in _boxes(), (x, y) in ((0.0, 0.0), (1.3e6, -0.4e6), (-2.5e7, 3.1e7), (2e8, 1e8)), z in (-1e6, 0.0, 14e6)
        # round trip
        xb, yb, zb = SG.box_coordinates(box, SG.box_point(box, x, y, z))
        @test abs(xb - x) < 1e-12 * R && abs(yb - y) < 1e-12 * R && abs(zb - z) < 1e-12 * R
        # orthonormal, right-handed basis: x̂ × ŷ = r̂
        xh, yh, rh = SG.box_basis(box, x, y)
        @test all(v -> abs(SG._norm(v) - 1) < 1e-14, (xh, yh, rh))
        @test abs(SG._dot(xh, yh)) < 1e-14 && abs(SG._dot(xh, rh)) < 1e-14 && abs(SG._dot(yh, rh)) < 1e-14
        @test maximum(abs.(SG._cross(xh, yh) .- rh)) < 1e-14
        # |∂r̂/∂x| = |∂r̂/∂y| = 1/(R(1 + t²)), and the analytic derivatives against central differences
        dxr, dyr = SG.box_direction_derivatives(box, x, y)
        @test isapprox(SG._norm(dxr), 1 / (R * (1 + (x^2 + y^2) / (4R^2))); rtol=1e-14)
        h = 1e3
        fdx = SG._scale(1 / 2h, SG._sub(SG.box_direction(box, x + h, y), SG.box_direction(box, x - h, y)))
        fdy = SG._scale(1 / 2h, SG._sub(SG.box_direction(box, x, y + h), SG.box_direction(box, x, y - h)))
        @test SG._norm(SG._sub(fdx, dxr)) < 1e-6 * SG._norm(dxr) && SG._norm(SG._sub(fdy, dyr)) < 1e-6 * SG._norm(dyr)
        # distortion and scale
        @test SG.stg_distortion(box, x, y) ≈ 1 - SG.box_scale(box, x, y) atol = 1e-15
    end
    for box in _boxes()
        # exact centre: no singularity, r̂ = ĉ, basis = the box axes
        xh, yh, rh = SG.box_basis(box, 0.0, 0.0)
        @test rh == box.c && xh == box.xc && yh == box.yc && SG.stg_distortion(box, 0.0, 0.0) == 0
        @test all(isfinite, SG.box_coordinates(box, SG.box_point(box, 0.0, 0.0, 0.0)))
        # the geometry does not depend on the box size: a periodic copy is the same as a box twice as large
        big = SG.SphericalBox(box.lon, box.lat; rotation=box.rotation, dx_m=box.dx_m, dy_m=box.dy_m, nx=2box.nx,
            ny=2box.ny)
        p = SG.box_point(box, 1.5 * box.nx * box.dx_m, -0.7 * box.ny * box.dy_m, 3e6)
        @test SG.box_coordinates(big, p) == SG.box_coordinates(box, p)
    end
    # x̂ is local west at rotation 0: at the sub-observer point it is HCC +x, and for every rotation (x̂, ŷ) rotate
    o = SG.SolarObserver(lon_deg=12.0, lat_deg=-7.25)
    b0 = SG.SphericalBox(o.lon, o.lat; dx_m=48e3, dy_m=48e3, nx=8, ny=8)
    @test maximum(abs.(b0.xc .- o.x)) < 1e-15 && maximum(abs.(b0.yc .- o.y)) < 1e-15
    for rot in (30.0, 90.0, -135.0)
        b = SG.SphericalBox(o.lon, o.lat; rotation=deg2rad(rot), dx_m=48e3, dy_m=48e3, nx=8, ny=8)
        @test SG._dot(b.xc, b0.xc) ≈ cosd(rot) atol = 1e-15
        @test SG._dot(b.xc, b0.yc) ≈ sind(rot) atol = 1e-15
    end
    # HCC is right-handed
    @test maximum(abs.(SG._cross(o.x, o.y) .- o.z)) < 1e-15
end

@testset "solar geometry: box centre from HPC" begin
    o = SG.SolarObserver(lon_deg=0.0, lat_deg=7.25)
    p = SG.hgs_cartesian(deg2rad(25.0), deg2rad(-12.0), SG.SOLAR_RADIUS_M)
    tx, ty, _ = SG.hgs_to_hpc(o, p)
    box = SG.spherical_box_from_hpc(o, tx, ty; dx_m=48e3, dy_m=48e3, nx=8, ny=8)
    @test abs(rad2deg(box.lon) - 25) < 1e-9 && abs(rad2deg(box.lat) + 12) < 1e-9
    # the visible north pole, given in HPC, is refused with a pointer to the HGS form
    tx, ty, _ = SG.hgs_to_hpc(o, (0.0, 0.0, SG.SOLAR_RADIUS_M))
    err = try SG.spherical_box_from_hpc(o, tx, ty; dx_m=48e3, dy_m=48e3, nx=8, ny=8); nothing catch e; e end
    @test err isa ArgumentError && occursin("center_hgs_deg", err.msg)
    @test_throws ArgumentError SG.spherical_box_from_hpc(o, 0.0, 2000SG.ARCSEC; dx_m=48e3, dy_m=48e3, nx=8, ny=8)
end

@testset "solar geometry: rays (round-off)" begin
    R = SG.SOLAR_RADIUS_M
    for o in (SG.SolarObserver(lon_deg=0.0, lat_deg=7.25), SG.SolarObserver(lon_deg=-50.0, lat_deg=-7.25,
              distance_m=0.3SG.ASTRONOMICAL_UNIT_M))
        O = SG._scale(o.distance_m, o.z); α = asin(R / o.distance_m)
        for (tx, ty) in ((0.0, 0.0), (0.3α, -0.5α), (-0.9α, 0.2α), (0.0, 0.999α))
            r = SG.SolarRay(o, tx, ty)
            # n̂ = −d̂, the closest approach is perpendicular to the ray, and the ray passes through the observer
            @test maximum(abs.(r.n .- SG.hcc_to_hgs(o, SG._scale(-1.0, SG.hpc_direction(tx, ty))))) < 1e-15
            @test abs(SG._dot(r.pca, r.n)) < 1e-12 * max(r.b, 1.0) + 1e-6
            @test SG._norm(SG._sub(SG.ray_point(r, SG._dot(O, r.n)), O)) < 1e-3
            # μ(s) = n̂·r̂ = s/|P(s)|
            for s in (0.9R, 0.1R, 1e3, -0.4R)
                P = SG.ray_point(r, s)
                @test isapprox(SG.ray_mu(r, s), SG._dot(r.n, SG._unit(P)); rtol=1e-12, atol=1e-12)
                @test isapprox(SG.ray_radius(r, s), SG._norm(P); rtol=1e-14)
            end
            # the line of sight hits the photosphere where hpc_to_hgs_surface says
            @test isapprox(SG._norm(SG.hpc_to_hgs_surface(o, tx, ty)), R; rtol=1e-14)
        end
    end
    # class boundaries at b = r_b, R and r_t
    rb, rt = R - 1e6, R + 14e6
    @test SG.ray_class(prevfloat(rb), rb, R, rt) === :deep && SG.ray_class(rb, rb, R, rt) === :grazing
    @test SG.ray_class(prevfloat(R), rb, R, rt) === :grazing && SG.ray_class(R, rb, R, rt) === :off_limb
    @test SG.ray_class(prevfloat(rt), rb, R, rt) === :off_limb && SG.ray_class(rt, rb, R, rt) === :miss
end

# a synthetic ray with impact parameter b, travelling along +z toward the observer
_ray(b) = SG.SolarRay((b, 0.0, 0.0), (0.0, 0.0, 1.0), b, 0.0, 0.0, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))

@testset "solar geometry: ray samples (round-off)" begin
    R = SG.SOLAR_RADIUS_M
    z = vcat(range(-1e6, 2e6; length=31), range(2.5e6, 14e6; length=24))
    radii = SG.shell_radii(z); nz = length(z); rb, rt = radii[1], radii[end]
    w = SG.RaySamples()
    for (b, max_step) in ((0.0, 48e3), (0.6R, 48e3), (0.995R, 24e3), (rb - 1.0, 48e3), (rb, 48e3),
                          (radii[5], 48e3), (0.5(radii[7] + radii[8]), 48e3), (R - 1.0, 96e3), (0.999R, Inf))
        r = _ray(b); class = SG.ray_class(b, rb, R, rt)
        SG.ray_samples!(w, r, radii; max_step_m=max_step); n = length(w)
        @test n > 0
        # strictly ordered, from the observer side
        @test all(diff(w.s) .< 0)
        # chords: from the top shell down to the bottom shell (deep) or through the whole chord (grazing)
        if class === :deep
            @test isapprox(w.s[1] - w.s[end], SG.chord_half_length(rt, b) - SG.chord_half_length(rb, b); rtol=1e-12)
            @test count(>(0), w.shell) == nz
        else
            @test isapprox(w.s[1] - w.s[end], 2SG.chord_half_length(rt, b); rtol=1e-12)
            j = searchsortedlast(radii, b)
            @test count(>(0), w.shell) == 2(nz - j) + (radii[j] == b)
            @test any(==(0.0), w.s)
        end
        # shell samples lie on their shell; every sample lies in its interval
        for i in 1:n
            ρ = SG.ray_radius(r, w.s[i])
            w.shell[i] > 0 && @test isapprox(ρ, radii[w.shell[i]]; rtol=1e-14)
            @test radii[w.lower[i]] - 1e-6 <= ρ <= radii[w.lower[i]+1] + 1e-6
        end
        # the horizontal step bound (great-circle distance at z = 0)
        isfinite(max_step) && @test all(R * SG._angle(SG.ray_point(r, w.s[i]), SG.ray_point(r, w.s[i+1])) <=
                                        max_step * (1 + 1e-12) for i in 1:n-1)
        # no allocation once the buffer has seen the ray
        @test (@allocated SG.ray_samples!(w, r, radii; max_step_m=max_step)) == 0
    end
    # masked classes give no samples
    @test length(SG.ray_samples!(w, _ray(R), radii; max_step_m=48e3)) == 0
    @test length(SG.ray_samples!(w, _ray(rt), radii; max_step_m=48e3)) == 0
    @test_throws ArgumentError SG.shell_radii([0.0, 1e6])
    @test_throws ArgumentError SG.shell_radii([-1e6, 1e6, 1e6, 2e6])
end

@testset "solar geometry: velocity sign and handedness" begin
    o = SG.SolarObserver(lon_deg=0.0, lat_deg=-7.25); R = SG.SOLAR_RADIUS_M
    # at disc centre an outward vz is v_los (positive toward the observer), as in the Cartesian code
    centre = SG.SphericalBox(o.lon, o.lat; dx_m=48e3, dy_m=48e3, nx=8, ny=8)
    tx, ty, _ = SG.hgs_to_hpc(o, SG.box_point(centre, 0.0, 0.0, 0.0)); r = SG.SolarRay(o, tx, ty)
    s = SG.chord_half_length(R, r.b)
    @test SG.ray_mu(r, s) ≈ 1 atol = 1e-15
    @test SG._dot(r.n, SG.box_basis(centre, 0.0, 0.0)[3]) ≈ 1 atol = 1e-15
    # elsewhere n̂·r̂ = μ; westward vx moves toward the observer on the east half of the disc, away on the west half
    for (lon, sign) in ((-40.0, 1), (40.0, -1))
        box = SG.SphericalBox(deg2rad(lon), deg2rad(10.0); dx_m=48e3, dy_m=48e3, nx=8, ny=8)
        tx, ty, _ = SG.hgs_to_hpc(o, SG.box_point(box, 0.0, 0.0, 0.0)); r = SG.SolarRay(o, tx, ty)
        s = SG.chord_half_length(R, r.b); P = SG.ray_point(r, s); x, y, _ = SG.box_coordinates(box, P)
        xh, _, rh = SG.box_basis(box, x, y)
        @test SG._dot(r.n, rh) ≈ SG.ray_mu(r, s) rtol = 1e-12
        @test sign * SG._dot(r.n, xh) > 0.1
    end
end

@testset "solar geometry: distortion over the rays, warnings" begin
    o = SG.SolarObserver(lon_deg=0.0, lat_deg=0.0); R = SG.SOLAR_RADIUS_M
    box = SG.SphericalBox(deg2rad(60.0), 0.0; dx_m=1e6, dy_m=1e6, nx=40, ny=40)
    radii = SG.shell_radii(range(-1e6, 14e6; length=16))
    rays = [SG.SolarRay(o, SG.hgs_to_hpc(o, SG.box_point(box, x, y, 14e6))[1:2]...)
            for x in (-20e6, 0.0, 20e6), y in (-20e6, 0.0, 20e6)]
    d = SG.geometry_distortion(box, rays, radii; max_step_m=1e6)
    # the rays reach beyond the box corners, so the distortion exceeds the corner value
    @test d > SG.stg_distortion(box, 20e6, 20e6)
    @test_logs (:info, r"distortion") SG.report_distortion(0.005)
    @test_logs (:warn, r"exceeds 1%") SG.report_distortion(0.02)
    @test_logs (:warn, r"STRONG WARNING.*5%") SG.report_distortion(0.06)
end

@testset "solar geometry: planar limit (convergence in L/R)" begin
    # Box, mesh and the observer's angle above the box fixed; R → ∞ with D = 2R. Sample positions and μ converge to
    # the planar reference geometry (each ray straight, with its own direction in the box frame at the centre).
    # The error is C (L + ℓ)/R, with ℓ = H tan θ the horizontal travel of the central ray.
    z = collect(range(-1e6, 14e6; length=16)); H = z[end] - z[1]; L = 4e6
    Rs = [1e9, 1e10, 1e11, 1e12, 1e13, 1e14]; errors = Float64[]; travel = 0.0
    for R in Rs
        o = SG.SolarObserver(0.0, 0.0, 2R); radii = SG.shell_radii(z, R)
        box = SG.SphericalBox(deg2rad(40.0), deg2rad(10.0); rsun_m=R, rotation=deg2rad(25.0), dx_m=L / 8, dy_m=L / 8,
            nx=8, ny=8)
        w = SG.RaySamples(); worst = 0.0
        for x in (-L / 2, 0.0, L / 2), y in (-L / 2, 0.0, L / 2)
            tx, ty, _ = SG.hgs_to_hpc(o, SG.box_point(box, x, y, z[end])); r = SG.SolarRay(o, tx, ty)
            SG.ray_samples!(w, r, radii; rsun=R, max_step_m=Inf)
            n = (SG._dot(r.n, box.xc), SG._dot(r.n, box.yc), SG._dot(r.n, box.c))
            x == y == 0 && (travel = H * hypot(n[1], n[2]) / n[3])
            x0, y0, z0 = SG.box_coordinates(box, SG.ray_point(r, w.s[1]))
            for (i, s) in enumerate(w.s)
                xs, ys, zs = SG.box_coordinates(box, SG.ray_point(r, s))
                xp = x0 + (zs - z0) * n[1] / n[3]; yp = y0 + (zs - z0) * n[2] / n[3]
                worst = max(worst, abs(xs - xp) / H, abs(ys - yp) / H, abs(SG.ray_mu(r, s) - n[3]))
            end
        end
        push!(errors, worst)
    end
    slope = -(log(errors[end]) - log(errors[2])) / (log(Rs[end]) - log(Rs[2]))
    coefficient = errors .* Rs ./ (L + travel)
    @info "planar limit" errors slope coefficient travel
    @test 0.9 <= slope <= 1.1
    # first order: the coefficient has converged, and it is of order one
    @test abs(coefficient[end] / coefficient[end-1] - 1) < 0.01
    @test coefficient[end] < 10
    @test errors[end] < 1e-5
end
