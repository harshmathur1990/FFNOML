using Test, FFNOInversion, HDF5
import FFNOInversion as SG

# The wavelength zero of observed lines (src/WavelengthCheck.jl): warned of, never corrected.
@testset "wavelength zero: the shift of a line's core beyond the Sun's rotation" begin
    @test SG._line_core([1.0, 2.0, 4.0], (([1.0, 2.0, 4.0] .- 2.3) .^ 2)) ≈ 2.3          # uneven samples of a parabola
    @test SG._line_core([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) === nothing
    c = 299792458.0; wave(λ0) = (λ0 .+ collect(-1.2:0.1:1.2)) .* 1e-10
    mktempdir() do dir
        function observed(name, λ0, velocity, tx; mask=ones(25, 1, 4, 4))
            path = joinpath(dir, "$name.h5"); w = wave(λ0)
            h5open(path, "w") do f
                f["intensity"] = ones(4, 4, 25, 1, 1); f["wavelength_m"] = w
                for (k, v) in ("CTYPE1" => "HPLN-TAN", "CTYPE2" => "HPLT-TAN", "CUNIT1" => "arcsec", "CUNIT2" => "arcsec", "CRPIX1" => 2.5,
                        "CRPIX2" => 2.5, "CRVAL1" => tx, "CRVAL2" => 0.0, "CDELT1" => 0.1, "CDELT2" => 0.1, "HGLN_OBS" => 0.0,
                        "HGLT_OBS" => 0.0, "DSUN_OBS" => 1.496e11); attributes(f)[k] = v; end
            end
            I = repeat(1 .- 0.6 .* exp.(-((w .- λ0 * 1e-10 * (1 + velocity / c)) ./ 0.4e-10) .^ 2), 1, 1, 4, 4); I[mask.==0] .= 0
            Dict{String,Any}("name" => name, "observation" => Dict{String,Any}("file" => path, "scan" => 1, "x" => [1, 4], "y" => [1, 4],
                "rotation_m_s" => SG._rotation_velocity(SG.open_observation(path), 2.5, 2.5))),
                (intensity=I, mask=mask, wavelength=w)
        end
        shift(o) = SG._line_shift(o...).shift; warned(os...) = SG._check_line_shifts(first.(collect(os)), last.(collect(os)))
        west = SG.open_observation(first(observed("west", 6562.8, 0.0, 900.0))["observation"]["file"]); r = SG._rotation_velocity(west, 2.5, 2.5)
        @test 1850 < r < 1950                                       # receding at the west limb: 2.03 km/s at the equator × 900/960
        @test SG._rotation_velocity(SG.open_observation(first(observed("centre", 6562.8, 0.0, 0.0))["observation"]["file"]), 2.5, 2.5) ≈ 0 atol = 1
        @test abs(shift(observed("a", 6562.8, r, 900.0))) < 30       # rotation alone: no shift
        @test shift(observed("b", 6562.8, 9000.0, 0.0)) ≈ 9000 atol = 100
        mask = ones(25, 1, 4, 4); mask[3, 1, 2, 2] = 0; @test abs(shift(observed("m", 8542.09, 0.0, 0.0; mask))) < 30
        @test SG._line_shift(observed("n", 7000.0, 0.0, 0.0)...) === nothing                     # no line it knows
        @test_logs (:info, r"0\.\d+ km/s from") warned(observed("quiet", 6562.8, 400.0, 0.0))
        @test_logs (:warn, r"wavelength zero is probably off") warned(observed("red", 6562.8, 9000.0, 0.0))
        @test_logs (:info,) (:info,) (:warn, r"zeros differ by 2\.9") warned(observed("p", 6562.8, 1500.0, 0.0), observed("q", 8542.09, -1500.0, 0.0))
        o = observed("same", 6562.8, 9000.0, 0.0); before = deepcopy(last(o))
        @test_logs (:warn,) warned(o); @test last(o).wavelength == before.wavelength && last(o).intensity == before.intensity
        # [physics] line_center: MULTI3D-made data put each line at its atom file's wavelength (Hα 6562.96 Å, Ca II 8542.06 Å)
        atoms = joinpath(get(ENV, "FFNO_ATOM_DIR", joinpath(@__DIR__, "..", "..", "inputs", "atoms")))
        lines = ffno_atom_lines(Dict(:H => joinpath(atoms, "atom.h6_tiago2.yaml"), :CA => joinpath(atoms, "atom.ca2.yaml")))
        ha = 10 * SG._vacuum_to_air_nm(only(l for l in lines if abs(l.atom_vacuum_nm - 656.46) < 0.1).atom_vacuum_nm)
        ca = 10 * SG._vacuum_to_air_nm(only(l for l in lines if abs(l.atom_vacuum_nm - 854.44) < 0.1).atom_vacuum_nm)
        @test 6562.95 < ha < 6562.97 && 8542.05 < ca < 8542.07
        h3d, c3d = observed("h3d", ha, 1500.0, 0.0), observed("c3d", ca, 1500.0, 0.0)
        @test SG._line_shift(h3d...).shift ≈ 1500 + (ha / 6562.8 - 1) * c atol = 100                            # laboratory: +7.3 km/s more
        @test SG._line_shift(h3d...; line_center=:atom, atom_lines=lines).shift ≈ 1500 atol = 100              # line_center = "atom": the atom's
        @test SG._line_shift(c3d...; line_center=:atom, atom_lines=lines).shift ≈ 1500 atol = 100
        @test_logs (:warn,) (:info,) (:warn, r"zeros differ by 8\.[3-5].*line_center = \"atom\"") warned(h3d, c3d)
        @test_logs (:info, r"from the atom file's 6562\.96") (:info,) SG._check_line_shifts(first.([h3d, c3d]), last.([h3d, c3d]);
            line_center=:atom, atom_lines=lines)
        # already under line_center = "atom", a spread does not suggest setting it
        far = observed("far", ca, 6000.0, 0.0)
        @test_logs (:info,) (:warn,) (:warn, r"zeros differ by 4\.\d+ km/s[^(]*$") SG._check_line_shifts(first.([h3d, far]), last.([h3d, far]);
            line_center=:atom, atom_lines=lines)
        # a window without FFNO lines (Kurucz only) keeps the laboratory wavelengths under line_center = "atom"
        @test SG._line_shift(h3d...; line_center=:atom).source == "laboratory"
        @test SG._line_shift(h3d...; line_center=:atom).shift ≈ SG._line_shift(h3d...).shift
        # per dataset: the Hα window synthesizes H from its atom, the Ca window only Kurucz lines
        hlines = [l for l in lines if l.species === :H]
        @test_logs (:info, r"from the atom file's 6562\.96") (:info, r"from the laboratory 8542\.09") SG._check_line_shifts(first.([h3d, c3d]),
            last.([h3d, c3d]); line_center=:atom, atom_lines=[hlines, SG.FFNOLine[]])
        @test SG._line_shift(c3d...; line_center=:atom, atom_lines=hlines).source == "laboratory"
        # from a run's configuration: an FFNO Hα window and a Kurucz-only Ca window, then the same with line_center = "air"
        species(sp, f) = SG.FFNOSpeciesConfig(sp, "", joinpath(atoms, f), Dict{String,Any}(), "")
        models = SG.ModelConfig(Dict(:H => species(:H, "atom.h6_tiago2.yaml"), :CA => species(:CA, "atom.ca2.yaml")), nothing, nothing, atoms)
        window(a, mode) = SG.SpectralRegionConfig(a * 1e-10, 0.1e-10, 25, 1.0, :none, nothing, [SG.SpectralSourceConfig(mode, mode === :ffno ? nothing : "kurucz.dat")])
        run(lc) = (line_center=lc, models, regions=[window(ha - 1.2, :ffno), window(ca - 1.2, :kurucz)],
            multi_camera=(datasets=first.([h3d, c3d]), line_names=["ha", "ca"]))
        foreach((d, n) -> (d["lines"] = [n]), first.([h3d, c3d]), ["ha", "ca"])
        per = SG._check_atom_lines(run(:atom)); @test length(per) == 2 && !isempty(per[1]) && isempty(per[2])
        @test all(l -> l.species === :H, per[1])
        @test all(isempty, SG._check_atom_lines(run(:air)))
        # the fine-structure atom: its Hα components (-4 to +5 km/s) count as the parent line, at the parent's atom wavelength
        fs = ffno_atom_lines(Dict(:H => joinpath(atoms, "atom.h_fs_tiago2.yaml")))
        near = [l for l in fs if abs(l.atom_vacuum_nm - 656.46) < 0.1]; @test length(near) > 1
        @test only(unique(SG._parent_atom_vacuum_nm(l) for l in near)) ≈ SG._air_to_vacuum_nm(ha / 10) rtol = 1e-7
        for v in (3000.0, -3000.0, 1000.0)
            @test SG._line_shift(observed("fs$(Int(v))", ha, v, 0.0)...; line_center=:atom, atom_lines=fs).shift ≈ v atol = 100
        end
    end
end
