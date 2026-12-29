#!/usr/bin/env julia
# The pipeline's synthesis (Forward.jl) against FFNOInversion's, both computed now on the same columns of Bifrost
# en024048_hion 385 with the FFNO's populations: the repository's atoms (inputs/atoms), the snapshot's T, v, nₑ, mass
# density and hydrogen (the continuum), Forward.jl's Voigt table and population limit. Hα and Ca II 8542 must agree to
# MUSPEL_REFERENCE_RTOL. Forward.jl is included, in its own module, for its functions (its run is guarded by PROGRAM_FILE).
# usage: validate_muspel_reference.jl FFNOML_ROOT    (the repository: Forward.jl, inputs/atoms)
# environment: FFNO_REFERENCE_ATMOSPHERE_DIR (mesh, atm3d; default FFNOML_ROOT/../bifrost_data/en024048_hion/385),
#              FFNO_REFERENCE_MODEL_DIR (output_3D_sim_s5_en024048_hion_385_FFNO3D_{H,CA}.hdf5), FFNO_ATOM_DIR

using FFNOInversion
import Muspel

length(ARGS) == 1 || error("usage: validate_muspel_reference.jl FFNOML_ROOT")
# abspath can retain a trailing slash for the batch script's FFNOInversion.jl/.. argument
root = abspath(ARGS[1])
module ForwardPipeline; include(joinpath(Main.root, "Forward.jl")); end
const FP = ForwardPipeline
atmosphere_dir = abspath(get(ENV, "FFNO_REFERENCE_ATMOSPHERE_DIR", joinpath(root, "..", "bifrost_data", "en024048_hion", "385")))
model_dir = abspath(get(ENV, "FFNO_REFERENCE_MODEL_DIR",
    joinpath(get(ENV, "FFNOML_RUN_DIR", root), "training_FFNO3D_zscale_expand_lognlte")))
atom_dir = abspath(get(ENV, "FFNO_ATOM_DIR", joinpath(root, "inputs", "atoms")))
const MUSPEL_REFERENCE_RTOL = 1e-4
const COLUMNS = ((1, 1), (17, 120), (200, 45))     # (x, y), 1-based: three columns of the 252 × 252 snapshot

full = Muspel.read_atmos_multi3d(joinpath(atmosphere_dir, "mesh"), joinpath(atmosphere_dir, "atm3d"))
# Muspel holds (z, y, x): the three columns as an nx = 3, ny = 1 atmosphere for Forward.jl
strip(a) = cat((a[:, y:y, x:x] for (x, y) in COLUMNS)...; dims=3)
muspel = Muspel.Atmosphere3D(length(COLUMNS), 1, full.nz, Float32.(collect(1:length(COLUMNS))), Float32[1],
    full.z isa AbstractVector ? full.z : strip(full.z), strip(full.temperature), strip(full.velocity_x),
    strip(full.velocity_y), strip(full.velocity_z), strip(full.electron_density), strip(full.hydrogen1_density),
    strip(full.proton_density), strip(full.plasma_density))

# the same columns for FFNOInversion, (z, x, y), with the snapshot's hydrogen for the continuum
zxy(a) = permutedims(Float64.(a), (1, 3, 2))
heights = Float64.(full.z isa AbstractVector ? full.z : full.z[:, COLUMNS[1][2], COLUMNS[1][1]])
grid = Grid3D(VerticalAxis(:z_m, heights), collect(0.0:length(COLUMNS)-1) .* 1e5, [0.0])
shape = (full.nz, length(COLUMNS), 1)
atmosphere = FFNOInversion.Atmosphere3D(grid, zxy(muspel.temperature), zxy(muspel.velocity_x), zxy(muspel.velocity_y),
    zxy(muspel.velocity_z), zeros(shape); ne=zxy(muspel.electron_density), rho=zxy(muspel.plasma_density),
    z=repeat(reshape(heights, :, 1, 1), 1, length(COLUMNS), 1),
    h_neutral=zxy(muspel.hydrogen1_density), h_proton=zxy(muspel.proton_density))

cases = (("H", "atom.h6_tiago2.yaml", 5, 2, 3), ("CA", "atom.ca2.yaml", 5, 3, 5))
for (name, atom_name, line_index, lower, upper) in cases
    atom_file = joinpath(atom_dir, atom_name)
    full_pops = FP.load_pred_depcoeff(joinpath(model_dir, "output_3D_sim_s5_en024048_hion_385_FFNO3D_$(name).hdf5"),
        "nlte_populations")                                                    # (z, y, x, level)
    pops = cat((full_pops[:, y:y, x:x, :] for (x, y) in COLUMNS)...; dims=3)   # (z, 1, 3, level)
    forward = FP.synthesize_intensity_3d(muspel, Muspel.read_atom(atom_file), line_index, pops, lower, upper;
        voigt_cfg=FP.base_voigt_config())
    populations = permutedims(Float64.(pops), (1, 3, 2, 4))                    # (z, x, y, level)
    # neutral H of the broadening: the snapshot's (the atmosphere's h_neutral)
    model = build_muspel_line_model(atmosphere, atom_file, line_index, lower, upper;
        voigt=FP.base_voigt_config(), population_limit=FP.POPULATION_LIMIT)
    wavelength = Float64.(forward.wave) .* 1e-9
    # Forward.jl's continuum: Muspel's α at λ₀ with the snapshot's hydrogen, source B(λ₀); a separate contributor, tabulated
    # per column (the line model has no continuum of its own)
    σ = Muspel.get_σ_itp(muspel, model.line.λ0, [joinpath(Muspel.AtomicData.get_atom_dir(), n) for n in
        Base.get_extension(FFNOInversion, :FFNOInversionMuspelExt)._CONTINUUM_ATOMS])
    ours = zeros(length(wavelength), length(COLUMNS))
    for c in eachindex(COLUMNS)
        buffer = Muspel.RTBuffer(muspel.nz, length(wavelength), Float32)
        Muspel.calc_line_prep!(model.line, buffer, muspel[:, 1, c], σ)
        continuum = FFNOInversion.TabulatedOpacityModel(repeat(Float64.(buffer.α_c), 1, length(wavelength)),
            repeat(Float64.(buffer.j_c), 1, length(wavelength)))
        cube = SpectralCube(zeros(length(wavelength), 1, length(COLUMNS), 1), wavelength, StokesSet(:I))
        synthesize!(cube, MixedIntensitySynthesizer([OpacityContributor(continuum), OpacityContributor(model, populations)]),
            NonPRD(), atmosphere)
        ours[:, c] = cube.data[:, 1, c, 1]
    end
    theirs = Float64.(forward.intensity[:, 1, :])
    maxrel = maximum(abs.(ours .- theirs) ./ max.(abs.(theirs), eps()))
    println("$name columns=$(length(COLUMNS)) maxrel=$maxrel (Forward.jl vs FFNOInversion, tolerance $MUSPEL_REFERENCE_RTOL)")
    maxrel <= MUSPEL_REFERENCE_RTOL || error("$name: Forward.jl and FFNOInversion differ by $maxrel")
end
println("PHASE3_MUSPEL_REFERENCE_OK cases=$(length(cases)) columns=$(length(COLUMNS)) atmosphere=$atmosphere_dir")
