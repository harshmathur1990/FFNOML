#!/usr/bin/env julia
# -----------------------------------------------------------------------------
# ForwardSynthesis.jl
#
# A scriptified version of Forward.ipynb:
#   - Reads Bifrost/Multi3D atmosphere
#   - Builds LTE populations via Saha-Boltzmann
#   - Remaps atmosphere + populations to a new column-mass (cmass) scale
#   - Two synthesis modes:
#       (A) "ml"     : NLTE populations read directly from the ML prediction
#       (B) "bifrost": NLTE populations read from Multi3D out_pop (and remapped)
#   - Synthesizes 1D line profiles for all columns (nx, ny) using Muspel
#   - Writes intensity + wavelength to an HDF5 file
# -----------------------------------------------------------------------------

# Julia fixes the size of its thread pool at startup.  Make the common
# `julia Forward.jl` invocation use all CPUs available to this process; an
# explicit `julia --threads=N Forward.jl` invocation is left untouched.
const _THREAD_RESTART_ENV = "FNOML_FORWARD_THREADS_RESTARTED"
const _FORWARD_SCRIPT = abspath(@__FILE__)
if abspath(PROGRAM_FILE) == _FORWARD_SCRIPT &&
   Threads.nthreads() == 1 &&
   Sys.CPU_THREADS > 1 &&
   Base.JLOptions().nthreads == 0 &&
   !haskey(ENV, "JULIA_NUM_THREADS") &&
   get(ENV, _THREAD_RESTART_ENV, "0") != "1"
    restart_env = copy(ENV)
    restart_env[_THREAD_RESTART_ENV] = "1"
    project_dir = dirname(Base.active_project())
    restart_cmd = `$(Base.julia_cmd()) --project=$project_dir --threads=auto $_FORWARD_SCRIPT $(ARGS)`
    println("Restarting Forward.jl with --threads=auto ($(Sys.CPU_THREADS) CPUs available)...")
    run(setenv(restart_cmd, restart_env))
    exit()
end

using Muspel
using StaticArrays
using AtomicData
using HDF5
using ProgressMeter
using Base.Threads
using Interpolations


# ============================================================
# CONFIGURATION
# ============================================================

# -----------------------------
# Config loaded from ffno/config.py
# -----------------------------

const RUN_MODE = :ml
# FFNOML_FORWARD_MODE (ml, bifrost) overrides RUN_MODE for scripted runs
const FORWARD_MODE = haskey(ENV, "FFNOML_FORWARD_MODE") ? Symbol(ENV["FFNOML_FORWARD_MODE"]) : RUN_MODE
# FFNOML_FORWARD_ZREFINE = k > 1 synthesises on a finer vertical grid, with k - 1 heights added evenly in every interval
# (refine_atmos_z); the output file name ends in _zrefine<k>
const Z_REFINE = parse(Int, get(ENV, "FFNOML_FORWARD_ZREFINE", "1"))
zrefine_tag() = Z_REFINE > 1 ? "_zrefine$(Z_REFINE)" : ""
# const FORWARD_ATOMS = ["H"]
# FFNOML_ACTIVE_ATOMS (comma-separated, as for ffno/config.py) overrides the atoms for scripted runs
const FORWARD_ATOMS = haskey(ENV, "FFNOML_ACTIVE_ATOMS") ? String.(split(ENV["FFNOML_ACTIVE_ATOMS"], ",")) : ["CA"]
# const FORWARD_ATOMS = ["H", "CA"]

function atom_tag(atom_names)
    return join(atom_names, "_")
end

function load_multi3d_pred_data(predname=nothing)
    script = """
import math
import os
import sys
import types

sys.modules.setdefault(
    "numpy",
    types.SimpleNamespace(
        array=lambda values, dtype=None: values,
        float32=float,
        log10=math.log10,
    ),
)

from ffno import config

model_dir = config.MODEL_DIR.rstrip("/")
prediction_name = sys.argv[1] if len(sys.argv) > 1 else None
pred_items = config.MULTI3D_PRED_DATA

if prediction_name is not None:
    pred_items = [item for item in pred_items if item["NAME"] == prediction_name]

    if not pred_items:
        try:
            sim_name, snap = prediction_name.rsplit("_", 1)
        except ValueError as exc:
            raise ValueError(
                f"Invalid --predname {prediction_name!r}; expected <atmosphere>_<snap>."
            ) from exc

        if not sim_name or not snap:
            raise ValueError(
                f"Invalid --predname {prediction_name!r}; expected <atmosphere>_<snap>."
            )

        snapshot_dir = os.path.join(
            config.PRED_DIR,
            "bifrost_data",
            sim_name,
            snap,
        )
        pred_items = [{
            "NAME": prediction_name,
            "SIM_NAME": sim_name,
            "SNAP": snap,
            "MESH": os.path.join(snapshot_dir, "mesh"),
            "MULTI3D_ATMOS": os.path.join(snapshot_dir, "atm3d"),
            "TRAIN_DIR": model_dir,
        }]

for item in pred_items:
    print("\\t".join([
        item["NAME"],
        item.get("SIM_NAME", "_".join(item["NAME"].split("_")[:-1])),
        item.get("SNAP", item["NAME"].split("_")[-1]),
        item["MESH"],
        item["MULTI3D_ATMOS"],
        item.get("TRAIN_DIR", model_dir).rstrip("/"),
        config.MODEL,
    ]))
"""

    output = cd(@__DIR__) do
        command = isnothing(predname) ? `python3 -c $script` : `python3 -c $script $predname`
        read(command, String)
    end

    pred_data = []
    for line in split(chomp(output), "\n")
        isempty(line) && continue
        fields = split(line, "\t")
        length(fields) == 7 || error("Unexpected ffno/config.py output: $(line)")
        name, sim_name, snap, mesh_file, atmos_file, train_dir, model = fields
        push!(
            pred_data,
            (
                name = name,
                sim_name = sim_name,
                snap = snap,
                mesh_file = mesh_file,
                atmos_file = atmos_file,
                train_dir = train_dir,
                model = model,
            ),
        )
    end

    return pred_data
end

function print_usage(io::IO=stdout)
    println(io, "Usage: julia Forward.jl [--predname <atmosphere>_<snap>]")
end

function parse_cli_args(args)
    predname = nothing
    i = 1

    while i <= length(args)
        arg = args[i]

        if arg == "--predname"
            isnothing(predname) || error("--predname may only be specified once")
            i == length(args) && error("--predname requires a value")
            predname = args[i + 1]
            isempty(predname) && error("--predname requires a non-empty value")
            i += 2
        elseif arg == "--help" || arg == "-h"
            print_usage()
            exit(0)
        else
            error("Unknown argument: $(arg). Run with --help for usage.")
        end
    end

    return (predname = predname,)
end

function all_atom_configs(pred)
    snapshot_dir = dirname(pred.mesh_file)
    atom_dir = normpath(joinpath(@__DIR__,"inputs","atoms"))     # the repository's atoms (H with linear Stark), as FFNOInversion

    return [
        (
            name = "H",
            atom_file = joinpath(atom_dir,"atom.h6_tiago2.yaml"),
            pops_file = joinpath(snapshot_dir, "H", "out_pop"),
            nlevels = 6,
            line_index = 5,
            lower_level = 2,
            upper_level = 3
        ),
        (
            name = "CA",
            atom_file = joinpath(atom_dir,"atom.ca2.yaml"),
            pops_file = joinpath(snapshot_dir, "CA", "out_pop"),
            nlevels = 6,
            line_index = 5,
            lower_level = 3,
            upper_level = 5
        )
    ]
end

function atom_configs(pred, atom_names)
    available = Dict(a.name => a for a in all_atom_configs(pred))
    unknown = [name for name in atom_names if !haskey(available, name)]

    if !isempty(unknown)
        error("Unknown Forward atom(s): $(join(unknown, ", ")). Available: $(join(sort(collect(keys(available))), ", "))")
    end

    return [available[name] for name in atom_names]
end

function atom_configs(pred)
    return atom_configs(pred, FORWARD_ATOMS)
end

function base_voigt_config()
    return (
        a_min = 1f-4,
        a_max = 1f1,
        a_n   = 2000,
        v_min = 0f0,
        v_max = 5f2,
        v_n   = 2500
    )
end

function config_ml(pred)
    atoms = atom_configs(pred)
    atoms_tag = atom_tag([a.name for a in atoms])

    return (
        mode = :ml,
        name = pred.name,
        sim_name = pred.sim_name,
        snap = pred.snap,
        atoms = atoms,
        atoms_tag = atoms_tag,
        mesh_file = pred.mesh_file,
        atmos_file = pred.atmos_file,
        model = pred.model,
        pred_h5 = joinpath(
            pred.train_dir,
            "output_3D_sim_s5_$(pred.name)_$(pred.model)_$(atoms_tag).hdf5"
        ),
        pred_key = "nlte_populations",
        plot_diagnostics = false,
        out_h5 = joinpath(
            pred.train_dir,
            "intensity_ml_$(pred.name)_$(pred.model)_$(atoms_tag)$(zrefine_tag()).h5"
        ),
        out_prefix = joinpath(pred.train_dir, "diag_ml"),
        x_pick = 33,
        y_pick = 21,
        voigt = base_voigt_config()
    )
end

# -----------------------------
# MODE 2 — Original Bifrost NLTE pops
# -----------------------------
function config_bifrost(pred)
    atoms = atom_configs(pred)
    atoms_tag = atom_tag([a.name for a in atoms])

    return (
        mode = :bifrost,
        name = pred.name,
        sim_name = pred.sim_name,
        snap = pred.snap,
        atoms = atoms,
        atoms_tag = atoms_tag,
        mesh_file = pred.mesh_file,
        atmos_file = pred.atmos_file,
        out_h5 = "IO/intensity_bifrost_$(pred.name)_$(atoms_tag)$(zrefine_tag()).h5",
        out_prefix = "diag_bifrost",
        x_pick = 33,
        y_pick = 21,
        voigt = base_voigt_config()
    )
end

function config_tiago(pred)
    atoms = atom_configs(pred)
    atoms_tag = atom_tag([a.name for a in atoms])

    return (
        mode = :tiago,
        name = pred.name,
        sim_name = pred.sim_name,
        snap = pred.snap,
        atoms = atoms,
        atoms_tag = atoms_tag,
        mesh_file = pred.mesh_file,
        atmos_file = pred.atmos_file,
        out_h5 = "IO/intensity_bifrost_TIAGO_MODE_$(pred.name)_$(atoms_tag).h5",
        out_prefix = "diag_bifrost",
        x_pick = 33,
        y_pick = 21,
        voigt = base_voigt_config()
    )
end

# ============================================================
# USER CHOOSES WHICH ONE TO RUN
# ============================================================

function build_config(pred; mode=FORWARD_MODE)
    if mode == :ml
        return config_ml(pred)
    elseif mode == :bifrost
        return config_bifrost(pred)
    elseif mode == :tiago
        return config_tiago(pred)
    else
        error("Unknown mode: $(mode)")
    end
end


function split_atoms(dep_coeff, atoms)

    # dep_coeff shape: (nx, ny, nz, total_levels)

    offsets = cumsum([0; [a.nlevels for a in atoms]])

    out = Dict{String,Any}()

    for (i,a) in enumerate(atoms)
        s = offsets[i] + 1
        e = offsets[i+1]

        println("Atom ", a.name, ": levels ", s, ":", e)

        out[a.name] = view(dep_coeff, :, :, :, s:e)
    end

    return out
end

# -----------------------------
# Populations + diagnostics helpers
# -----------------------------
function lte_pops_saha(atom, atmos::Atmosphere3D)

    # --------------------------------------------------
    # Total hydrogen density (all hydrogen particles)
    # --------------------------------------------------
    nH = atmos.hydrogen1_density .+ atmos.proton_density

    # --------------------------------------------------
    # Convert abundance to ratio N_species / N_H
    # abundance stored in log scale: log10(N/H)+12
    # --------------------------------------------------
    ratio = 10.0^(atom.abundance - 12.0)

    # --------------------------------------------------
    # Total density of this species
    # --------------------------------------------------
    n_species = ratio .* nH

    # --------------------------------------------------
    # LTE populations from Muspel
    # --------------------------------------------------
    pops = Muspel.saha_boltzmann.(
        Ref(atom),
        atmos.temperature,
        atmos.electron_density,
        n_species
    )

    # --------------------------------------------------
    # Convert Vector{SVector} → Float32 array
    # --------------------------------------------------
    pops_s = SVector{atom.nlevels,Float32}.(pops)
    reint  = reshape(reinterpret(Float32, pops_s), atom.nlevels, size(pops_s)...)

    # → (nz, nx, ny, nlevels)
    pops4d = permutedims(reint, (2,3,4,1))

    return pops4d
end

function load_pred_depcoeff(pred_h5::String, pred_key::String)

    h5open(pred_h5, "r") do f
        raw = read(f[pred_key])

        dep_coeff = PermutedDimsArray(raw, (2, 3, 4, 1))
        return dep_coeff

    end
end

function load_multi3d_pops(pops_file::String, atmos::Atmosphere3D, nlevels::Int)
    pops_out_nlte, pops_out_lte = read_pops_multi3d(pops_file, atmos.nx, atmos.ny, atmos.nz, nlevels)
    return pops_out_nlte, pops_out_lte
end


# -----------------------------
# Vertical refinement
# -----------------------------
"""The heights z with k - 1 points added evenly in every interval."""
function refine_heights(z::AbstractVector, k::Int)
    nz = length(z)
    zr = similar(z, (nz - 1) * k + 1)
    for i in 1:nz-1, q in 0:k-1
        zr[(i - 1) * k + q + 1] = z[i] + (z[i + 1] - z[i]) * q / k
    end
    zr[end] = z[end]
    return zr
end

"""a (height first) on refine_heights' grid: interpolated linearly in height, or log-linearly where both ends are positive."""
function refine_z(a::AbstractArray, k::Int; logarithmic::Bool)
    nz = size(a, 1); rest = size(a)[2:end]
    out = Array{Float32}(undef, (nz - 1) * k + 1, rest...)
    cols = CartesianIndices(rest)
    Threads.@threads for c in cols
        @inbounds for i in 1:nz-1
            lo = a[i, c]; hi = a[i + 1, c]
            for q in 0:k-1
                t = Float32(q / k)
                out[(i - 1) * k + q + 1, c] = logarithmic && lo > 0 && hi > 0 ?
                    exp((1 - t) * log(lo) + t * log(hi)) : (1 - t) * lo + t * hi
            end
        end
        out[end, c] = a[nz, c]
    end
    return out
end

"""The atmosphere on refine_heights' grid: temperature and velocities linear in height, densities log-linear."""
function refine_atmos_z(atmos::Atmosphere3D, k::Int)
    lin(a) = refine_z(a, k; logarithmic=false)
    lg(a) = refine_z(a, k; logarithmic=true)
    z = refine_heights(atmos.z, k)
    return Atmosphere3D(atmos.nx, atmos.ny, length(z), atmos.x, atmos.y, z,
        lin(atmos.temperature), lin(atmos.velocity_x), lin(atmos.velocity_y), lin(atmos.velocity_z),
        lg(atmos.electron_density), lg(atmos.hydrogen1_density), lg(atmos.proton_density), lg(atmos.plasma_density))
end


# -----------------------------
# Synthesis
# -----------------------------
function default_background_atom_files()
    bckgr_atoms = [
        "Al.yaml","C.yaml","Ca.yaml","Fe.yaml","H_6.yaml","He.yaml","KI.yaml","Mg.yaml",
        "N.yaml","Na.yaml","NiI.yaml","O.yaml","S.yaml","Si.yaml",
    ]
    return [joinpath(AtomicData.get_atom_dir(), a) for a in bckgr_atoms]
end

# Line synthesis with the fixes of FFNOInversion's forward solver (FFNOInversion.jl/src/Synthesis.jl, f5ee349;
# ext/FFNOInversionMuspelExt.jl, 2257bda), in place of Muspel's calc_line_1D!: the same opacity, emissivity and
# short-characteristic formal solution (source function linear in optical depth, from I = S at the bottom), with
#   - sub-steps across jumps: where ln χ or ln η change by more than 1 within a step (a transition region on a coarse
#     grid, where χ can rise 1e8 and S fall 1e5 in one optically thick step, so that the hot end's S would set the
#     emergent intensity), the step is split into up to 256 sub-steps with χ and η log-linear in height;
#   - the Voigt function from a table inside its (a, v) range, cubic Hermite in v and a with the exact node slopes
#     (FFNOInversion's BoundedVoigt: Muspel's linear table was up to 1 % off in line cores), and exact (Faddeeva)
#     outside it, where Muspel's linear extrapolation goes negative for large damping and with it the line opacity.
# Steps without such jumps give exactly Muspel's piecewise_1D_linear!.
const MAX_LOG_JUMP = 1.0
const MAX_SUBSTEPS = 256

struct BoundedVoigt{R,T}
    a::R; v::R
    re::Matrix{T}         # H = Re erfcx(a - iv) at (v, a)
    im::Matrix{T}         # F = Im erfcx(a - iv)
    a_min::T
    a_max::T
    v_max::T
end
@inline (f::BoundedVoigt)(a, v) = (f.a_min <= a <= f.a_max && abs(v) <= f.v_max) ? first(voigt_interpolant(f, a, abs(v))) :
    real(Muspel.erfcx(complex(Float64(a), -Float64(abs(v)))))

function bounded_voigt(voigt_cfg)
    a = LinRange(Float32(voigt_cfg.a_min), Float32(voigt_cfg.a_max), voigt_cfg.a_n)
    v = LinRange(Float32(voigt_cfg.v_min), Float32(voigt_cfg.v_max), voigt_cfg.v_n)
    re = Matrix{Float32}(undef, length(v), length(a)); fi = similar(re)
    Threads.@threads for ia in eachindex(a)
        for iv in eachindex(v); w = Muspel.erfcx(a[ia] - v[iv] * im); re[iv, ia] = real(w); fi[iv, ia] = imag(w); end
    end
    return BoundedVoigt(a, v, re, fi, first(a), last(a), last(v))
end

# FFNOInversion.jl/ext/FFNOInversionMuspelExt.jl: _voigt_cell, _voigt_row, _voigt_interpolant, the same arithmetic
@inline function voigt_cell(r, x)
    n = length(r); t = clamp((x - first(r)) / step(r) + one(eltype(r)), 1, n)
    f = floor(t); f = ifelse(t == n, f - oneunit(f), f)
    unsafe_trunc(Int, f), t - f
end
const TWO_OVER_SQRTPI = 2 / sqrt(pi)
@inline function voigt_row(f::BoundedVoigt, i, j, t)
    @inbounds begin
        a = f.a[i]; h = step(f.v); v0 = f.v[j]; v1 = f.v[j+1]
        H0 = f.re[j, i]; H1 = f.re[j+1, i]; F0 = f.im[j, i]; F1 = f.im[j+1, i]
    end
    dH0 = -2 * (v0 * H0 - a * F0); dH1 = -2 * (v1 * H1 - a * F1)
    dF0 = TWO_OVER_SQRTPI - 2 * (v0 * F0 + a * H0); dF1 = TWO_OVER_SQRTPI - 2 * (v1 * F1 + a * H1)
    t2 = t * t; t3 = t2 * t
    p0 = 2t3 - 3t2 + 1; m0 = (t3 - 2t2 + t) * h; p1 = 3t2 - 2t3; m1 = (t3 - t2) * h
    q0 = (6t2 - 6t) / h; n0 = 3t2 - 4t + 1; n1 = 3t2 - 2t
    r0 = (12t - 6) / h^2; o0 = (6t - 4) / h; o1 = (6t - 2) / h
    (p0 * H0 + m0 * dH0 + p1 * H1 + m1 * dH1, p0 * F0 + m0 * dF0 + p1 * F1 + m1 * dF1,
     q0 * (H0 - H1) + n0 * dH0 + n1 * dH1, q0 * (F0 - F1) + n0 * dF0 + n1 * dF1,
     r0 * (H0 - H1) + o0 * dH0 + o1 * dH1, r0 * (F0 - F1) + o0 * dF0 + o1 * dF1)
end
@inline function voigt_interpolant(f::BoundedVoigt, a, u)
    i, s = voigt_cell(f.a, a); j, t = voigt_cell(f.v, u); ha = step(f.a)
    Ha, Fa, Hva, Fva, Hvva, Fvva = voigt_row(f, i, j, t); Hb, Fb, Hvb, Fvb, Hvvb, Fvvb = voigt_row(f, i + 1, j, t)
    s2 = s * s; s3 = s2 * s
    p0 = 2s3 - 3s2 + 1; m0 = (s3 - 2s2 + s) * ha; p1 = 3s2 - 2s3; m1 = (s3 - s2) * ha
    q0 = (6s2 - 6s) / ha; n0 = 3s2 - 4s + 1; n1 = 3s2 - 2s
    H = p0 * Ha - m0 * Fva + p1 * Hb - m1 * Fvb; F = p0 * Fa + m0 * Hva + p1 * Fb + m1 * Hvb
    H, F, q0 * (Ha - Hb) - n0 * Fva - n1 * Fvb, p0 * Hva - m0 * Fvva + p1 * Hvb - m1 * Fvvb,
        q0 * (Fa - Fb) + n0 * Hva + n1 * Hvb, p0 * Fva + m0 * Hvva + p1 * Fvb + m1 * Hvvb
end

"""Sub-steps for a step whose ends have opacities χa, χb and emissivities ηa, ηb: one unless ln χ or ln η jumps."""
@inline function substeps(χa, χb, ηa, ηb)
    (χa > 0 && χb > 0 && ηa > 0 && ηb > 0) || return 1
    jump = max(abs(log(χb / χa)), abs(log(ηb / ηa)))
    jump > MAX_LOG_JUMP || return 1
    return min(ceil(Int, jump / MAX_LOG_JUMP), MAX_SUBSTEPS)
end
"""Value at sub-point q of m between a (q = 0) and b (q = m), log-linear in between."""
@inline substep_value(a, b, q, m) = q == 0 ? a : q == m ? b : (t = oftype(a, q / m); exp((1 - t) * log(a) + t * log(b)))

@inline function formal_weights(dt)
    if dt > 40
        w1 = zero(dt); w2 = one(dt) / dt; w3 = one(dt) - w2
    elseif dt > 0.01
        w1 = exp(-dt); u0 = (one(dt) - w1) / dt; w2 = u0 - w1; w3 = one(dt) - u0
    else
        w1 = one(dt) - dt + dt^2 / 2; w2 = (one(dt) / 2 - dt / 3) * dt; w3 = (one(dt) / 2 - dt / 6) * dt
    end
    return w1, w2, w3
end

"""Emergent intensity at z[1] (the top) from opacity χ and emissivity η on heights z, I = S at the bottom z[end]."""
function emergent_intensity(z, χ, η)
    nz = length(z)
    source = η[nz] / χ[nz]; intensity = source
    @inbounds for k in nz-1:-1:1
        m = substeps(χ[k+1], χ[k], η[k+1], η[k])
        h = abs(z[k+1] - z[k]) / m; chi_prev = χ[k+1]
        for q in 1:m
            c = substep_value(χ[k+1], χ[k], q, m); e = substep_value(η[k+1], η[k], q, m)
            next_source = e / c
            w1, w2, w3 = formal_weights(h * (chi_prev + c) / 2)
            intensity = w1 * intensity + w2 * source + w3 * next_source; source = next_source; chi_prev = c
        end
    end
    return intensity
end

"""As Muspel's calc_line_1D! (disk centre, integrated from the bottom up; calc_line_prep! first), with the formal
solution of emergent_intensity and a BoundedVoigt."""
function calc_line_1D_substeps!(line, buf::RTBuffer{T}, λ, atm, n_up, n_lo, voigt::BoundedVoigt) where T
    γ_energy = T(6.62607015e-34 * 299792458.0 / (4π * line.λ0 * 1e-9))        # h c / (4 π λ0), J
    χ = buf.α_total; η = buf.source_function                                    # reused as work arrays
    @inbounds for (i, λi) in enumerate(λ)
        for iz in 1:atm.nz
            a = Muspel.damping(buf.γ[iz], λi, buf.ΔλD[iz])
            v = (λi - line.λ0 + line.λ0 * atm.velocity_z[iz] / 299792458.0) / buf.ΔλD[iz]
            profile = T(voigt(a, abs(v))) / (sqrt(T(π)) * buf.ΔλD[iz])             # nm^-1
            α_tmp = γ_energy * profile
            j_tmp = α_tmp * n_up[iz] * line.Aul
            α_tmp *= n_lo[iz] * line.Blu - n_up[iz] * line.Bul
            χ[iz] = α_tmp * 1f9 + buf.α_c[iz]                                     # m^-1
            η[iz] = j_tmp * 1f-3 + buf.j_c[iz]                                    # kW m^-3 nm^-1
        end
        buf.intensity[i] = emergent_intensity(atm.z, χ, η)
    end
    return nothing
end

# FFNOInversion's population limit (ext/FFNOInversionMuspelExt.jl, _limited_levels): where an atom's levels sum to more than
# POPULATION_LIMIT times the atoms that ρ holds, all of them are scaled down to that sum. Without it, the few voxels where the
# FFNO over-predicts the populations grossly (in nw072100 481 up to 3000 times, mostly at transition-region temperatures) set
# the emergent intensity of their columns; with it, this synthesis reproduces FFNOInversion's on the same populations.
const POPULATION_LIMIT = 1.09
const MASS_PER_H = 2.3396723599405787e-27                                       # kg, FFNOInversion's

"""Lower and upper level populations of a line, with all levels of a voxel scaled down where they exceed the limit."""
function limited_line_populations(atms::Atmosphere3D, atom, pops, lower_level::Int, upper_level::Int)
    n_u = pops[:, :, :, upper_level]
    n_l = pops[:, :, :, lower_level]
    per_rho = POPULATION_LIMIT * exp10(atom.abundance - 12) / MASS_PER_H
    nlevels = size(pops, 4)
    nscaled = 0
    @inbounds for I in CartesianIndices(n_u)
        total = sum(pops[I, l] for l in 1:nlevels)
        limit = per_rho * atms.plasma_density[I]
        if total > limit
            scale = limit / total
            n_u[I] *= scale
            n_l[I] *= scale
            nscaled += 1
        end
    end
    println("Population limit: $(nscaled) of $(length(n_u)) voxels scaled down")
    return n_u, n_l
end

function synthesize_intensity_3d(
    atms::Atmosphere3D, h_atom,
    line_index::Int,
    nltepops_nz_nx_ny_nlev,
    lower_level::Int,
    upper_level::Int;
    voigt_cfg=(a_min=1f-4,a_max=1f1,a_n=20000,v_min=0f0,v_max=5f2,v_n=2500)
)
    if Threads.nthreads() == 1 && Sys.CPU_THREADS > 1
        @warn "synthesize_intensity_3d has only one Julia thread; start Julia with --threads=auto (or --threads=N) to use multiple CPU cores"
    end

    my_line = h_atom.lines[line_index]

    voigt = bounded_voigt(voigt_cfg)

    atom_files = default_background_atom_files()
    σ_itp = get_σ_itp(atms, my_line.λ0, atom_files)

    intensity = Array{Float32,3}(undef, my_line.nλ, atms.ny, atms.nx)
    ncolumns = atms.nx * atms.ny
    nworkers = min(Threads.nthreads(), ncolumns)
    p = Progress(ncolumns; desc="Synthesis columns")

    n_u, n_l = limited_line_populations(atms, h_atom, nltepops_nz_nx_ny_nlev, lower_level, upper_level)

    # Expose every (x, y) column to the thread pool.  The old outer-x loop
    # could only keep min(nx, nthreads()) threads busy.  One buffer per worker
    # avoids both repeated allocations and shared mutable state.
    Threads.@threads :static for worker in 1:nworkers
        buf = RTBuffer(atms.nz, my_line.nλ, Float32)
        for column in worker:nworkers:ncolumns
            j = mod1(column, atms.ny)
            i = fld(column - 1, atms.ny) + 1
            calc_line_prep!(my_line, buf, atms[:, j, i], σ_itp)
            calc_line_1D_substeps!(my_line, buf, my_line.λ, atms[:, j, i],
                                   n_u[:, j, i], n_l[:, j, i], voigt)
            intensity[:, j, i] = buf.intensity
            next!(p)
        end
    end

    return (intensity=intensity, wave=my_line.λ, line=my_line)
end

# -----------------------------
# Diagnostics + output
# -----------------------------
function save_intensity_h5(out_h5::String, intensity, wave)
    f = h5open(out_h5, "w")
    f["intensity"] = intensity
    f["wave_HA"]   = wave
    close(f)
end


function output_atom_done(out_h5::String, atom_name::String)
    isfile(out_h5) || return false

    h5open(out_h5, "r") do f
        atom_name in keys(f) || return false
        grp = f[atom_name]
        return "intensity" in keys(grp) && "wave" in keys(grp)
    end
end


function pending_atoms(cfg)
    return [a for a in cfg.atoms if !output_atom_done(cfg.out_h5, a.name)]
end


function missing_population_inputs(atoms)
    missing = []

    for a in atoms
        pops_dir = dirname(a.pops_file)

        if !isdir(pops_dir)
            push!(missing, (atom = a.name, path = pops_dir, kind = "directory"))
        elseif !isfile(a.pops_file)
            push!(missing, (atom = a.name, path = a.pops_file, kind = "file"))
        end
    end

    return missing
end


function ensure_forward_inputs(cfg)
    required = [
        (label = "mesh", path = cfg.mesh_file),
        (label = "atmosphere", path = cfg.atmos_file),
    ]

    if cfg.mode == :ml
        push!(required, (label = "ML prediction", path = cfg.pred_h5))
    end

    missing = [item for item in required if !isfile(item.path)]
    isempty(missing) && return

    lines = join(["  - $(item.label): $(item.path)" for item in missing], "\n")
    error("Missing inputs for --predname $(repr(cfg.name)):\n$(lines)")
end


# -----------------------------
# Crash-safe result updates: a run killed while writing (walltime, node failure) never leaves a half-written result
# file; the previous complete file stays in place until the new one is complete, durable and valid.
# -----------------------------
function result_staging_path(result_h5::String)
    directory = dirname(abspath(result_h5))
    return joinpath(directory, ".$(basename(result_h5)).update-$(getpid())-$(time_ns()).tmp")
end


function fsync_file(path::String)
    open(path, "r") do stream
        result = ccall(:fsync, Cint, (Cint,), fd(stream))
        systemerror("fsync($(path))", result != 0)
    end
    return nothing
end


function fsync_directory(path::String)
    descriptor = ccall(:open, Cint, (Cstring, Cint), path, 0)
    systemerror("open($(path)) for directory fsync", descriptor < 0)
    try
        result = ccall(:fsync, Cint, (Cint,), descriptor)
        systemerror("fsync($(path))", result != 0)
    finally
        ccall(:close, Cint, (Cint,), descriptor)
    end
    return nothing
end


function atomic_replace_file(source::String, destination::String)
    # POSIX rename(2) replaces an existing destination in one namespace operation. Not the force-overwrite
    # filesystem helper: it may remove the destination first, which exposes a gap without any result file.
    result = ccall(:rename, Cint, (Cstring, Cstring), source, destination)
    systemerror("rename($(source), $(destination))", result != 0)
    return nothing
end


function validate_synthesis_results(path::String, names)
    h5open(path, "r") do f
        for name in names
            name in keys(f) || error("Synthesis result is missing $(name)")
            f[name] isa HDF5.Group || error("Synthesis result $(name) is not a group")
            for dataset in ("intensity", "wave")
                dataset in keys(f[name]) || error("Synthesis result $(name) is missing $(dataset)")
            end
        end
    end
    return nothing
end


"""Apply `operation(staging_h5)` to a copy of `result_h5` (or to a new file when there is none yet), make it durable,
check it with `validate(staging_h5)`, then replace `result_h5` with it in one rename."""
function atomic_result_update!(operation, result_h5::String; validate)
    staging_h5 = result_staging_path(result_h5)
    published = false
    try
        isfile(result_h5) && cp(result_h5, staging_h5; force=false)
        operation(staging_h5)

        # Closing every h5open in `operation` flushes the HDF5 library state; fsync makes the staged inode durable
        # before it becomes visible under the result path.
        fsync_file(staging_h5)
        validate(staging_h5)

        # The staging file is in the same directory, so rename(2) replaces the old complete file atomically.
        atomic_replace_file(staging_h5, result_h5)
        published = true
        fsync_directory(dirname(abspath(result_h5)))
    catch exception
        isfile(staging_h5) && rm(staging_h5)
        if published
            @error "Result was atomically published, but the directory fsync failed" result_h5 exception=(exception, catch_backtrace())
        else
            @error "Atomic result update failed; the previous result file remains intact" result_h5 staging_h5 exception=(exception, catch_backtrace())
        end
        rethrow()
    end
    return nothing
end


function save_synthesis_results(out_h5::String, results)
    atomic_result_update!(out_h5; validate=staging_h5 -> validate_synthesis_results(staging_h5, collect(keys(results)))) do staging_h5
        h5open(staging_h5, isfile(staging_h5) ? "r+" : "w") do f
            for (name, syn) in results
                if name in keys(f)
                    delete_object(f, name)
                end

                grp = create_group(f, name)
                grp["intensity"] = syn.intensity
                grp["wave"]      = syn.wave
            end
        end
    end
end


function calc_multi3d_hα(mesh_file, atmos_file, pops_file, atom_file)
    h_atom = read_atom(atom_file)
    my_line = h_atom.lines[5]  #  index 5 for Halpha

    atmos, h_pops = read_atmos_hpops_multi3d(mesh_file, atmos_file, pops_file)
    n_u = h_pops[:, :, :, 3]
    n_l = h_pops[:, :, :, 2]

    # Continuum opacity structures
    bckgr_atoms = [
        "Al.yaml",
        "C.yaml",
        "Ca.yaml",
        "Fe.yaml",
        "H_6.yaml",
        "He.yaml",
        "KI.yaml",
        "Mg.yaml",
        "N.yaml",
        "Na.yaml",
        "NiI.yaml",
        "O.yaml",
        "S.yaml",
        "Si.yaml",
    ]
    atom_files = [joinpath(AtomicData.get_atom_dir(), a) for a in bckgr_atoms]
    σ_itp = get_σ_itp(atmos, my_line.λ0, atom_files)

    voigt = bounded_voigt((a_min=1f-4, a_max=1.5f1, a_n=2000, v_min=0f2, v_max=5f2, v_n=2500))

    intensity = Array{Float32, 3}(undef, my_line.nλ, atmos.ny, atmos.nx)
    p = ProgressMeter.Progress(atmos.nx)

    Threads.@threads for i in 1:atmos.nx
        buf = RTBuffer(atmos.nz, my_line.nλ, Float32)  # allocate inside for local scope
        for j in 1:atmos.ny
            calc_line_prep!(my_line, buf, atmos[:, j, i], σ_itp)
            calc_line_1D_substeps!(my_line, buf, my_line.λ, atmos[:, j, i], n_u[:, j, i], n_l[:, j, i], voigt)
            intensity[:, j, i] = buf.intensity
        end
        ProgressMeter.next!(p)
    end

    return (intensity=intensity, wave=my_line.λ, line=my_line)
end


# -----------------------------
# Main pipeline
# -----------------------------
function main(cfg)

    println("Mode        : ", cfg.mode)
    println("Dataset     : ", cfg.name)
    println("Simulation  : ", cfg.sim_name)
    println("Snapshot    : ", cfg.snap)
    println("Threads     : ", Threads.nthreads())
    println("Output      : ", cfg.out_h5)

    atoms_to_run = pending_atoms(cfg)

    if isempty(atoms_to_run)
        println("Skipping $(cfg.name) snap $(cfg.snap): all requested atom outputs already exist.")
        return
    end

    println("Pending atoms: ", join([a.name for a in atoms_to_run], ", "))

    if cfg.mode == :bifrost
        missing = missing_population_inputs(atoms_to_run)

        if !isempty(missing)
            println(
                "Skipping $(cfg.name) snap $(cfg.snap): level populations are not available."
            )
            for item in missing
                println("  - $(item.atom) missing $(item.kind): $(item.path)")
            end
            return
        end
    end

    ensure_forward_inputs(cfg)

    println("Reading atmosphere...")
    atmos = read_atmos_multi3d(cfg.mesh_file, cfg.atmos_file)

    # ============================================================
    # ML MODE
    # ============================================================
    if cfg.mode == :ml

        nlte_pop_full = load_pred_depcoeff(cfg.pred_h5, cfg.pred_key)

        # ---------------------------------------------------
        # Split ML populations per atom
        # ---------------------------------------------------
        nlte_per_atom = split_atoms(nlte_pop_full, cfg.atoms)

        # Dictionary to store final NLTE pops per atom
        nlte_atoms = Dict{String,Any}()

        for a in atoms_to_run

            h_atom = Muspel.read_atom(a.atom_file)

            nlte_pop = nlte_per_atom[a.name]

            @assert size(nlte_pop,4) == h_atom.nlevels "Level mismatch for atom $(a.name)"

            nlte_atoms[a.name] = nlte_pop

        end

    # ============================================================
    # BIFROST MODE
    # ============================================================
    elseif cfg.mode == :bifrost

        println("Reading Multi3D pops...")

        nlte_atoms = Dict{String,Any}()

        for a in atoms_to_run

            atom = Muspel.read_atom(a.atom_file)

            pops_out_nlte, pops_out_lte =
                read_pops_multi3d(a.pops_file, atmos.nx, atmos.ny, atmos.nz, atom.nlevels)

            nlte_atoms[a.name] = pops_out_nlte
        end

    elseif cfg.mode == :tiago
        println("tiago mode")
    else
        error("Unknown mode")
    end

    # for (k,v) in nlte_atoms
    #     println(k, " NLTE shape = ", size(v))
    # end

    if Z_REFINE > 1
        println("Refining the vertical grid by $(Z_REFINE): $(atmos.nz) -> $((atmos.nz - 1) * Z_REFINE + 1) heights")
        atmos = refine_atmos_z(atmos, Z_REFINE)
        for (name, pops) in nlte_atoms
            nlte_atoms[name] = refine_z(pops, Z_REFINE; logarithmic=true)
        end
    end

    println("Synthesizing line profiles...")
    results = Dict{String,Any}()

    for a in atoms_to_run

        println("Synthesizing atom: ", a.name)

        if cfg.mode == :tiago
            results[a.name] = calc_multi3d_hα(cfg.mesh_file, cfg.atmos_file, a.pops_file, a.atom_file)
        else
            h_atom = Muspel.read_atom(a.atom_file)

            syn = synthesize_intensity_3d(
                atmos,
                h_atom,
                a.line_index,
                nlte_atoms[a.name],
                a.lower_level,
                a.upper_level;
                voigt_cfg = cfg.voigt
            )

            results[a.name] = syn
        end
    end

    println("Saving output...")
    save_synthesis_results(cfg.out_h5, results)

    println("Done.")
end

# Run
function run_all(; predname=nothing)
    pred_data = load_multi3d_pred_data(predname)
    isempty(pred_data) && error("No prediction atmospheres were selected")

    for (idx, pred) in enumerate(pred_data)
        println("")
        println("============================================================")
        println("Forward synthesis $(idx)/$(length(pred_data)): $(pred.name)")
        println("============================================================")

        cfg = build_config(pred)
        main(cfg)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    cli_args = parse_cli_args(ARGS)
    run_all(predname=cli_args.predname)
end
