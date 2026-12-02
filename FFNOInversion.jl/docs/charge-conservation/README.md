# Charge conservation with FFNO hydrogen

Forward synthesis of a given atmosphere: `[charge_conservation]`, `src/ChargeConservation.jl`, and
`witt_charge_balance_parallel` in WittBifrostEOS.

## Goal

A model atmosphere such as MURaM carries no electron density of its own: it implies LTE nₑ through its EOS. LTE
over-ionizes the chromosphere, and nₑ sets the collisional coupling of Hα and Ca II 8542, Stark broadening and the
continuum. Bjørgen et al. (2019, A&A 631, A33, Sect. 2.4 and Appendix A) therefore computed nₑ from non-LTE hydrogen
together with charge conservation, all other elements in LTE:

    nₑ = n_p + n_H,tot · Σ_{s≠H} α_s Σ_i (i−1) f_s,i(nₑ, T)                         (their eq. A.5)

They solved it with the hydrogen rate equations by Newton–Raphson inside every M-ALI iteration. A plain update of nₑ to
the proton density after each M-ALI iteration (as in RH) did not converge for them.

We have no rate equations: the FFNO maps (T, v, log nₑ, log ρ) to converged populations. `log10_ne` is one of its
inputs (`FFNO_INPUT_CHANNELS`, `src/PopulationModels.jl`), so the FFNO takes the place of the inner solve and nₑ becomes
an outer fixed point:

    nₑ = n(H⁺) − n(H⁻) + n(H₂⁺) + metal electrons,   n(H⁺)/n(H I) from FFNO_H(nₑ)

## Decisions

| Question | Decision |
| --- | --- |
| Hydrogen ionization | n(H⁺)/n(H I) is the FFNO's: its proton level over the sum of its bound levels |
| H⁻, H₂, H₂⁺ | In LTE relative to H I and H⁺, with the Wittmann library's constants (as its LTE EOS), so an LTE atmosphere is unchanged |
| Hydrogen total | n(H I) + n(H⁺) + n(H⁻) + 2n(H₂) + 2n(H₂⁺) = ρ / (mass per H), as eq. A.3 with the molecules; the FFNO's H levels are rescaled to the H I and H⁺ this leaves, keeping their shares |
| Metals | He to Ni in LTE up to their second stage, the electron term of the Wittmann EOS |
| Pressure | T and ρ stay fixed; P is the gas pressure of the converged state (all particles, molecules included) |
| Continuum hydrogen | The rescaled FFNO H I and H⁺, which the synthesis reads as a given atmosphere's hydrogen |
| Cost | One FFNO H prediction per iteration, about 12–13 min for 480² or MURaM ar098192 on Eagle7; Ca once at the end |
| Training domain | The iterated nₑ may leave the range the FFNO was trained on; nₑ ranges and convergence are reported every iteration |
| GPU service | Unchanged: every iteration makes the existing `PREDICT` call with the new nₑ |
| Parallelism | Every per-cell step runs on all ranks and threads; rank 0 relays the global arrays to the service and updates one input channel |

## Algorithm

```
input   T, v, ρ (fixed); nₑ⁰ = the given nₑ, or the LTE EOS nₑ(T, P)
n_H,tot = ρ / m_H,eff                                     (_GIVEN_MASS_PER_H_KG)

for k = 0, 1, …, max_iterations − 1
    1  P_H      = FFNO_H(T, v, log10 nₑᵏ, log10 ρ)          population mesh in, native heights out
       r        = P_H[proton] / Σ P_H[bound]               per cell
    2  balance  = charge_balance(T, r, n_H,tot)            per cell (below): nₑ*, H I, H⁺, H⁻, H₂, H₂⁺, P
    3  hᵏ       = log10 nₑ* − log10 nₑᵏ
    4  stop when max |hᵏ| ≤ tolerance_dex (all ranks)
       log10 nₑᵏ⁺¹ = log10 nₑᵏ + step(hᵏ, hᵏ⁻¹)              per cell (below)

final   the last iteration's P_H, rescaled: bound levels to the balance's H I (shares kept), protons to its H⁺
        nₑ, P = the balance's; h_neutral, h_proton = its H I, H⁺ (the continuum's hydrogen)
        χ₅₀₀ from (T, nₑ, H I, H⁺) (given_chi500), log τ₅₀₀ integrated again on the fixed heights
        every other species (Ca) predicted at that nₑ
```

The final nₑ is the balance of the last H prediction, which was made at an nₑ within `tolerance_dex` of it; no further H
prediction is made.

### The per-cell charge balance (step 2)

`witt_charge_balance_parallel` (WittBifrostEOS, threads over cells) is the Wittmann library's hydrogen solve `gasc` with
the LTE Saha ratio replaced by the given r. At an electron pressure pₑ it gives the fractions of the hydrogen in H I
(f1), H⁺ (f2 = r f1), H⁻ (f3), H₂⁺ (f4) and H₂ (f5) with f1 + f2 + f3 + 2f4 + 2f5 = 1, H⁻, H₂ and H₂⁺ in LTE (the pe_pg
H₂ constants, as the corrected library uses everywhere), the metal electrons per hydrogen g1, and the hydrogen pressure
p_H = pₑ / fₑ with fₑ = f2 − f3 + f4 + g1: charge conservation. p_H rises with pₑ; the pₑ at which p_H = n_H,tot k T is
bracketed by factors of 10 from the previous nₑ and found by Illinois regula falsi in ln pₑ to 10⁻¹³. With the LTE ratio
the balance is the library's LTE state (tested to 10⁻⁸ from the photosphere to 10⁵ K).

### The update (step 4)

A plain fixed point xᵏ⁺¹ = xᵏ + hᵏ (x = log10 nₑ) can oscillate (more nₑ → more recombination → fewer protons → less nₑ),
the failure the paper reports for the RH scheme. Per cell:

- iteration 0, or a cell where the secant is unsafe: damped, xᵏ⁺¹ = xᵏ + ω hᵏ (`damping`, default 0.5);
- otherwise a secant step on h(x) = 0: xᵏ⁺¹ = xᵏ − hᵏ (xᵏ − xᵏ⁻¹) / (hᵏ − hᵏ⁻¹), used only when the denominator is not
  tiny, the step is no larger than `max_step_dex` (default 0.5) and it has the sign of hᵏ.

The secant treats each cell alone, while the FFNO couples neighbouring cells (its FFTs are global); the safeguards and
the damped fallback cover that. A test model whose map has slope −3 (`test/charge_conservation.jl`) does not converge
with damping alone and does with the secant.

### Convergence and diagnostics

Each iteration logs and records, from reductions only (nothing is gathered):

- max and median |hᵏ| (the median from a 0.05-dex histogram summed over ranks), and the cells above `tolerance_dex`;
- how many cells took the damped step;
- the range of log10 nₑ, and its change since nₑ⁰ overall and below 10⁴ K;
- the range of the hydrogen rescaling (balance H I + H⁺ over the FFNO's total) and of the proton fraction.

The loop stops at `tolerance_dex` or at `max_iterations`; then it warns and the results are still written, with the
per-cell flag below.

## Parallel layout

The atmosphere is split into x slabs over the MPI ranks; each rank threads over its columns.

| Step | Where |
| --- | --- |
| 1 Mesh features of the starting atmosphere (with the corona and deep extensions) | rank 0, threaded, once |
| 1 nₑ to rank 0, nₑ channel of the mesh features updated inside the columns | gather of one field; rank 0, threaded |
| 1 `PREDICT` | the GPU service |
| 1 Mesh populations scattered by x slab, mapped to each column's heights | every rank, its own columns, threaded |
| 2 Charge balance | every rank, one call into the Wittmann library, threads inside |
| 3, 4 Step and update | every rank |
| 4 Statistics | `Allreduce` |
| Final rescaling, P, χ₅₀₀, log τ₅₀₀; Ca | every rank; Ca as any prediction |

The mesh is built once from the starting atmosphere (T, v and ρ do not change); its corona and deep extensions keep the
nₑ of the EOS table they were built with, as before. This cached path is used for a `RootDistributedPopulationModel`
with a fixed population mesh (the production FSDP service); any other population backend is called through
`predict_distributed_populations!` each iteration. Both give identical results (tested). Results do not depend on the
rank count (`test/mpi_charge_conservation_worker.jl`, 1 to 4 ranks, identical).

With `checkpoint_directory`, every finished iteration writes its slab's nₑ and previous step, one file per rank; a run
on the same atmosphere (same T and ρ) resumes after the last iteration every rank finished, with identical results.

## Configuration

```toml
[charge_conservation]        # forward only
# enabled = true
max_iterations = 15
tolerance_dex = 1.0e-3       # stop when every cell moved by less than this in log10 nₑ
damping = 0.5                # ω of the damped step
acceleration = "secant"      # or "none" (damped only)
max_step_dex = 0.5           # largest secant step
checkpoint_directory = ""    # nₑ of each finished iteration, one file per rank; relative to the configuration
```

Refused, with an explanation:

- an inversion (`mode = "inversion"`): the gradient would have to pass through the fixed point;
- the HSEMHS equilibrium: it sets nₑ itself. Charge conservation is for given atmospheres (ρ, or nₑ with ρ or P, or an
  IRIS/MURaM or MULTI3D snapshot);
- an inclined view;
- H in `[population.given]`: the hydrogen must be the FFNO's;
- a Wittmann library without `witt_charge_balance_parallel`: rebuild it (`scripts/build_wittmann_backend.jl`);
- a model factory that does not run it: factories build their first populations with
  `predict_initial_populations!(workspace, populations, equilibrium, distributed, context, config, eos)`, which runs
  `charge_conservation!` when the section is present (as `examples/inversion_run/model_factory.jl`).

A given nₑ (e.g. DISPATCH, Bifrost) is only the starting point and is replaced. Given hydrogen populations are replaced by
the FFNO's for the continuum. With `[equilibrium] eos_model = "nlte"` the NLTE EOS supplies nₑ⁰; the synthesis then reads
the converged hydrogen instead of the table's.

## Outputs

The atmosphere file gains `ne_initial` (nₑ⁰), `charge_conservation_converged` (1 where the last step was within
`tolerance_dex`) and `charge_conservation_last_step_dex` (|hᵏ| at the end); `ne`, `pgas`, `chi500`, `logtau500`,
`h_neutral` and `h_proton` are the converged ones, and the H populations the rescaled ones. The provenance TOML has
`[equilibrium.charge_conservation]` with the settings, `converged`, `iterations`, `resumed_after` and the per-iteration
statistics.

## Tests

- WittBifrostEOS `test/charge_balance.jl`: the metal electrons against two-stage Saha recomputed from the library's
  partition functions; the LTE state recovered with the LTE ratio; hydrogen and charge conserved; the hot limit; no
  protons; thread count, start and cell order; invalid input.
- FFNOInversion `test/charge_conservation.jl`: the configuration and refusals; `charge_balance`; an LTE atmosphere
  unchanged in one iteration; convergence, the fixed point, the rescaling, nₑ, P, χ₅₀₀, log τ₅₀₀, Ca at the final nₑ and
  the output fields; a slope −3 map (damped fails, secant converges); cached mesh predictor equal to the full prediction;
  checkpoint and resume.
- `test/mpi_charge_conservation_worker.jl` with `test/mpi_charge_conservation_compare.jl`: 1 to 4 ranks identical.

## Validation still to do

- FALC: the converged nₑ against RH's charge-conserving nₑ from the FALC reference runs.
- MURaM ar098192: Hα and Ca II 8542 line cores against Bjørgen et al. (2019) Figs. 4 and 7, before and after.
- Per iteration: whether nₑ stays within the ranges of the training snapshots.
