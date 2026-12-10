# Quick start: atmosphere → FFNO populations → synthetic spectra

Use this guide on **Olivia**, with the updated FFNOML checkout. The entry point
is `FFNOInversion.jl/scripts/invert.jl` for both forward synthesis and inversion.
`forward.toml` selects forward mode: the supplied full atmosphere goes through
the HSEMHS equilibrium (or uses the thermodynamics you supply), FFNO3D populations, and spectral synthesis. No observations,
node interpolation, derivatives, or fitting are needed.

## 1. Make a separate run folder

Run these commands on the login node. Change the paths if your checkout or run
directory lives elsewhere.
Use a new run folder for each experiment; output files with the same names are overwritten.

The code (the FFNOML checkout, with the atoms and line lists in `inputs/`) and the Julia depots live under `/cluster/projects`. Every data file (atmospheres, models,
the EOS table) and every run folder lives under `/cluster/work/projects/nn2834k/<username>`: inputs in `input/`, runs
in `outputs/`.

```bash
repo=/cluster/projects/nn2834k/<username>/FFNOML           # code
data=/cluster/work/projects/nn2834k/<username>             # data
run=$data/outputs/ffnoml_forward_001
mkdir -p "$run"
cp -R "$repo/examples/inversion_run/." "$run/"
```

Edit `$run/olivia_runtime_environment.sh` once if the Julia, Python, depot, or
Muspel paths differ. It contains all accelerator-runtime exports and is sourced
only after a Slurm job starts on an accelerator node. Do not source it on the
login node. This assumes the MPI/CUDA Python environment and cached Julia
dependencies from the successful Olivia tests already exist. For a new installation, first follow
the [Olivia environment/acceptance guide](../../FFNOInversion.jl/docs/reports/olivia-runtime-test-guide.md).
Its bootstrap submits setup **and five regression jobs**, not a synthesis run.

## 2. Supply the scientific files

The final layout must be as below. Files may be symlinks to permanent storage;
they must be readable from every allocated node. The template already creates
the subdirectories. Replace every `/path/to/...` below with a real file.

```text
ffnoml_forward_001/
├── forward.toml                 # atmosphere, wavelengths, physics, output paths
├── inversion.toml               # only needed later for fitting
├── model_factory.jl             # loads the physics and FFNO models
├── olivia_runtime_environment.sh # accelerator exports; never source on login
├── inputs/
│   ├── initial_atmosphere.h5     # not needed for a MULTI3D or IRIS/MURaM snapshot (section 3)
│   ├── eos_table_fullz.h5        # the HSEMHS EOS table
│   ├── kurucz_6302.list          # only for the LTE Fe 6302 region
│   ├── pf_Kurucz.input
│   ├── atoms/atom.h6_tiago2.yaml
│   ├── atoms/atom.ca2.yaml
│   └── wittmann/libwitt_ffno.so # generated after the production job starts
├── training_FFNO3D_zscale_expand_lognlte/
│   ├── 3D_sim_train_H.pt
│   └── 3D_sim_train_CA.pt
└── outputs/                     # created automatically, along with diagnostics/ and tmp/
```

The model is **zaug** (H and Ca II), with the LTE EOS. Its files must be in `$data/input` on Olivia. If they are not
there yet, copy them once from the institute's disk, from a machine that can reach Olivia:

```bash
src=/mn/stornext/d9/data/<username>/data
dst=<username>@olivia.sigma2.no:/cluster/work/projects/nn2834k/<username>/input
rsync -av $src/ffnoml/models/zaug/H/3D_sim_train_H.pt $src/ffnoml/models/zaug/CA/3D_sim_train_CA.pt $dst/models/zaug/
rsync -av $src/hsemhs/cache/eos_table_fullz.h5 $dst/
```

Then link them into the run folder (on Olivia):

```bash
ln -s /path/to/initial_atmosphere.h5 "$run/inputs/initial_atmosphere.h5"     # an HDF5 atmosphere, under $data/input
ln -s "$data/input/eos_table_fullz.h5" "$run/inputs/eos_table_fullz.h5"
ln -s "$repo/inputs/atoms/atom.h6_tiago2.yaml" "$run/inputs/atoms/atom.h6_tiago2.yaml"
ln -s "$repo/inputs/atoms/atom.ca2.yaml" "$run/inputs/atoms/atom.ca2.yaml"
ln -s "$repo/scripts/pf_Kurucz.input" "$run/inputs/pf_Kurucz.input"
ln -s "$data/input/models/zaug/3D_sim_train_H.pt" "$run/training_FFNO3D_zscale_expand_lognlte/3D_sim_train_H.pt"
ln -s "$data/input/models/zaug/3D_sim_train_CA.pt" "$run/training_FFNO3D_zscale_expand_lognlte/3D_sim_train_CA.pt"
ln -s "$repo/inputs/kurucz_6302.list" "$run/inputs/kurucz_6302.list"             # only if you keep the Fe 6302 region
```

Both H and Ca checkpoints/atoms are required by this model factory, even for a
Ca-only spectrum. The template `model_factory.jl` passes each species to its network (`factory_kwargs`, `atoms`); a
factory copied from an older run folder may not, and then builds the Ca II network with H's level data without any
error. Check that `model_factory.jl` contains `factory_kwargs=Dict("atoms" => [String(species)])`.
A MULTI3D (`mesh`, `atm3d`) or IRIS/MURaM snapshot needs no HDF5 file: see the end of section 3.
Do not compile `libwitt_ffno.so` on the login node: Olivia's login and
accelerator nodes use different CPU architectures. The production job builds
the run-local library natively before launching distributed work and verifies
that its accelerator Julia process can load it.

## 3. Check the atmosphere and edit `forward.toml`

The reader expects these dataset names by default; change `[atmosphere.datasets]`
if your HDF5 uses different names. Set `storage_order = "python"` in
`[atmosphere]` for NumPy/h5py or C-written datasets; this reverses their
row-major dimensions before time/depth validation. Omit it, or use `"julia"`,
for files written with HDF5.jl.

| Dataset | Shape | Units |
| --- | --- | --- |
| `logtau_500` | `(z)`; strictly monotonic | log10 optical depth at 500 nm |
| `temperature` | `(time,z,y,x)` or `(z,y,x)` | K |
| `vx`, `vy`, `vz` | same as temperature; all three required | m/s |
| `vturb` (optional) | same as temperature | m/s |
| `Bx`, `By`, `Bz` (optional; supply all three) | same as temperature | tesla |
| `ne`, `rho`, `pgas` (optional, forward only; any of them) | same as temperature | m⁻³, kg m⁻³, Pa |
| `hydrogen_populations` (optional, forward only) | `(level,z,y,x)` or with time first; last level the protons | m⁻³ |

`time_index = 1` selects the first snapshot. Enable the `vturb` mapping to read
microturbulence; otherwise it is zero. Magnetic mappings are optional (absent means
B = 0). Unless you supply them (below), pressure, density, electron density and the derived coordinate (height for
this log-tau input) are reconstructed by the HSEMHS equilibrium configured in
`[equilibrium]`.

For other vertical axes start from a different template: `forward_logm.toml` for log10 column mass (dataset `log10m`, in kg m⁻²,
or g cm⁻² with a `units` attribute) and `forward_z.toml` for height (`z_m`, `x_m`, `y_m` in metres).

Before submission, set:

- `[equilibrium] eos_table_file` to the HSEMHS EOS table: the template's `inputs/eos_table_fullz.h5` is the link made in section 2, and the preflight requires it. The pressure boundary is HSEMHS's: for native log-tau input the τ-hydrostatic top closure sets it (`[equilibrium.column_ltau]`), for native log-m input P = g m does (`[equilibrium.column_logm]`), for native-z input `[equilibrium.column_z] anchor` and `P_ref_pa` do. There is no top-pressure or top-density setting in FFNO.
- `storage_order = "python"` when the atmosphere file was written by NumPy/h5py or C; the supplied template uses this setting.
- `[grid] dx_m` and `dy_m` to the actual horizontal spacing in metres.
- `[[regions]]` air wavelengths (Å), counts and line lists. The example synthesizes H alpha and Ca II 8542 through FFNO and an LTE Fe 6302 region; only the last needs a Kurucz line list. Each region's `normalization` divides that region's spectra, written and observed, in the `[outputs] intensity_units` unit (`cgs` in the examples); overlapping regions must state the same value. Its `psf_type`/`psf_file` are checked but no per-region PSF is applied.
- `[observation.gaussian_psf]`: the example applies a **96 km spatial blur**. Set both spatial FWHM values to `0.0` for unblurred spectra. This section controls synthetic output even without observations.

How the run treats the atmosphere (details in the [package README](../../FFNOInversion.jl/README.md#physics-and-numerics)):

- **Pressure, density and electron density** come from HSEMHS: hydrostatic balance plus the EOS. An inversion always works this way.
- **A forward run may supply them:** add any of `ne` (m⁻³), `rho` (kg m⁻³), `pgas` (Pa) and `hydrogen_populations` (m⁻³, file axes `(level,z,y,x)`, last level the protons), in any combination, to `[atmosphere.datasets]`. Then HSEMHS isn't used: what you give is used as given, and the Wittmann EOS supplies what's missing. For a simulation, `ne`, `rho` and `pgas` together are the most faithful. `[equilibrium]` is then optional and its column sections are ignored, but the population mesh still needs `eos_table_file`, or `[population.mesh] enabled = false`. On log tau the axis must fit what you give: take it from a z run with the same input.
- **FFNO populations** are predicted on a height mesh from −1 to 14 Mm and interpolated back. This is on for every axis and in both modes, unless `[population.mesh] enabled = false`, and it needs `eos_table_file`. The mesh is adaptive by default (only the levels the atmosphere's T, nₑ, ρ and v need; `refinement = "fixed"` for the 452-level mesh); see the [package README](../../FFNOInversion.jl/README.md#the-adaptive-mesh). Inversions should use `refinement = "fixed"` with `interpolation = "cubic"`.
- **Above a column's top**, if the mesh goes higher, a corona is built: T rises to `corona_temperature_k` (1 MK) over `corona_transition_m` (240 km), hydrostatic from the top, with ρ and nₑ from the EOS and velocities held. `corona_temperature_k = 0` holds the top values instead.
- **Below a column's bottom**, the column is extended hydrostatically with d ln T / d ln P = `nabla` (0.13), with ρ and nₑ from the EOS and velocities held.
- Both extensions are the same for every species and axis, and feed only the FFNO: synthesis uses your levels.
- **Continuum:** one per region, Muspel's, with hydrogen from the EOS (a given atmosphere's own, when given) and no FFNO populations. `[physics] continuum_populations = "ffno"` is refused. Neutral H in line broadening comes from the same place.
- **Population limits:** synthesis reads the FFNO populations with each species' total limited to `[physics] ffno_population_limit` (1.09) times what ρ holds, and without inversion (`ffno_no_inversion`), for Hα and Ca II at every temperature. The atmosphere file keeps the raw populations. See the [package README](../../FFNOInversion.jl/README.md#ffno-population-limits).
- **Line centres:** FFNO lines are centred on their laboratory wavelengths by default, such as H alpha 656.28 nm and Ca II 854.209 nm (air). `[physics] line_center = "atom"` uses the atom file's level energies instead, which puts them about +0.16 and -0.03 Å away. Kurucz lines keep their list's wavelengths.
- **Wavelengths:** `start_angstrom` is always air and synthesis always runs on the vacuum grid. `[outputs] wavelength_frame` (`"air"`, the default, or `"vacuum"`) only chooses the written `wavelength_m`; the file attribute `wavelength_frame` records it.

Keep `mode = "forward"`, `stokes = ["I"]`, and `redistribution = "non_prd"`
for this starter run. Do not add nodes or a solver to `forward.toml`.

- **MULTI3D or IRIS/MURaM snapshot instead of an HDF5 file:** under `[atmosphere]` set `atmos_model_format = "multi3d"`
  (or `"iris"`) and `atmos_directory` (the snapshot directory, under `$data/input`). `[inputs] initial_atmosphere_file`
  and `[atmosphere.datasets]` are then not read; nₑ and ρ come from the snapshot, so HSEMHS is not used.
- **`[parallel] enabled = true`** on Olivia (the job starts several Julia MPI ranks; a configuration with `false` aborts
  after the job has started, and the preflight does not catch it). The forward templates have it; `inversion_lm.toml`
  does not.

## 4. Preflight and submit

Use the submission helper once. It completes the CPU/login-node preflight
before it calls `sbatch`:

```bash
FFNOML_RUN_DIR="$run" FFNO_INVERSION_CONFIG="$run/forward.toml" \
  bash "$repo/FFNOInversion.jl/scripts/submit_olivia_inversion.sh" --time=04:00:00
```

Arguments after the script go to `sbatch`, written `--key=value` (the preflight reads only that form). Without them the
job takes the defaults of `run_olivia_inversion.sbatch`: 8 nodes × 4 GPUs, two Julia ranks per node with 128 threads,
24 h. To change the layout give all five, consistent (nodes × ntasks-per-node = ntasks), e.g. 32 nodes × 1 GPU:

```bash
FFNOML_RUN_DIR="$run" FFNO_INVERSION_CONFIG="$run/forward.toml" \
  bash "$repo/FFNOInversion.jl/scripts/submit_olivia_inversion.sh" \
  --nodes=32 --ntasks=32 --ntasks-per-node=1 --gpus-per-node=1 --cpus-per-task=64 --time=04:00:00
```

A forward run may set `FFNO_FSDP_PRECISION=bf16` in front of the command: the network in bfloat16 on the H200s, about a
third less GPU memory, populations within about 0.01 dex. Inversions stay float32
([details](../../FFNOInversion.jl/README.md#gpu-service-precision-inference-only)).

The submission helper first reports the selected mode, files, spectral lines,
outputs, and SLURM resources. It validates the configuration, required HDF5
datasets and shapes, model-factory assets, and MPI topology; it calls `sbatch`
only after printing `Sanity check OK`. This preflight resets inherited Julia
settings, loads Olivia's `NRIS/Login` stack, and instantiates dependencies in
the separate login-only depot `/cluster/projects/nn2834k/<username>/julia-depot-login` (`FFNO_PREFLIGHT_JULIA_DEPOT` overrides it); it never
loads the accelerator runtime environment or depot. Accelerator jobs use `/cluster/projects/nn2834k/<username>/julia-depot-prod`
(`OLIVIA_JULIA_DEPOT`). Both are under the project because the home directory has no storage.

After the allocation starts, the same production job first recreates its
disposable Julia project, writes Olivia MPI preferences, instantiates and
precompiles dependencies, and builds and load-checks the native Wittmann EOS
library. Only after `FFNO_OLIVIA_JULIA_ENVIRONMENT_READY` appears in
`slurm-JOBID.out` does it launch the distributed Julia ranks. No separate setup
job is required. The local Muspel checkout must match the revision pinned in
`Project.toml`; keep the repository manifest for repeatability. The default
allocation is **8 nodes × 4 GPUs**, with two threaded Julia MPI ranks per node.
Another account can pass `--account=YOUR_ACCOUNT` to the submission helper.

## 5. Check the result; later switch to inversion

For the printed job ID, use `squeue -j JOB_ID` and, after completion,
`sacct -j JOB_ID --format=JobID,State,ExitCode`. Read `slurm-JOB_ID.out` and
`slurm-JOB_ID.err`; GPU details are under `diagnostics/slurm-JOB_ID/`.
A successful forward run writes:

- `outputs/synthesis.h5`: `intensity` with axes `(time,Stokes,wavelength,y,x)`, `wavelength_m` (air unless `[outputs] wavelength_frame = "vacuum"`; attribute `wavelength_frame`), and provenance. Spectra include the `[observation.gaussian_psf]` blur and are in `[outputs] intensity_units` (attribute `units`) divided by the region `normalization` (dataset `normalization`).
- `outputs/forward_atmosphere.h5`: atmospheric fields including `pgas`, `rho`, `ne`, `z` (and `column_mass` when you supplied thermodynamics), and `populations/H` and `populations/CA` (population axes `(level,z,y,x)`). Both files record `execution_mode = "forward"`.

For analytic **LM inversion**, start with [`inversion_lm.toml`](inversion_lm.toml):
`method = "lm"`, `jacobian = "analytic"`, `linear_solver = "krylov"`.
It uses LTE column HSE on log tau, H/Ca only, five ten-node control maps, and the fixed cubic mesh.
Adapt observations, regions, grid spacing and map sizes. Enable `[parallel]` for MPI;
the template defaults to a single Julia process. Krylov currently excludes native-z and MHS tangents;
production Kurucz LTE lines and adaptive meshes are excluded from analytic LM.
Use fresh checkpoints when switching solver/backend. The [solver reference](../../FFNOInversion.jl/README.md#analytic-lm-including-full-maps)
and [Hyades/Eagle7 guide](../../FFNOInversion.jl/docs/hyades-batched-lm.md) describe damping, CG, memory and restart.
Inversion is also available through the batched GPU service; Olivia is not required.

For **L-BFGS inversion**, add `inputs/observations.h5`, edit `inversion.toml` to match the
same atmosphere, wavelength grid and Gaussian PSF, then set controls,
bounds and a positive `solver.max_iterations`. Observations are in `[outputs] intensity_units` divided by the region `normalization`, and need `intensity`
and positive `sigma` with `(time,Stokes,wavelength,y,x)`, `wavelength_weights`
with `(wavelength,Stokes)`, and `spatial_weights` with `(y,x)`; the reader also
accepts the intensity/sigma arrays without time and weight arrays with time.
Set `FFNO_INVERSION_CONFIG="$run/inversion.toml"` and use the same submission
command. Choose distinct output paths if keeping the forward result.

By default the nodes are the atmosphere, as in STiC (`[inversion] node_model = "value"`, cubic Hermite in depth): the
starting atmosphere only gives the initial node values, so the first synthesis is of the node-sampled start, not of the
full starting atmosphere. `node_model = "correction"` keeps the start and lets the nodes carry corrections. Setting
`solver.max_iterations = 0` also selects forward mode and ignores observations/nodes. See [the full example
configuration](inversion.toml) for fitting options. What worked on FALC:

- **Mesh:** `[population.mesh] refinement = "fixed"` and `interpolation = "cubic"` (in `inversion.toml`); the adaptive mesh
  breaks the gradient in an inversion.
- **Nodes:** 10 per variable at log τ500 = −8, −7, −6, −5, −4, −3, −2, −1, 0, 1.5, with T allowed up to 150 kK at the top.
- **Lines:** invert Hα together with Ca II 8542 (two `[[regions]]`, one observation file concatenated along wavelength);
  Hα alone fits without fixing the atmosphere.
- **Stopping:** a relative `objective_tolerance` of 1e-5 (≈ Δχ² < 1e-3 at χ² ≈ 100). `objective_patience` decides how many
  slow iterations in a row end the run.
- **Preconditioner:** `preconditioner = "adaptive"` with `objective_patience = 1` lets the run switch to the diagonal
  Gauss-Newton preconditioner when plain L-BFGS stalls ([package README](../../FFNOInversion.jl/README.md#preconditioner)).
- **Long runs:** the batch script stops before the time limit with the checkpoint saved and the outputs written; with
  `[solver] resume = "if_present"` in the configuration, resubmitting continues from the checkpoint. `touch
  $run/outputs/STOP` (the configured `stop_file`) ends a running job cleanly at the next iteration. A job that died before
  writing its outputs: resubmit with `FFNO_INVERSION_FINISH=1` in front of the command, which writes the outputs of the
  checkpoint without iterating.

## Off disk centre

The input is always vertical columns, and the normal view (μ = 1) is always computed. To add a view at μ < 1, uncomment
the `[[views]]` template in the configuration (name, mu, azimuth_deg); it is sampled along rays from the vertical
columns and written to `views/<name>/` of both output files. See [README.md](README.md#views-off-disk-centre).

## An IRIS/MURaM FITS atmosphere (forward only)

Set `atmos_model_format = "iris"` and `atmos_directory` in `[atmosphere]`, with `[equilibrium] eos_table_file` for the population mesh. See the [package README](../../FFNOInversion.jl/README.md#an-irismuram-fits-atmosphere).

## A MULTI3D atmosphere (forward only)

Set `atmos_model_format = "multi3d"` and `atmos_directory` (the snapshot directory with `mesh` and `atm3d`) in `[atmosphere]`, with `[equilibrium] eos_table_file` for the population mesh. See the [package README](../../FFNOInversion.jl/README.md#a-multi3d-atmosphere).

## GPUs too small for your cube

On machines like eagle7, a cube such as 504 × 504 doesn't fit in GPU memory through the default service. The [batched service](../../FFNOInversion.jl/README.md#batched-forward-service-small-gpus) runs the same full-domain prediction from host RAM, more slowly, and supports analytic JVP/VJP for inversions. Reverse mode needs additional host memory; see the
[Hyades/Eagle7 LM guide](../../FFNOInversion.jl/docs/hyades-batched-lm.md). Its result, as an FSDP run's, does not depend on the number of GPUs.

To run it, follow [start_here_hyades_eagle.md](start_here_hyades_eagle.md) for MPI ranks on hyades CPU nodes with the service on an eagle GPU host or on other hyades nodes, [start_here_eagle7.md](start_here_eagle7.md), [start_here_general_hpc.md](start_here_general_hpc.md) for any HPC with GPUs, or [start_here_local_cluster_gpu.md](start_here_local_cluster_gpu.md) for a GPU host without a scheduler. The template `model_factory.jl` uses the launcher named by `FFNO_FSDP_LAUNCHER`, and the Slurm FSDP service when it is unset.

## If the GPU service crashes

Set these when submitting (the job inherits them); all are off by default:

| Variable | Effect |
| --- | --- |
| `FFNO_FSDP_DIAGNOSTICS=1` | each GPU rank writes `diagnostics/slurm-JOB_ID/fsdp-ranks-JOB_ID/rank-NNNN.log`: versions, loaded libraries, input shapes/strides/dtypes and finiteness, GPU memory per request, and progress through scatter, each model block and gather (the GPU is synchronized at each block, so this is slow). Per-rank stdout/stderr go to `torchrun-JOB_ID/`. `2` logs every submodule. |
| `FFNO_FSDP_CORE_DUMPS=1` | raises the core-file limit and runs each rank in its own `core-rank-NNNN/` directory. |
| `FFNO_POPULATION_MODEL_ORDER=H,CA` | requests the population models in this order instead of alphabetically. |
| `FFNO_FSDP_TRACEBACK_INTERVAL=60` | periodic Python stack dumps from every rank. Leave unset: in job 2622023 the dump itself crashed every rank. |
| `CUDA_LAUNCH_BLOCKING=1`, `TORCH_SHOW_CPP_STACKTRACES=1` | standard CUDA/PyTorch settings for attributing a native failure (slow). |

For example:

```bash
FFNO_FSDP_DIAGNOSTICS=1 FFNO_FSDP_CORE_DUMPS=1 \
FFNOML_RUN_DIR="$run" FFNO_INVERSION_CONFIG="$run/forward.toml" \
  bash "$repo/FFNOInversion.jl/scripts/submit_olivia_inversion.sh"
```

## Camera datasets

For camera images on their original detector pixels, use [inversion_cameras.toml](inversion_cameras.toml) and the [camera configuration guide](../../FFNOInversion.jl/docs/multi-view-observations/README.md). The existing CPU MPI launcher and GPU service setup are unchanged. Named views synthesize inclined rays from vertical atmospheric columns; datasets apply each instrument’s spectral response, PSF and pixel integration. Halpha/Ca use FFNO and Fe I 6173 uses Kurucz LTE. Both paths expose analytic opacity products for LM. Validate the ray mesh and image registration before fitting observations.
