module FFNOInversion

using Dates
using HDF5
using LinearAlgebra
using SparseArrays
using ProgressMeter: Progress, next!, finish!
using Libdl
using Serialization
using SHA
using Sockets
using TOML
import FITSIO
import MPI
import HSEMHS
import WittBifrostEOS
import FFTW
import YAML

include("Types.jl")
include("ViewAngle.jl")
include("ObserverFrame.jl")
include("SolarGeometry.jl")
include("ObservedGeometry.jl")
include("LaPalma.jl")
include("ObservationFiles.jl")
include("CoAlignment.jl")
include("SphericalRays.jl")
include("FieldGeometry.jl")
include("Parallel.jl")
include("Diagnostics.jl")
include("Nodes.jl")
include("EOS.jl")
include("ContinuumOpacity.jl")
include("PopulationModels.jl")
include("PopulationMesh.jl")
include("MainViewMesh.jl")
include("Barklem.jl")
include("Zeeman.jl")
include("LinePhysics.jl")
include("PolarizedOpacity.jl")
include("AnalyticScalars.jl")
include("NativeEOSDerivatives.jl")
include("Thermodynamics.jl")
include("VerticalReconstruction.jl")
include("AtomLines.jl")
include("ModelConfig.jl")
include("Synthesis.jl")
include("StokesSynthesis.jl")
include("Observations.jl")
include("Camera.jl")
include("SSTProfiles.jl")
include("CameraDatasets.jl")
include("ForwardModel.jl")
include("Objectives.jl")
include("Regularization.jl")
include("DistributedForward.jl")
include("GivenPopulations.jl")
include("Equilibrium.jl")
include("FSDPService.jl")
include("Solvers.jl")
include("Gradients.jl")
include("ProductionGradients.jl")
include("ScalableSolvers.jl")
include("AnalyticJacobian.jl")
include("ForwardTangents.jl")
include("DensityBackend.jl")
include("ReferenceDensity.jl")
include("RankMeshDerivatives.jl")
include("KuruczDerivatives.jl")
include("StokesDerivatives.jl")
include("MeshTangents.jl")
include("SphericalMesh.jl")
include("LevenbergMarquardt.jl")
include("MatrixFreeResiduals.jl")
include("LMDebugDump.jl")
include("MatrixFreeLM.jl")
include("IO.jl")
include("IrisAtmosphere.jl")
include("Multi3dAtmosphere.jl")
include("Execution.jl")
include("DefaultModelFactory.jl")
include("MultiCameraRuntime.jl")
include("SphericalSynthesis.jl")
include("SphericalViews.jl")
include("SphericalRuntime.jl")
include("SphericalFrame.jl")
include("SphericalPlanning.jl")
include("ObservationConfig.jl")
include("WavelengthCheck.jl")
include("CartesianObservations.jl")

export Grid3D, MagneticField3D, Atmosphere3D
export SolarObserver, SphericalBox, SolarRay, RaySamples, ZenithalWCS, RayWorkspace, SphericalMeshAtmosphere
export ViewGeometry, ColumnFrame, is_vertical, is_slanted, view_direction, slant, los_velocity, view_attributes, primary_view, column_view
export observer_axes, observer_velocity, observer_field_component, VELOCITY_CONTROLS, FIELD_CONTROLS
export ShearedPopulationModel, ObservationGeometry, ImageResampling, pointing_geometry, footprint_spacing, resample_image, resample_image!
export VerticalAxis, VERTICAL_KINDS, vertical_unit, vertical_coordinate, native_depth, nlevels
export log_tau500_axis, z_axis, log10m_axis, check_coordinate_consistency
export GivenAtmosphereBackend, set_given_inputs!, set_given_state!, set_given_density!, given_geometry!, given_column_mass, MuspelContinuumModel, build_muspel_continuum_model
export ParallelOptions, ParallelContext, Tile2D, DistributedField
export serial_context, initialize_parallel, finalize_parallel!, isroot, barrier, mpi_broadcast
export allreduce_sum, allreduce_max, process_grid, tile_for_rank, local_tile, local_atmosphere
export distribute_field, gather_field, exchange_halos
export AbstractGPUCoordinator, RootGPUCoordinator, launch_gpu!
export parallel_provenance, write_parallel_provenance
export GPUControlDiagnostics, initialize_gpu_control_diagnostics, stop_diagnostics!
export diagnostic_event!, diagnostic_checkpoint!, set_diagnostic_context!, record_diagnostic_failure!
export AbstractEOS, WittmannEOS, IdealGasEOS, thermodynamics!
export lnP_from_lnrho, PressureWorkspace, pressure_from_density!, pressure_jvp!, pressure_vjp!
export ElectronDensityWorkspace, electron_density_from_table!, table_lnne
export Chi500Workspace, chi500_continuum!, table_lnchi500, chi500_table!
export AbstractVerticalReconstruction, TrapezoidReconstruction, VerticalReconstructionWorkspace, reconstruct_vertical!
export reconstruct_vertical_jvp!, reconstruct_vertical_vjp!, VerticalAnchor, NativeLevelAnchor, TauUnityAnchor, TopAnchor
export DensityBackendOptions, DensityCorrectionBackend, prepare_density_equilibrium, equilibrium_jvp!, equilibrium_rejects_trial
export TotalPressureAnchor, tau_unity_heights!, equilibrium_run_state, restore_equilibrium_run_state!
export cumulative_height!, cumulative_height_jvp!, cumulative_height_vjp!, cumulative_trapezoid!, cumulative_trapezoid_jvp!
export cumulative_trapezoid_vjp!, set_top_column_mass!, hydrostatic_top_column_mass!, describe_anchor, tau_unity_log10m!
export ContinuumState, continuum_state, continuum_extinction_cm, continuum_extinction_m
export AbstractEquilibriumBackend, EquilibriumConfig, EquilibriumOutcome, HSEMHSBackend
export prepare_equilibrium, reconstruct_equilibrium!, close_equilibrium!, set_equilibrium_record!, equilibrium_vjp!, supports_equilibrium_adjoint
export StokesSet, SpectralCube, ObservationCube, CapabilityManifest
export NodeField, expand_nodes
export AbstractPopulationModel, predict_populations!, population_vjp!, population_jvp!, MockPopulationModel
export FFNO_INPUT_CHANNELS, PopulationMetadata, population_features, RecordedPopulationModel, NonFiniteFeaturesError
export PopulationMeshConfig, MeshPopulationModel, MeshFeaturesOnly, population_mesh, population_mesh_options, wrap_population_mesh
export save_population_record, load_population_record
export GivenPopulationsConfig, GivenPopulationModel, GIVEN_ORIENTATIONS, preflight_given_populations, read_given_populations
export AbstractRedistributionModel, NonPRD, MockPRD
export AbstractLineOpacityModel, AbstractFormalSolver, FFNOTransition, MuspelLineOpacityModel, MuspelFormalSolver, build_muspel_line_model
export barklem_sigma_alpha, barklem_coefficient, effective_n, kurucz_label_orbital, atom_label_orbital, resolve_abo_broadening
export KuruczLine, KuruczLTEModel, WittmannKuruczState, TabulatedOpacityModel
export NLTEHydrogenState, NLTEKuruczState, synthesis_hydrogen
export KuruczLineCache, load_kurucz_linelist, select_kurucz_lines, add_opacity_emissivity!, planck_lambda
export AbstractSynthesizer, synthesize!, formal_solve!, ScalarFormalSolver, OpacityContributor, MixedIntensitySynthesizer, SynthesisCache, ThreadedSynthesisCache
export RegionSynthesisSetup, build_synthesis_setup, output_intensity_scale
export MockIntensitySynthesizer, MockPolarizedSynthesizer
export CameraGeometry, CameraMap, camera_apply, camera_adjoint, spectral_response, CameraDataset, CameraObservation
export AbstractObservationModel, apply_observation!, IdentityObservation
export GaussianPSFObservation, build_inversion_weights
export ForwardWorkspace, MockForwardModel, forward!
export DistributedAtmosphere, distribute_atmosphere, gather_atmosphere
export AbstractDistributedPopulationModel
export LocalDistributedPopulationModel, RootDistributedPopulationModel, CompositeDistributedPopulationModel, predict_distributed_populations!
export HybridForwardWorkspace, HybridForwardModel, HybridForwardTimings, gather_spectrum, distributed_chi2, distributed_regularization_penalty, distributed_regularization_vjp!
export distributed_memory_report
export FSDPModelSpec, FSDPServiceClient, FSDPFFNOModel
export launch_fsdp_service, close_fsdp_service!, launch_fsdp_population_models
export close_distributed_population_model!, close_model_resources!, abort_on_rank_failure
export distribute_observation
export ResidualLayout, residual!, VerticalRegularizationSpec, RegularizationSpec, regularization_penalty
export ControlMapSpec, ControlMapLayout, initial_parameters, parameter_nodefield
export project_parameters!, scaled_parameters, refine_control_maps, apply_control_maps!
export DistributedInversionProblem, ObjectiveComponents, ObjectiveEvaluation, evaluate_objective!
export PrototypeSolverOptions, PrototypeIterationRecord, PrototypeSolverState, PrototypeInversionResult
export write_prototype_diagnostics
export prototype_invert!, DirectionalDerivativeEstimate, DirectionalDerivativeReport
export centered_directional_validation
export MatrixFreeLinearization, apply_jvp, apply_vjp, DotProductReport, dot_product_validation
export node_expansion_vjp, accumulate_control_vjp!
export AbstractObjectiveGradient, ObjectiveGradientEvaluation, FiniteDifferenceObjectiveGradient
export objective_gradient!, TaylorRemainderSample, GradientTaylorReport, gradient_taylor_validation
export AtmosphereCotangent, HybridAdjointObjectiveGradient
export observation_vjp!, synthesis_vjp!, predict_distributed_populations_vjp!
export LBFGSSolverOptions, LBFGSIterationRecord, LBFGSSolverState, LBFGSInversionResult
export lbfgs_invert!, write_lbfgs_diagnostics, curvature_diagonal, regularization_curvature, probe_signs
export AtmosphereInputConfig, ObservedDataConfig, WeightInputConfig, OutputConfig, SynthesisGridConfig, SpectralSourceConfig, SpectralRegionConfig, wavelengths, RunConfig
export ControlMapConfig, build_control_layout
export POLARIZED_TERMS, polarized_opacity, RayField, ray_field, StokesFrame, stokes_frame, project_field, ray_field!,
    sample_ray_field!, camera_stokes!, camera_stokes_adjoint!, ZeemanLine, zeeman_line, add_polarized_opacity!, zeeman_profiles
export AbstractStokesSolver, DELOLinearSolver, DELOBezierSolver, STOKES_SOLVERS, stokes_solver, formal_solve_stokes!
export add_polarized_opacity_jvp!, add_polarized_opacity_vjp!
export ZeemanPattern, ls_term, lande_ls, effective_lande, zeeman_strength, zeeman_pattern, LARMOR_COEFFICIENT
export FFNOLine, ffno_atom_lines, ffno_region_lines, ffno_line_center_nm, describe_ffno_line
export load_config, dry_run_summary
export checkpoint!, restore_checkpoint
export analytic_residual_jacobian, spectrum_pullback, supports_analytic_derivatives
export LMSolverOptions, LMSolverState, LMInversionResult, lm_invert!, write_lm_diagnostics
export InversionInputBundle, InversionModelFactory, InversionRunResult, default_model_factory, build_default_model, load_model_factory
export ModelConfig, FFNOSpeciesConfig, ffno_species, ffno_atom_files, ffno_lines_by_region, synthesis_eos_library, synthesis_eos_build, synthesis_partition_functions,
    ffno_service_required, factory_service_required
export read_inversion_inputs, write_inversion_outputs, run_inversion!, run_inversion_files!

end
