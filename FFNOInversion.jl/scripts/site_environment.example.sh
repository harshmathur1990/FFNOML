#!/bin/bash
# A cluster's settings for submit_slurm.sh and run_slurm_inversion.sbatch. Copy it, edit it, and name it when submitting:
#   FFNO_SITE_ENV=/path/to/site.sh FFNOML_RUN_DIR=$run FFNO_INVERSION_CONFIG=$run/inversion.toml submit_slurm.sh
# It is sourced on the login node (FFNO_SITE_CONTEXT=login, for the preflight) and in the job (FFNO_SITE_CONTEXT=job).
# Every setting is optional; leave out what your cluster does not need.

# sbatch options added before those given to submit_slurm.sh (which override them), e.g. the account, the partition
# and a default layout. GPUs (--gpus-per-node) only for runs that predict populations with the FFNO service; a run of
# Kurucz lines or given populations only runs on CPUs (the preflight reports "FFNO service required"), e.g. on a CPU
# partition: give the GPU options on the submit command line, or keep a CPU site file beside this one.
FFNO_SBATCH_ARGS="--account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION"
# CPUs of a compute node: the preflight refuses layouts with more ranks x cpus-per-task than this
# export FFNO_CPUS_PER_NODE=128

if [[ "${FFNO_SITE_CONTEXT:-job}" == login ]]; then
    # the login node: the Julia that checks the run, and a depot of its own when login and compute nodes differ
    # module load julia
    # export FFNO_PREFLIGHT_JULIA=julia
    # export FFNO_PREFLIGHT_JULIA_DEPOT=/path/to/julia-depot-login
    :
else
    # the compute nodes: modules (MPI, CUDA, a C++ compiler), then the programs the job runs; CUDA, the Python and the
    # NCCL settings below only serve the FFNO service (FFNO_SERVICE_REQUIRED=1 in a job submitted by submit_slurm.sh)
    # module load openmpi cuda gcc
    export FFNO_JULIA=julia                         # Julia of the compute nodes
    export FFNO_FSDP_PYTHON=python3                 # Python with CUDA torch, for the FFNO service
    # export FFNO_CXX=g++                           # C++ compiler for the EOS library (not an MPI wrapper)
    # export FFNO_JULIA_DEPOT=/path/to/julia-depot  # the depot of the job's Julia packages
    # export FFNO_MUSPEL_DIR=/path/to/Muspel.jl     # a local Muspel checkout, when compute nodes cannot reach GitHub

    # MPI: options of the Julia ranks' srun, and the MPI ABI for MPI.jl when it cannot be detected
    # export FFNO_SRUN_ARGS="--mpi=pmix"
    # export FFNO_MPI_ABI=OpenMPI                   # or MPICH, MPItrampoline

    # the FFNO service's srun step and NCCL, e.g. on HPE Slingshot:
    # export FFNO_FSDP_SRUN_ARGS="--network=no_vni"
    # export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3 NCCL_CROSS_NIC=1 NCCL_NET_GDR_LEVEL=PHB FI_PROVIDER=cxi
    :
fi
