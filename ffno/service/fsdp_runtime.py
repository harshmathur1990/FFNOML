"""FSDP plus distributed-H-slab FFNO inference, input VJPs and input JVPs.

Each torchrun rank owns one spatial H slab. FSDP shards parameters, while the
distributed inference adapters preserve the global 2D Fourier operator and
provide differentiable collectives. FSDP alone would replicate the dominant
full-volume activations and is therefore not the inversion execution model.
"""

from contextlib import contextmanager
from functools import partial
import hashlib
import importlib
import os
from pathlib import Path

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    CheckpointWrapper,
    checkpoint_wrapper,
)

import ffno.distributed_inference as distributed_inference
from ffno.distributed_inference import enable_distributed_inference
from ffno.train_utils import (
    get_checkpoint_io_metadata,
    get_checkpoint_normalization,
    load_checkpoint,
)


INPUT_CHANNELS = ("temperature", "vx", "vy", "vz", "log10_ne", "log10_rho")
# The Julia client sends SI: T [K], velocities [m/s] and z [m]. The checkpoints were trained on
# log10 T, velocities in km/s (MULTI3D atmospheres; FFNONet._prepare_input_features) and z in Mm
# (FFNONet._normalize_z_scale). _model_inputs converts inside the differentiated forward pass, so
# VJP cotangents stay with respect to the SI quantities Julia sent.
Z_METRES_PER_MODEL_UNIT = 1.0e6
VELOCITY_M_S_PER_MODEL_UNIT = 1.0e3
LOG10_POPULATION_LIMIT = 37.0
# FFNO_FSDP_PRECISION / FFNO_BATCHED_PRECISION: the dtype the network runs in (None: as stored, float32)
PRECISIONS = {"float32": None, "bf16": torch.bfloat16}


def service_device_type():
    """FFNO_FSDP_DEVICE: "cuda" (the default, one GPU per rank, NCCL) or "cpu" (ranks on CPU hosts over gloo,
    whose RAM holds the slabs of a cube too large for the GPU hosts)."""
    kind = os.environ.get("FFNO_FSDP_DEVICE", "cuda")
    if kind not in ("cuda", "cpu"):
        raise ValueError(f"FFNO_FSDP_DEVICE must be cuda or cpu, got {kind!r}")
    return kind


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def check_precision(precision, devices):
    """A known precision, and bf16 only on GPUs that compute in bfloat16 natively: one that only emulates it (a T4,
    compute capability 7.5) is refused. CPUs are not checked."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
    if PRECISIONS[precision] is not torch.bfloat16:
        return
    for device in map(torch.device, devices):
        if device.type != "cuda":
            continue
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"precision bf16: {torch.cuda.get_device_name(device)} ({device}) has no native "
                                   f"bfloat16 support; use float32")


def _model_inputs(x, z):
    """(T, vx, vy, vz, log10 ne, log10 rho) and z in SI -> the checkpoints' training features."""
    features = torch.cat(
        (
            torch.log10(x[:, 0:1]),
            x[:, 1:4] / VELOCITY_M_S_PER_MODEL_UNIT,
            x[:, 4:6],
        ),
        dim=1,
    )
    return features, z / Z_METRES_PER_MODEL_UNIT


@contextmanager
def _without_activation_checkpointing(model):
    """Run the checkpoint-wrapped blocks directly. Under no_grad a JVP keeps no graph, so recomputation buys
    nothing, and the saved-tensor hooks of non-reentrant checkpointing do not take part in forward-mode AD."""
    wrappers = [m for m in model.modules() if isinstance(m, CheckpointWrapper)]
    saved = [w.checkpoint_fn for w in wrappers]
    try:
        for w in wrappers:
            w.checkpoint_fn = lambda module, *args, **kwargs: module(*args, **kwargs)
        yield
    finally:
        for w, fn in zip(wrappers, saved):
            w.checkpoint_fn = fn


def linear_populations(log10_populations):
    """10^log10 n, within what the service's float32 can hold. Far from its training data the FFNO can predict 10^45; synthesis then scales such a cell's levels to what rho holds."""
    return torch.pow(10.0, log10_populations.clamp(-LOG10_POPULATION_LIMIT, LOG10_POPULATION_LIMIT))


class DistributedFSDPBackend:
    """One persistent FFNO model collectively owned by all torchrun ranks."""

    def __init__(
        self,
        checkpoint_path,
        factory_module,
        factory_name,
        level_names,
        factory_kwargs=None,
        require_multi_gpu=True,
        diagnostics=None,
        name="model",
        precision="float32",
    ):
        check_precision(precision, [])
        self.precision = precision
        if not (dist.is_available() and dist.is_initialized()):
            raise RuntimeError(
                "DistributedFSDPBackend requires initialized torch.distributed"
            )
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        if require_multi_gpu and self.world_size < 2:
            raise RuntimeError("FSDP FFNO inversion requires at least two GPU processes")
        self.local_rank = int(os.environ.get("LOCAL_RANK", self.rank))
        if service_device_type() == "cpu":
            self.device = torch.device("cpu")
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("FSDP FFNO inversion requires CUDA (or FFNO_FSDP_DEVICE=cpu)")
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device("cuda", self.local_rank)
        check_precision(precision, [self.device])

        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.checkpoint_loaded_locally = self.rank == 0
        # Only torchrun rank 0 reads the full checkpoint.  FSDP's
        # sync_module_states broadcast initializes the other ranks while the
        # constructor immediately shards each wrapped unit.  Loading the
        # checkpoint independently on every GPU would defeat the purpose of
        # the multi-GPU production path during startup.
        checkpoint = (
            load_checkpoint(self.checkpoint_path, map_location="cpu")
            if self.rank == 0
            else None
        )
        startup = [
            {
                "normalization": get_checkpoint_normalization(checkpoint),
                "io_metadata": get_checkpoint_io_metadata(checkpoint),
                "checkpoint_hash": hashlib.sha256(
                    Path(self.checkpoint_path).read_bytes()
                ).hexdigest(),
            }
            if self.rank == 0
            else None
        ]
        dist.broadcast_object_list(startup, src=0, device=self.device)
        normalization = startup[0]["normalization"]
        io_metadata = startup[0]["io_metadata"]
        if normalization is None or io_metadata is None:
            raise RuntimeError("checkpoint must contain normalization_stats and io_metadata")
        if int(io_metadata["Cin"]) != len(INPUT_CHANNELS):
            raise RuntimeError(
                f"checkpoint Cin={io_metadata['Cin']} does not match {INPUT_CHANNELS}"
            )
        self.level_names = tuple(str(value) for value in level_names)
        if int(io_metadata["Cout"]) != len(self.level_names):
            raise RuntimeError("checkpoint Cout differs from configured level_names")

        module = importlib.import_module(factory_module)
        factory = getattr(module, factory_name)
        kwargs = dict(factory_kwargs or {})
        raw_model = factory(
            Cin=int(io_metadata["Cin"]),
            Cout=int(io_metadata["Cout"]),
            device="cpu",
            **kwargs,
        )
        if self.rank == 0:
            raw_model.load_state_dict(checkpoint["model_state"], strict=True)
            del checkpoint
        self.full_parameter_count = sum(
            parameter.numel() for parameter in raw_model.parameters()
        )
        if PRECISIONS[precision] is not None:
            # Weights and activations in bfloat16 (on every rank, before sync_module_states). The buffers (input/output
            # normalisation, wavenumbers, particle masses) stay float32, and so does the arithmetic the model keeps in
            # float32 whatever its dtype: heights, phases and quadrature, FFTs, normalisation statistics, the frequency
            # MLPs and the last head layer.
            raw_model.to(PRECISIONS[precision])
            for module in raw_model.modules():
                for key, buffer in module._buffers.items():
                    if buffer is not None and buffer.is_floating_point():
                        module._buffers[key] = buffer.float()
        raw_model.eval()
        # the allocator keeps its cache between layers (distributed_inference.RELEASE_CACHE); FFNO_FSDP_RELEASE_CACHE=1
        # gives it back after every large step, for a GPU too small to hold it
        distributed_inference.RELEASE_CACHE = os.environ.get("FFNO_FSDP_RELEASE_CACHE", "0") == "1"
        raw_model = enable_distributed_inference(raw_model)

        if bool(raw_model.checkpoint_blocks):
            # A VJP recomputes a checkpointed block's forward in its backward; one kept whole holds its activations
            # instead and skips that. The last block's backward comes first, while the activations it would recompute
            # are the only ones held, so keeping it whole costs almost no memory (+3%, T4 test); each further block
            # adds about the peak of a fully checkpointed VJP. FFNO_FSDP_UNCHECKPOINTED_BLOCKS: how many of the last
            # blocks are kept whole (default 1; 0 checkpoints all).
            whole = int(os.environ.get("FFNO_FSDP_UNCHECKPOINTED_BLOCKS", "1"))
            checkpointed = max(0, len(raw_model.blocks) - whole)
            raw_model.blocks = torch.nn.ModuleList(
                checkpoint_wrapper(block, checkpoint_impl=CheckpointImpl.NO_REENTRANT) if i < checkpointed else block
                for i, block in enumerate(raw_model.blocks)
            )
            raw_model.external_block_checkpointing = True

        # FSDP must wrap the checkpoint wrapper, producing FSDP(checkpoint(block)). Wrapping the inner block instead
        # would produce the unsupported checkpoint(FSDP(block)) composition; a block kept whole is wrapped itself.
        top_blocks = {id(block) for block in raw_model.blocks}
        auto_wrap_policy = partial(
            lambda_auto_wrap_policy,
            lambda_fn=lambda module: id(module) in top_blocks,
        )
        if self.device.type == "cpu":
            # On CPU hosts every rank keeps the whole model (a few MB next to the slabs): rank 0's weights are broadcast.
            for tensor in raw_model.state_dict().values():
                dist.broadcast(tensor, 0)
            self.model = raw_model
        else:
            self.model = FSDP(
                raw_model,
                auto_wrap_policy=auto_wrap_policy,
                device_id=self.device,
                sharding_strategy=ShardingStrategy.FULL_SHARD,
                use_orig_params=True,
                limit_all_gathers=True,
                sync_module_states=True,
            )
        self.model.eval()
        self.diagnostics = diagnostics
        self.hook_handles = (
            diagnostics.install_model_hooks(name, self.model, self.device)
            if diagnostics is not None
            else []
        )
        self.local_parameter_count = sum(
            parameter.numel() for parameter in self.model.parameters()
        )

        def normalized(name):
            return torch.as_tensor(
                normalization[name], dtype=torch.float32, device=self.device
            )[None, :, None, None, None]

        self.mean_x = normalized("mean_X")
        self.std_x = normalized("std_X")
        self.mean_y = normalized("mean_Y")
        self.std_y = normalized("std_Y")
        if torch.any(self.std_x <= 0) or torch.any(self.std_y <= 0):
            raise RuntimeError(
                "checkpoint normalization standard deviations must be positive"
            )
        self.checkpoint_hash = startup[0]["checkpoint_hash"]
        self.load_count = 1
        self.call_count = 0
        dist.barrier()

    def describe(self):
        return {
            "backend": "fsdp_distributed_h_slab",
            "precision": self.precision,
            "input_channels": INPUT_CHANNELS,
            "level_names": self.level_names,
            "checkpoint_hash": self.checkpoint_hash,
            "checkpoint_loaded_locally": self.checkpoint_loaded_locally,
            "device": str(self.device),
            "world_size": self.world_size,
            "fsdp_enabled": isinstance(self.model, FSDP),
            "sharding_strategy": str(self.model.sharding_strategy) if isinstance(self.model, FSDP) else "replicated",
            "full_parameter_count": self.full_parameter_count,
            "local_parameter_count": self.local_parameter_count,
            "output_representation": "linear_population_m3",
        }

    def _inputs(self, features, z_scale, *, requires_grad):
        features = np.asarray(features, dtype=np.float32)
        z_scale = np.asarray(z_scale, dtype=np.float32)
        if features.ndim != 4 or features.shape[0] != len(INPUT_CHANNELS):
            raise ValueError(
                "local features must have shape (6,nz,nx_local,ny)"
            )
        if tuple(features.shape[1:]) != tuple(z_scale.shape):
            raise ValueError(
                "local z_scale must have shape (nz,nx_local,ny)"
            )
        if features.shape[-1] // 2 + 1 < self.world_size:
            raise ValueError(
                "FFNO rfft width must provide at least one frequency bin per "
                f"distributed rank: ny={features.shape[-1]} world={self.world_size}"
            )
        if not np.isfinite(features).all() or not np.isfinite(z_scale).all():
            raise ValueError("FSDP FFNO request contains NaN or Inf")
        if not (features[0] > 0).all():
            raise ValueError("FSDP FFNO request temperature must be positive")
        x = torch.as_tensor(features, device=self.device)[None]
        z = torch.as_tensor(z_scale, device=self.device)[None]
        x.requires_grad_(requires_grad)
        z.requires_grad_(requires_grad)
        return x, z

    def _forward_linear(self, x, z, dx, dy):
        dx_tensor = torch.as_tensor(
            float(dx), dtype=torch.float32, device=self.device
        )
        dy_tensor = torch.as_tensor(
            float(dy), dtype=torch.float32, device=self.device
        )
        # x and z stay the autograd leaves in SI, so VJP gradients are per K, per m/s and per metre
        features, z_model = _model_inputs(x, z)
        pred_normalized = self.model(
            (features - self.mean_x) / self.std_x,
            z_model,
            dx_tensor,
            dy_tensor,
        )
        pred_log = pred_normalized * self.std_y + self.mean_y
        return linear_populations(pred_log)

    @staticmethod
    def _canonical_populations(populations):
        return (
            populations[0]
            .permute(1, 2, 3, 0)
            .float()
            .detach()
            .cpu()
            .numpy()
        )

    def predict_local(self, features, z_scale, dx, dy):
        x, z = self._inputs(features, z_scale, requires_grad=False)
        with torch.no_grad():
            populations = self._forward_linear(x, z, dx, dy)
        if not torch.isfinite(populations).all() or torch.any(populations <= 0):
            raise RuntimeError(
                "FSDP FFNO returned non-positive or non-finite populations"
            )
        synchronize(self.device)
        self.call_count += 1
        return self._canonical_populations(populations)

    def vjp_local(self, features, z_scale, dx, dy, population_cotangent, *, fixed_heights=False):
        """fixed_heights: the caller discards the height cotangent (a fixed population mesh), so z gets no gradient
        and returns zeros; the height operator then keeps one shared quadrature for columns on the same heights
        instead of building per-column Fourier weights."""
        x, z = self._inputs(features, z_scale, requires_grad=True)
        if fixed_heights:
            z.requires_grad_(False)
        population_cotangent = np.asarray(
            population_cotangent, dtype=np.float32
        )
        expected = tuple(z_scale.shape) + (len(self.level_names),)
        if tuple(population_cotangent.shape) != expected:
            raise ValueError(
                "local population_cotangent has shape "
                f"{population_cotangent.shape}; expected {expected}"
            )
        if not np.isfinite(population_cotangent).all():
            raise ValueError("FSDP FFNO VJP cotangent contains NaN or Inf")
        populations = self._forward_linear(x, z, dx, dy)
        cotangent = torch.as_tensor(
            population_cotangent, device=self.device
        ).permute(3, 0, 1, 2)[None]
        # A backward pass must reach the FSDP parameter accumulators even
        # though this API only returns input gradients.  Restricting
        # torch.autograd.grad() to (x, z) can prune those accumulators and skip
        # FSDP's post-backward reshard/cleanup hooks, corrupting later service
        # calls.  Run the ordinary backward lifecycle, retain the leaf input
        # gradients, and discard the unused parameter gradients immediately.
        self.model.zero_grad(set_to_none=True)
        torch.autograd.backward(populations, grad_tensors=cotangent)
        feature_gradient = x.grad
        z_gradient = torch.zeros_like(z) if fixed_heights else z.grad
        if feature_gradient is None or z_gradient is None:
            raise RuntimeError("FSDP FFNO VJP did not produce input gradients")
        if (
            not torch.isfinite(feature_gradient).all()
            or not torch.isfinite(z_gradient).all()
        ):
            raise RuntimeError("FSDP FFNO VJP returned NaN or Inf")
        synchronize(self.device)
        feature_gradient = feature_gradient[0].float().detach().cpu().numpy()
        z_gradient = z_gradient[0].float().detach().cpu().numpy()
        self.model.zero_grad(set_to_none=True)
        self.call_count += 1
        return {
            "features": feature_gradient,
            "z_scale": z_gradient,
        }

    def jvp_local(self, features, z_scale, dx, dy, feature_tangent):
        """Forward-mode derivative of the populations along `feature_tangent` (the SI feature units of
        `features`; the heights stay fixed), from dual tensors carried through the whole network."""
        x, z = self._inputs(features, z_scale, requires_grad=False)
        feature_tangent = np.asarray(feature_tangent, dtype=np.float32)
        if feature_tangent.shape != features.shape:
            raise ValueError(
                f"local feature_tangent has shape {feature_tangent.shape}; expected {features.shape}"
            )
        if not np.isfinite(feature_tangent).all():
            raise ValueError("FSDP FFNO JVP tangent contains NaN or Inf")
        tangent = torch.as_tensor(feature_tangent, device=self.device)[None]
        # no_grad does not affect forward-mode AD; it only stops a reverse graph from being recorded.
        with torch.no_grad(), _without_activation_checkpointing(self.model), fwAD.dual_level():
            populations = self._forward_linear(fwAD.make_dual(x, tangent), z, dx, dy)
            population_tangent = fwAD.unpack_dual(populations).tangent
        if population_tangent is None:
            raise RuntimeError("FSDP FFNO JVP produced no population tangent")
        if not torch.isfinite(population_tangent).all():
            raise RuntimeError("FSDP FFNO JVP returned NaN or Inf")
        synchronize(self.device)
        self.call_count += 1
        return self._canonical_populations(population_tangent)
