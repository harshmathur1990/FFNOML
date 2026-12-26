"""Distributed-H-slab FFNO inference, input VJPs and input JVPs.

Each torchrun rank owns one spatial H slab and a frozen copy of the model (a few MB next to the slabs). The distributed
inference adapters preserve the global 2D Fourier operator and provide differentiable collectives. Sharding the
parameters (FSDP) gathered every block's weights in each forward and recomputation, and its hooks required a full
backward pass with weight gradients; the input gradients alone are cheaper (VJP -21%, peak memory -23%, 4 T4s).
"""

import hashlib
import importlib
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD
from torch.profiler import record_function
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
from torch.utils.checkpoint import checkpoint

import ffno.distributed_inference as distributed_inference
from ffno.distributed_inference import (DEVICE_MEMORY_FRACTION, DistributedSpectralConv2dFull, _height_layout,
                                        _linear_collective, free_device_memory)
from ffno.models.ffno_model import depth_weights
from ffno.service import ffno_passes as passes
from ffno.service.ffno_passes import LOG10_POPULATION_LIMIT, linear_populations  # noqa: F401  (re-exported)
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


# Peak device memory of a resident request in hidden fields of the rank's slab (4 bytes x width x levels x rows x
# columns), measured on T4s and MI100s (JVP 48-52, VJP 71-76 with checkpointed blocks), with a margin
RESIDENT_FIELDS = {"PREDICT": 32, "JVP": 60, "VJP": 86}


def linearisation_enabled():
    """FFNO_LINEARISATION: the resident backend keeps the linearisation (default 1; 0 turns it off)."""
    return os.environ.get("FFNO_LINEARISATION", "1") != "0"


def linearisation_log_ranks():
    """FFNO_LINEARISATION_LOG: the ranks that print the linearisation's events, rank0 (the default), all or none."""
    ranks = os.environ.get("FFNO_LINEARISATION_LOG", "rank0")
    if ranks not in ("rank0", "all", "none"):
        raise ValueError(f"FFNO_LINEARISATION_LOG must be rank0, all or none, got {ranks!r}")
    return ranks


def _sum_over_ranks(values):
    """A pass's moment sums summed over the ranks, in one all_reduce (in a JVP its tangents in a second one)."""
    if not values:
        return values
    flat = torch.cat([v.reshape(-1) for v in values])
    flat = _linear_collective(lambda u: dist_nn.all_reduce(u, op=dist.ReduceOp.SUM), flat)
    return tuple(part.view_as(v) for part, v in zip(flat.split([v.numel() for v in values]), values))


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
        # Only torchrun rank 0 reads the full checkpoint and broadcasts the weights: loading it independently on every
        # GPU would make startup slower with every rank.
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
            # Weights and activations in bfloat16 (on every rank, before the broadcast). The buffers (input/output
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
        # A VJP recomputes a checkpointed block's forward in its backward; one kept whole holds its activations
        # instead and skips that. The last block's backward comes first, while the activations it would recompute are
        # the only ones held, so keeping it whole costs almost no memory (+3%, T4 test); each further block adds about
        # the peak of a fully checkpointed VJP. FFNO_FSDP_UNCHECKPOINTED_BLOCKS: how many of the last blocks are kept
        # whole (default 1; 0 checkpoints all).
        whole = int(os.environ.get("FFNO_FSDP_UNCHECKPOINTED_BLOCKS", "1"))
        self.checkpointed = max(0, len(raw_model.blocks) - whole) if raw_model.checkpoint_blocks else 0
        self.name = name

        # Every rank keeps the whole model, frozen: rank 0's weights are broadcast.
        raw_model.to(self.device)
        raw_model.requires_grad_(False)
        for tensor in raw_model.state_dict().values():
            dist.broadcast(tensor, 0)
        self.model = raw_model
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
        self._linearisation = None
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
            "sharding_strategy": "replicated",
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

    def _forward_linear(self, x, z, dx, dy, kept=None, keep=None):
        """Linear populations [1, levels, D, H_local, W] of this rank's slab: the passes of ffno_passes on the whole slab
        (Eager), with the normalization moments summed over the ranks and the 2D spectral operator's transposes. kept,
        keep: the blocks' core outputs (ffno_passes.network)."""
        # x and z stay the autograd leaves in SI, so VJP gradients are per K, per m/s and per metre
        features, z_model = _model_inputs(x, z)
        z_model = z_model[:, None]
        span, shared = _height_layout(z_model)
        run = passes.Eager(self.model, z_model, self.std_y[0], self.mean_y[0],
                           reduce=_sum_over_ranks if self.world_size > 1 else None,
                           spectral_core=lambda spec, x, dx, dy: DistributedSpectralConv2dFull(spec).core(x, dx, dy),
                           span=span, shared=shared, chunk=self._chunks(z_model))
        return passes.network(run, (features - self.mean_x) / self.std_x, z_model, depth_weights(z_model),
                              float(dx), float(dy), run_block=self._run_block, kept=kept, keep=keep)

    def _held_cores(self, features, z_scale, dx, dy):
        """The blocks' kept core outputs if every rank holds them at these inputs, else None (and released). Every rank
        decides together: a slab's hidden fields depend on every rank's inputs (the 2D Fourier operator and the
        normalisation statistics), and the cores' collectives run on tangents alone with them."""
        held = self._linearisation
        same = (held is not None and held["spacing"] == (float(dx), float(dy))
                and np.array_equal(held["features"], features) and np.array_equal(held["z"], z_scale))
        if self._on_every_rank(same):
            self._log_linearisation("HIT")
            return held["cores"]
        self.forget_linearisation("inputs changed on another rank" if same else "inputs changed")
        return None

    def _room_for_cores(self, z_scale):
        """Whether every rank's free memory holds the cores' 2 n_blocks hidden fields of its slab next to a resident
        VJP's peak (RESIDENT_FIELDS)."""
        free = free_device_memory(self.device)
        field = 4 * self.model.lift[0].out_channels * np.asarray(z_scale).size
        need = (2 * len(self.model.blocks) + RESIDENT_FIELDS["VJP"]) * field
        room = self._on_every_rank(free is None or need <= DEVICE_MEMORY_FRACTION * free)
        if not room:
            self._log_linearisation("SKIP", reason="insufficient memory", need_gib=f"{need / 2 ** 30:.2f}",
                                    usable_gib=f"{DEVICE_MEMORY_FRACTION * free / 2 ** 30:.2f}" if free else "n/a")
        return room

    def _keep_cores(self, features, z_scale, dx, dy, found):
        self._linearisation = {
            "features": np.array(features, dtype=np.float32), "z": np.array(z_scale, dtype=np.float32),
            "spacing": (float(dx), float(dy)),
            "cores": found}
        self._log_linearisation("BUILD", seconds=f"{time.perf_counter() - self._building:.1f}")

    def forget_linearisation(self, reason="released"):
        """Release the kept core outputs."""
        if self._linearisation is not None:
            retained = self.linearisation_bytes()
            self._linearisation = None
            self._log_linearisation("EVICT", reason=reason, released_gib=f"{retained / 2 ** 30:.3f}")

    def _log_linearisation(self, event, **fields):
        """One FFNO_LINEARISATION_<event> line for this model with the memory retained after it, on the ranks
        FFNO_LINEARISATION_LOG names. BUILD: kept by the product that just ran (its seconds); HIT: a product uses it;
        EVICT: released (reason); SKIP: not kept, too little memory."""
        ranks = linearisation_log_ranks()
        if ranks == "all" or (ranks == "rank0" and self.rank == 0):
            text = "".join(f" {key}={value!r}" if key == "reason" else f" {key}={value}" for key, value in fields.items())
            print(f"FFNO_LINEARISATION_{event} model={self.name} rank={self.rank}{text} "
                  f"retained_gib={self.linearisation_bytes() / 2 ** 30:.3f}", flush=True)

    def release_linearisation_unless(self, features, z_scale):
        """Release the kept core outputs unless this rank's are at these inputs (no collective): before a derivative is
        sized, so that the free memory it is judged by is what it will have. Where the inputs match they stay, and
        count as used; a rank whose neighbours' inputs changed releases its own in the request (_held_cores)."""
        held = self._linearisation
        if held is not None and not (np.array_equal(held["features"], features) and np.array_equal(held["z"], z_scale)):
            self.forget_linearisation("inputs changed")

    def linearisation_bytes(self):
        held = self._linearisation
        return 0 if held is None else sum(u.numel() * u.element_size() for block in held["cores"] for u in block.values())

    def _on_every_rank(self, flag):
        value = torch.tensor([1.0 if flag else 0.0], device=self.device)
        if self.world_size > 1:
            dist.all_reduce(value, op=dist.ReduceOp.MIN)
        return bool(value.item())

    def _cores(self, features, z_scale, dx, dy):
        """(kept, keep) for _forward_linear: the held core outputs at these inputs, or a list to keep this request's in
        (FFNO_LINEARISATION=1, the default, and room for them), or neither."""
        if not linearisation_enabled():
            self.forget_linearisation("FFNO_LINEARISATION=0")
            return None, None
        kept = self._held_cores(features, z_scale, dx, dy)
        if kept is not None:
            return kept, None
        self._building = time.perf_counter()
        return None, ([] if self._room_for_cores(z_scale) else None)

    def _run_block(self, run, x, z, weights, dx, dy, index, kept=None, keep=None):
        stage = f"blocks.{index}"
        if self.diagnostics is not None:
            self.diagnostics.record("stage_begin", model=self.name, stage=stage)
        if index < self.checkpointed and torch.is_grad_enabled():
            # the core outputs are kept from the forward, not from the recomputation in the backward
            once = [keep]

            def forward(x, z, w):
                found, once[0] = once[0], None
                return passes.block(run, x, z, w, dx, dy, index, kept=kept, keep=found)
            x = checkpoint(forward, x, z, weights, use_reentrant=False)
        else:
            x = passes.block(run, x, z, weights, dx, dy, index, kept=kept, keep=keep)
        if keep is not None:
            # the primal alone, released from the JVP's tangent and the VJP's graph as soon as the block is done
            keep.update({name: fwAD.unpack_dual(u).primal.detach() for name, u in keep.items()})
        if self.diagnostics is not None:
            self.diagnostics.record("stage_end", model=self.name, stage=stage)
        return x

    def _chunks(self, z):
        """chunk(axis, fields) for Eager: the levels and rows of the slab a pass takes at a time, so that
        FFNO_FSDP_PASS_COPIES (default 24) hidden fields of that size fit in DEVICE_MEMORY_FRACTION of the free device
        memory. Decided once per request, the smallest over the ranks: a pass with a collective (the spectral one) must
        take the same on every rank, and a checkpointed block's recomputation the same as its forward."""
        free = free_device_memory(self.device)
        if free is None:
            return None
        _, _, depth, rows, columns = z.shape
        width = self.model.lift[0].out_channels
        budget = DEVICE_MEMORY_FRACTION * free / int(os.environ.get("FFNO_FSDP_PASS_COPIES", "24"))
        steps = torch.tensor([budget // (4 * width * rows * columns), budget // (4 * width * depth * columns)],
                             dtype=torch.float64, device=self.device)
        if self.world_size > 1:
            dist.all_reduce(steps, op=dist.ReduceOp.MIN)
        depth_step, row_step = (max(1, int(s)) for s in steps.tolist())
        return lambda axis, fields: depth_step if axis == 1 else row_step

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
        with record_function("ffno.inputs"):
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
        # the cores are linear in their gated input only for constant heights
        kept, keep = self._cores(features, z_scale, dx, dy) if fixed_heights else (None, None)
        with record_function("ffno.forward"):
            populations = self._forward_linear(x, z, dx, dy, kept=kept, keep=keep)
        cotangent = torch.as_tensor(
            population_cotangent, device=self.device
        ).permute(3, 0, 1, 2)[None]
        # frozen weights: autograd computes the input gradients only
        with record_function("ffno.backward"):
            gradients = torch.autograd.grad(populations, (x,) if fixed_heights else (x, z), cotangent)
        feature_gradient = gradients[0]
        z_gradient = torch.zeros_like(z) if fixed_heights else gradients[1]
        if feature_gradient is None or z_gradient is None:
            raise RuntimeError("FSDP FFNO VJP did not produce input gradients")
        if (
            not torch.isfinite(feature_gradient).all()
            or not torch.isfinite(z_gradient).all()
        ):
            raise RuntimeError("FSDP FFNO VJP returned NaN or Inf")
        if keep is not None:
            self._keep_cores(features, z_scale, dx, dy, keep)
        synchronize(self.device)
        with record_function("ffno.to_host"):
            feature_gradient = feature_gradient[0].float().detach().cpu().numpy()
            z_gradient = z_gradient[0].float().detach().cpu().numpy()
        self.call_count += 1
        return {
            "features": feature_gradient,
            "z_scale": z_gradient,
        }

    def jvp_local(self, features, z_scale, dx, dy, feature_tangent):
        """Forward-mode derivative of the populations along `feature_tangent` (the SI feature units of
        `features`; the heights stay fixed), from dual tensors carried through the whole network."""
        with record_function("ffno.inputs"):
            x, z = self._inputs(features, z_scale, requires_grad=False)
        feature_tangent = np.asarray(feature_tangent, dtype=np.float32)
        if feature_tangent.shape != features.shape:
            raise ValueError(
                f"local feature_tangent has shape {feature_tangent.shape}; expected {features.shape}"
            )
        if not np.isfinite(feature_tangent).all():
            raise ValueError("FSDP FFNO JVP tangent contains NaN or Inf")
        tangent = torch.as_tensor(feature_tangent, device=self.device)[None]
        kept, keep = self._cores(features, z_scale, dx, dy)
        # no_grad does not affect forward-mode AD; it only stops a reverse graph from being recorded.
        with torch.no_grad(), fwAD.dual_level(), passes.split_dual_products(), record_function("ffno.forward_dual"):
            populations = self._forward_linear(fwAD.make_dual(x, tangent), z, dx, dy, kept=kept, keep=keep)
            population_tangent = fwAD.unpack_dual(populations).tangent
            if keep is not None:
                self._keep_cores(features, z_scale, dx, dy, keep)
        if population_tangent is None:
            raise RuntimeError("FSDP FFNO JVP produced no population tangent")
        if not torch.isfinite(population_tangent).all():
            raise RuntimeError("FSDP FFNO JVP returned NaN or Inf")
        synchronize(self.device)
        self.call_count += 1
        with record_function("ffno.to_host"):
            return self._canonical_populations(population_tangent)
