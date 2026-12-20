"""One checkpoint in the FFNO service, run resident or streamed, chosen per request.

Every rank of the service holds an x-slab of the map (one rank: the whole map) and a frozen copy of the model. A
request runs on each rank's slab either

    resident   DistributedFSDPBackend: the passes of ffno_passes on the whole slab in device memory (Eager), with
               autograd and forward-mode AD through them; the fastest, when the slab's working set fits
    stream     BatchedFFNOBackend: the slab's hidden fields in host RAM, through the GPUs in batches; any size host RAM
               holds. One rank streams through every visible GPU (threads); a rank of several through its own GPU.

auto (FFNO_SERVICE_MODE, the default) takes resident when its estimated working set fits in DEVICE_MEMORY_FRACTION
of every rank's free device memory, decided by all ranks together (a rank running out of memory inside a collective
would leave the others waiting). The JVPs and VJPs of one linearisation take one path: an inversion's Gauss-Newton
products pair them, and the two paths agree only to float32 (their adjoint test <J v, w> = <v, J^T w> to 1e-5 across
paths, 1e-7 within one). So a JVP is judged by the VJP's working set, and the path decided for the first derivative at
the inputs the service holds is kept for every later one at those inputs (the same arrays: SAME_INPUTS requests), however
the free memory changes meanwhile. One rank also falls back to streaming when a resident request runs out of memory,
and keeps streaming at those inputs. FFNO_SERVICE_MODE=resident or stream forces one.
"""
import gc
import importlib
import os

import torch
import torch.distributed as dist

from ffno.distributed_inference import DEVICE_MEMORY_FRACTION, free_device_memory
from ffno.service.batched_backend import BatchedFFNOBackend, _is_out_of_memory
from ffno.service.fsdp_runtime import RESIDENT_FIELDS, DistributedFSDPBackend  # noqa: F401  (re-exported)


class ServiceModel:
    def __init__(self, model, *, group, diagnostics=None, precision="float32", log=print):
        """model: the manifest's entry (checkpoint_path, level_names, factory_module, factory_name, factory_kwargs);
        group: a gloo group of all ranks for the strategy's agreement."""
        self.spec, self.group, self.log = model, group, log
        self.name = str(model["name"])
        self.mode = os.environ.get("FFNO_SERVICE_MODE", "auto")
        if self.mode not in ("auto", "resident", "stream"):
            raise ValueError(f"FFNO_SERVICE_MODE must be auto, resident or stream, got {self.mode!r}")
        self.resident = DistributedFSDPBackend(
            checkpoint_path=model["checkpoint_path"],
            factory_module=model.get("factory_module", "ffno.model_factory"),
            factory_name=model.get("factory_name", "create_ffno3d"),
            level_names=model["level_names"],
            factory_kwargs=model.get("factory_kwargs", {}),
            require_multi_gpu=False,
            diagnostics=diagnostics,
            name=self.name,
            precision=precision,
        )
        self.level_names, self.precision = self.resident.level_names, precision
        self.world = dist.get_world_size()
        self._streamed = None
        self._derivative_path = None        # (features, z, path) of the linearisation held

    @property
    def streamed(self):
        if self._streamed is None:
            factory = getattr(importlib.import_module(self.spec.get("factory_module", "ffno.model_factory")),
                              self.spec.get("factory_name", "create_ffno3d"))
            kwargs = dict(self.spec.get("factory_kwargs", {}))
            device = self.resident.device
            if device.type == "cpu":
                devices = ["cpu"]
            elif self.world == 1:              # one rank streams through every visible GPU
                devices = ([d for d in os.environ.get("FFNO_BATCHED_DEVICES", "").split(",") if d]
                           or [f"cuda:{i}" for i in range(torch.cuda.device_count())])
            else:
                devices = [str(device)]
            self._streamed = BatchedFFNOBackend(
                self.spec["checkpoint_path"],
                lambda Cin, Cout, device: factory(Cin=Cin, Cout=Cout, device=device, **kwargs),
                devices=devices,
                chunk_depth=int(os.environ.get("FFNO_BATCHED_CHUNK_DEPTH", "16")),
                chunk_rows=int(os.environ.get("FFNO_BATCHED_CHUNK_ROWS", "4")),
                precision=self.precision, log=self.log)
        return self._streamed

    def describe(self):
        return self.resident.describe()

    def _fits(self, operation, z_local):
        """Whether a resident request fits on every rank (all ranks take part)."""
        depth, rows, columns = z_local.shape
        width = self.resident.model.lift[0].out_channels
        fields = RESIDENT_FIELDS["VJP" if operation == "JVP" else operation]
        need = fields * 4 * width * depth * rows * columns + 2**30
        free = free_device_memory(self.resident.device)
        fits = torch.tensor([1.0 if free is None or need <= DEVICE_MEMORY_FRACTION * free else 0.0])
        if self.world > 1:
            dist.all_reduce(fits, op=dist.ReduceOp.MIN, group=self.group)
        return bool(fits.item()), need, free

    def _run(self, operation, features, z_local, resident, streamed):
        held = self._derivative_path
        derivative = operation != "PREDICT"
        if self.mode != "auto":
            path, need, free = self.mode, None, None
        elif derivative and held is not None and held[0] is features and held[1] is z_local:
            path, need, free = held[2], None, None          # every rank holds the same inputs: no agreement needed
        else:
            if derivative:
                # kept core outputs at other inputs are released before the request is sized; at these inputs they stay
                self.resident.release_linearisation_unless(features, z_local)
            fits, need, free = self._fits(operation, z_local)
            path = "resident" if fits else "stream"
        if derivative:
            self._derivative_path = (features, z_local, path)
        if path == "resident":
            try:
                result = resident()
            except RuntimeError as error:
                if self.mode != "auto" or self.world > 1 or not _is_out_of_memory(error):
                    raise
                del error
                self.resident.forget_linearisation("out of memory")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if derivative:
                    self._derivative_path = (features, z_local, "stream")
                path = "stream (resident ran out of memory)"
            else:
                self._log(operation, path, need, free)
                return result
        self._log(operation, path, need, free)
        return streamed()

    def _log(self, operation, path, need, free):
        if dist.get_rank() == 0:
            estimate = "" if need is None else f" estimated_bytes={need} free_bytes={free}"
            self.log(f"FFNO_SERVICE_EXECUTION model={self.name} operation={operation} path={path}{estimate}")

    def predict(self, features, z, dx, dy):
        return self._run("PREDICT", features, z, lambda: self.resident.predict_local(features, z, dx, dy),
                         lambda: self.streamed.predict_si(features, z, dx, dy))

    def jvp(self, features, z, dx, dy, tangent):
        return self._run("JVP", features, z, lambda: self.resident.jvp_local(features, z, dx, dy, tangent),
                         lambda: self.streamed.jvp_si(features, z, dx, dy, tangent))

    def vjp(self, features, z, dx, dy, cotangent, *, fixed_heights=False):
        return self._run("VJP", features, z,
                         lambda: self.resident.vjp_local(features, z, dx, dy, cotangent, fixed_heights=fixed_heights),
                         lambda: self.streamed.vjp_si(features, z, dx, dy, cotangent, fixed_heights=fixed_heights,
                                                      checkpoint_directory=os.environ.get("FFNO_BATCHED_CHECKPOINT_DIR")
                                                      or None))
