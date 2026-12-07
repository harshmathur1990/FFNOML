"""Prefer the original unbatched FFNO; stream only when GPU memory requires it."""
import gc
import math

import numpy as np
import torch

from ffno.service.batched_backend import BatchedFFNOBackend, _is_out_of_memory, precision_context
from ffno.service.fsdp_runtime import linear_populations, VELOCITY_M_S_PER_MODEL_UNIT, Z_METRES_PER_MODEL_UNIT


class AdaptiveFFNOBackend(BatchedFFNOBackend):
    """Auto selects the original whole-network path or globally coupled streaming.

    Full mode forbids fallback. Stream mode enables controlled reference checks.
    Predictions, JVPs and VJPs have separate memory estimates and OOM histories.
    Chunk limits apply only to streaming; none means use the complete independent
    axis initially, subdividing that operation on OOM.
    """

    def __init__(self, checkpoint_path, factory, *, devices=None, chunk_depth=None,
                 chunk_rows=None, mode="auto", memory_fraction=0.75,
                 memory_budget_bytes=None, precision="float32", log=print):
        if mode not in ("auto", "full", "stream"):
            raise ValueError("execution mode must be auto, full, or stream")
        if not 0 < memory_fraction <= 1:
            raise ValueError("memory_fraction must be in (0,1]")
        if memory_budget_bytes is not None and memory_budget_bytes < 0:
            raise ValueError("memory_budget_bytes must be nonnegative")
        if chunk_depth is not None and chunk_depth < 1 or chunk_rows is not None and chunk_rows < 1:
            raise ValueError("explicit batch limits must be positive")
        self.mode, self.memory_fraction = mode, float(memory_fraction)
        self.memory_budget_bytes = memory_budget_bytes
        self._depth_cap, self._rows_cap = chunk_depth, chunk_rows
        self._full_failures = {}
        self.last_execution = None
        super().__init__(checkpoint_path, factory, devices=devices,
                         chunk_depth=chunk_depth or 16, chunk_rows=chunk_rows or 16, precision=precision, log=log)
        for model in self.pool.replicas.values():
            model.checkpoint_blocks = False

    def _validate_inputs(self, features, z_m, dx, dy, operation, seed):
        x = np.asarray(features, dtype=np.float32)
        z = np.asarray(z_m, dtype=np.float32)
        if x.ndim != 4 or x.shape[0] != 6 or x.shape[1:] != z.shape or not all(z.shape):
            raise ValueError("expected features (6,D,H,W) and heights (D,H,W)")
        if not np.isfinite(x).all() or not np.isfinite(z).all() or not (x[0] > 0).all():
            raise ValueError("features/heights must be finite and temperature positive")
        if not math.isfinite(dx) or not math.isfinite(dy) or dx <= 0 or dy <= 0:
            raise ValueError("dx and dy must be finite and positive")
        if operation != "PREDICT":
            expected = x.shape if operation == "JVP" else (*z.shape, self.levels)
            if np.shape(seed) != expected or not np.isfinite(seed).all():
                raise ValueError("derivative seed must be finite and have the expected shape")
        return x, z

    def _available_bytes(self, device):
        if self.memory_budget_bytes is not None:
            return int(self.memory_budget_bytes)
        if torch.device(device).type != "cuda":
            return 0  # CPU/debug requests retain memory-bounded streaming.
        free, _ = torch.cuda.mem_get_info(device)
        return max(0, int(free * self.memory_fraction) - 256 * 2**20)

    def _estimated_full_bytes(self, z_m, operation):
        depth, rows, columns = z_m.shape
        cells = int(depth) * rows * columns
        model = next(iter(self.pool.replicas.values()))
        hidden = 4 * self.width * cells
        span = float(np.max(z_m.max(axis=0) - z_m.min(axis=0))) / Z_METRES_PER_MODEL_UNIT
        modes = 1
        for block in model.blocks:
            vertical = block.vertical
            length = max(float(vertical.reference_length), 2 * span)
            modes = max(modes, math.floor(length / float(vertical.min_wavelength)) + 1)
        quadrature = 4 * depth * modes * rows * columns
        modal = 8 * self.width * modes * rows * columns
        spectral = 8 * self.width * self.width * rows * (columns // 2 + 1)
        live = 16 * hidden + 8 * quadrature + 8 * modal + 8 * spectral
        if operation == "JVP":
            live *= 3
        elif operation == "VJP":
            live *= max(4, 2 * self.n_blocks)
        return int(live + 4 * (6 + self.levels + 1) * cells)

    @staticmethod
    def _geometry_key(z_m, operation):
        span = float(np.max(z_m.max(axis=0) - z_m.min(axis=0)))
        return operation, tuple(z_m.shape), span

    def _full_candidate(self, z_m, operation):
        estimate = self._estimated_full_bytes(z_m, operation)
        key = self._geometry_key(z_m, operation)
        candidates = sorted(((self._available_bytes(d), d) for d in self.devices), reverse=True)
        if self.mode == "full":
            return candidates[0][1], estimate
        for available, device in candidates:
            failed_at = self._full_failures.get((key, device))
            if failed_at is not None and available <= failed_at:
                continue
            # Try the actual graph unless its unavoidable footprint cannot
            # fit. A conservative upper estimate must not reject a capable GPU.
            cells = int(np.prod(z_m.shape))
            minimum = 4 * cells * (2 * self.width + 12 + self.levels + 1)
            if minimum <= available:
                return device, estimate
        return None, estimate

    def _forward_full(self, model, x, z, dx, dy):
        features = torch.cat((x[0:1].log10(),
                              x[1:4] / VELOCITY_M_S_PER_MODEL_UNIT, x[4:6]), 0)
        features = (features - self.mean_x.to(x.device)) / self.std_x.to(x.device)
        prediction = model(features[None], z[None] / Z_METRES_PER_MODEL_UNIT, dx, dy)[0]
        prediction = prediction * self.std_y.to(x.device) + self.mean_y.to(x.device)
        return linear_populations(prediction).permute(1, 2, 3, 0)

    def _run_full(self, device, operation, features, z_m, dx, dy, seed, fixed_heights=False):
        with precision_context(device, self.precision):
            return self._run_full_operation(device, operation, features, z_m, dx, dy, seed, fixed_heights)

    def _run_full_operation(self, device, operation, features, z_m, dx, dy, seed, fixed_heights=False):
        model = self.pool.replicas[device]
        x, z = torch.as_tensor(features, device=device), torch.as_tensor(z_m, device=device)
        if operation == "PREDICT":
            with torch.no_grad():
                result = self._forward_full(model, x, z, dx, dy)
        elif operation == "JVP":
            direction = torch.as_tensor(seed, dtype=torch.float32, device=device)
            _, result = torch.func.jvp(lambda a: self._forward_full(model, a, z, dx, dy),
                                      (x,), (direction,))
        else:
            with torch.enable_grad():
                x = x.detach().requires_grad_(True)
                z = z.detach().requires_grad_(not fixed_heights)
                output = self._forward_full(model, x, z, dx, dy)
                bar = torch.as_tensor(seed, dtype=torch.float32, device=device)
                if fixed_heights:
                    (xb,), zb = torch.autograd.grad(output, (x,), bar), torch.zeros_like(z)
                else:
                    xb, zb = torch.autograd.grad(output, (x, z), bar)
            result = {"features": xb.detach().cpu().numpy(), "z_scale": zb.detach().cpu().numpy()}
            if not all(np.isfinite(a).all() for a in result.values()):
                raise RuntimeError("non-finite unbatched VJP")
            return result
        if not torch.isfinite(result).all():
            raise RuntimeError("non-finite unbatched output")
        return result.detach().cpu().numpy()

    def _stream(self, operation, features, z_m, dx, dy, seed, checkpoint_directory, fixed_heights=False):
        self.pool.context = self._geometry_key(z_m, operation)
        self.chunk_depth = self._depth_cap or z_m.shape[0]
        self.chunk_rows = self._rows_cap or z_m.shape[1]
        self.last_execution = {"operation": operation, "path": "stream",
                               "chunk_depth": self.chunk_depth, "chunk_rows": self.chunk_rows}
        self.log(f"FFNO_EXECUTION operation={operation} path=stream "
                 f"depth_batch={self.chunk_depth} row_batch={self.chunk_rows}")
        if operation == "PREDICT":
            return super().predict_si(features, z_m, dx, dy)
        if operation == "JVP":
            return super().jvp_si(features, z_m, dx, dy, seed)
        return super().vjp_si(features, z_m, dx, dy, seed, checkpoint_directory=checkpoint_directory,
                              fixed_heights=fixed_heights)

    def _execute(self, operation, features, z_m, dx, dy, seed=None, checkpoint_directory=None, fixed_heights=False):
        features, z_m = self._validate_inputs(features, z_m, float(dx), float(dy), operation, seed)
        if self.mode != "stream":
            device, estimate = self._full_candidate(z_m, operation)
            if device is not None:
                try:
                    result = self._run_full(device, operation, features, z_m, dx, dy, seed, fixed_heights)
                except RuntimeError as error:
                    if self.mode == "full" or not _is_out_of_memory(error):
                        raise
                    self.log(f"FFNO_EXECUTION operation={operation} path=full device={device} "
                             "out_of_memory=true fallback=stream")
                else:
                    self.last_execution = {"operation": operation, "path": "full",
                                           "device": device, "estimated_bytes": estimate}
                    self.log(f"FFNO_EXECUTION operation={operation} path=full device={device} "
                             f"estimated_bytes={estimate}")
                    return result
                gc.collect()
                if torch.device(device).type == "cuda":
                    torch.cuda.empty_cache()
                self._full_failures[(self._geometry_key(z_m, operation), device)] = self._available_bytes(device)
        return self._stream(operation, features, z_m, dx, dy, seed, checkpoint_directory, fixed_heights)

    def predict_si(self, features, z_m, dx, dy):
        return self._execute("PREDICT", features, z_m, dx, dy)

    def jvp_si(self, features, z_m, dx, dy, direction):
        return self._execute("JVP", features, z_m, dx, dy, direction)

    def vjp_si(self, features, z_m, dx, dy, seed, *, checkpoint_directory=None, fixed_heights=False):
        return self._execute("VJP", features, z_m, dx, dy, seed, checkpoint_directory, fixed_heights)
