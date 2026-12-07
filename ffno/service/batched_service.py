#!/usr/bin/env python3
"""Memory-aware FFNO service: PREDICT and analytic JVP/VJP.

Use the original full GPU graph when it fits; otherwise stream the same global
operator with complete FFT planes and global normalization. No torchrun.

CUDA_VISIBLE_DEVICES or FFNO_BATCHED_DEVICES chooses devices.
FFNO_BATCHED_MODE selects auto (default), full, or stream. Optional CHUNK_DEPTH
and CHUNK_ROWS cap streaming batches. CPU pools default to one thread.
"""

import argparse
import importlib
import os
from pathlib import Path
import socket
import time
import tomllib

import numpy as np
import torch

from ffno.service.adaptive_backend import AdaptiveFFNOBackend
from ffno.service.fsdp_service import PROTOCOL_VERSION, read_array, write_array


def _log(message):
    print(message, flush=True)


def build_backends(configuration):
    backends = {}
    for model in sorted(configuration["models"], key=lambda item: item["name"]):
        factory = getattr(importlib.import_module(model.get("factory_module", "ffno.model_factory")),
                          model.get("factory_name", "create_ffno3d"))
        backends[str(model["name"])] = AdaptiveFFNOBackend(
            str(Path(model["checkpoint_path"]).resolve()),
            lambda Cin, Cout, device, kwargs=dict(model.get("factory_kwargs", {})), make=factory: make(
                Cin=Cin, Cout=Cout, device=device, **kwargs),
            devices=[d for d in os.environ.get("FFNO_BATCHED_DEVICES", "").split(",") if d] or None,
            chunk_depth=int(os.environ["FFNO_BATCHED_CHUNK_DEPTH"]) if "FFNO_BATCHED_CHUNK_DEPTH" in os.environ else None,
            chunk_rows=int(os.environ["FFNO_BATCHED_CHUNK_ROWS"]) if "FFNO_BATCHED_CHUNK_ROWS" in os.environ else None,
            mode=os.environ.get("FFNO_BATCHED_MODE", "auto"),
            memory_fraction=float(os.environ.get("FFNO_BATCHED_MEMORY_FRACTION", "0.75")),
            precision=os.environ.get("FFNO_BATCHED_PRECISION", "float32"),
            log=_log,
        )
    return backends


def serve(configuration, backends):
    service = configuration["service"]
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((service.get("bind_host", "0.0.0.0"), int(service["port"])))
    listener.listen(1)
    gpus = len(next(iter(backends.values())).devices)
    _log(f"FFNO_BATCHED_SERVICE_LISTENING port={service['port']} gpus={gpus} models={','.join(sorted(backends))} "
         f"precision={next(iter(backends.values())).precision}")
    stream, address = listener.accept()
    stream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    reader = stream.makefile("rb", buffering=0)
    hello = reader.readline().decode("utf-8").strip().split()
    if len(hello) != 2 or hello[0] != "HELLO" or hello[1] != service["token"]:
        raise RuntimeError("invalid service handshake")
    stream.sendall(f"READY {PROTOCOL_VERSION} {gpus} {len(backends)} BATCHED_AD\n".encode("utf-8"))
    _log(f"FFNO_BATCHED_SERVICE_CLIENT_CONNECTED address={address}")
    while True:
        line = reader.readline()
        command = tuple(line.decode("utf-8").strip().split()) if line else ("DISCONNECT",)
        operation = command[0]
        if operation == "DISCONNECT":
            break
        if operation == "SHUTDOWN":
            stream.sendall(b"BYE\n")
            break
        if operation == "MEMORY":
            entries = []
            for index, device in enumerate(dict.fromkeys(next(iter(backends.values())).devices)):
                if torch.device(device).type == "cuda":
                    _, total = torch.cuda.mem_get_info(device)
                    entries.append((index, torch.cuda.max_memory_allocated(device), torch.cuda.memory_reserved(device), total))
                    torch.cuda.reset_peak_memory_stats(device)
                else:
                    entries.append((index, 0, 0, 0))
            stream.sendall(f"OK MEMORY {len(entries)}\n".encode())
            for index, peak, reserved, total in entries:
                stream.sendall(f"{socket.gethostname()} {index} {peak} {reserved} {total}\n".encode())
            continue
        # VJP may carry a ninth field, FIXED_HEIGHTS: the caller discards the height cotangent, so it is not computed
        # (zeros are sent) and the height operator keeps its shared quadrature
        fixed_heights = operation == "VJP" and len(command) == 9 and command[8] == "FIXED_HEIGHTS"
        if len(command) != 8 + fixed_heights or operation not in ("PREDICT", "VJP", "JVP"):
            raise RuntimeError(f"invalid service command: {command}")
        _, name, nz, nx, ny, levels, dx, dy = command[:8]
        nz, nx, ny, levels = map(int, (nz, nx, ny, levels))
        # the request's arrays are on the wire whatever the answer: read them to keep the stream in step
        features = read_array(stream, (6, nz, nx, ny))
        z = read_array(stream, (nz, nx, ny))
        seed = read_array(stream, (nz, nx, ny, levels) if operation == "VJP" else (6, nz, nx, ny)) if operation != "PREDICT" else None
        backend = backends[name]
        if levels != backend.levels:
            raise ValueError("request level count differs from the model")
        started = time.perf_counter()
        _log(f"FFNO_BATCHED_SERVICE_COMMAND_START operation={operation} model={name} shape={nz}x{nx}x{ny}")
        if operation == "VJP":
            result = backend.vjp_si(features, z, float(dx), float(dy), seed,
                                    checkpoint_directory=os.environ.get("FFNO_BATCHED_CHECKPOINT_DIR") or None,
                                    fixed_heights=fixed_heights)
        else:
            result = backend.predict_si(features, z, float(dx), float(dy)) if operation == "PREDICT" else backend.jvp_si(features, z, float(dx), float(dy), seed)
        stream.sendall(f"OK {operation} {nz} {nx} {ny} {levels}\n".encode("utf-8"))
        if operation == "VJP":
            write_array(stream, result["features"])
            if not fixed_heights:                     # FIXED_HEIGHTS: no height cotangent is sent
                write_array(stream, result["z_scale"])
        else:
            write_array(stream, result)
        _log(f"FFNO_BATCHED_SERVICE_COMMAND_OK operation={operation} model={name} shape={nz}x{nx}x{ny} seconds={time.perf_counter()-started:.3f}")
    reader.close()
    stream.close()
    listener.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    manifest = Path(parser.parse_args().manifest).resolve()
    with manifest.open("rb") as stream:
        configuration = tomllib.load(stream)
    threads = int(os.environ.get("FFNO_BATCHED_CPU_THREADS", "1"))
    if threads < 1:
        raise ValueError("FFNO_BATCHED_CPU_THREADS must be positive")
    torch.set_num_threads(threads)
    _log(f"FFNO_SERVICE_CPU_THREADS={threads}")
    serve(configuration, build_backends(configuration))


if __name__ == "__main__":
    main()
