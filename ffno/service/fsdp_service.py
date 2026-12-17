#!/usr/bin/env python3
"""The persistent FFNO socket service: predictions, VJPs and JVPs for the Julia client, from CPUs, small GPUs or large ones.

Started by torchrun (any number of ranks, one GPU or CPU domain each, across nodes) or as one plain process (one rank
with every visible GPU). Rank 0 talks to the client and scatters each request's x-slabs to the ranks; each checkpoint
runs resident or streamed per request (service_model.ServiceModel).
"""

import argparse
from contextlib import contextmanager
from datetime import timedelta
import faulthandler
import os
from pathlib import Path
import resource
import socket
import sys
import time
import tomllib
import traceback

import numpy as np
import torch
import torch.distributed as dist

from ffno.distributed_inference import partition_range
from ffno.service.fsdp_diagnostics import RankDiagnostics
from ffno.service.fsdp_profile import CommandProfiler
from ffno.service.fsdp_runtime import linearisation_enabled, linearisation_log_ranks, service_device_type
from ffno.service.service_model import ServiceModel


PROTOCOL_VERSION = 2
# Between commands every rank but 0 waits in the command broadcast while the client works on its own (a forward run's
# synthesis of a large cube takes longer than gloo's default 30 min), so that wait has no practical limit; a dead client
# still ends the service through rank 0's socket. FFNO_FSDP_COMMAND_TIMEOUT_SECONDS overrides it.
COMMAND_TIMEOUT = timedelta(seconds=float(os.environ.get("FFNO_FSDP_COMMAND_TIMEOUT_SECONDS", 7 * 24 * 3600)))


def read_array(stream, shape):
    """A Float32 array in Fortran order, received straight into its own buffer (a full map is gigabytes: no copies)."""
    value = np.empty(int(np.prod(shape)), dtype="<f4")
    view = memoryview(value).cast("B")
    offset = 0
    while offset < view.nbytes:
        received = stream.recv_into(view[offset:])
        if received == 0:
            raise EOFError("FSDP client disconnected during array transfer")
        offset += received
    return value.reshape(shape, order="F")


def write_array(stream, value):
    """Sends `value` as Float32 in Fortran order; an array already so is sent from its own memory."""
    array = np.asarray(value, dtype="<f4")
    if not array.flags.f_contiguous:
        array = np.asfortranarray(array)
    stream.sendall(memoryview(array.ravel(order="F")).cast("B"))


def broadcast_command(command, command_group):
    values = [command if dist.get_rank() == 0 else None]
    # Command traffic is tiny and latency-insensitive.  A CPU/Gloo group lets
    # idle workers block in a socket wait instead of spinning one host core per
    # GPU inside an NCCL object broadcast while Julia performs force balance.
    dist.broadcast_object_list(values, src=0, group=command_group)
    return values[0]


def run_p2p(operations):
    """Run one matched P2P batch without serializing the NCCL process group (none on a service of one rank)."""
    if not operations:
        return
    for request in dist.batch_isend_irecv(operations):
        request.wait()


@contextmanager
def _copy_threads():
    """torch's CPU threads for rank 0's rearranging of whole requests and replies (FFNO_SERVICE_COPY_THREADS, default 8),
    while the client waits for them; the service's own count otherwise."""
    previous = torch.get_num_threads()
    torch.set_num_threads(max(previous, int(os.environ.get("FFNO_SERVICE_COPY_THREADS", "8"))))
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def scatter_h(global_value, global_shape, h_axis, device):
    """This rank's slab along h_axis of rank 0's array (Fortran order, as received), C-contiguous, on the host on every
    rank: rank 0 cuts every destination's slab on the host and sends them one at a time, so no device holds more than a
    slab (a whole request is gigabytes on a large map), and none after the call, so that requests judged by the free
    device memory see all of it."""
    rank = dist.get_rank()
    world = dist.get_world_size()
    h_global = global_shape[h_axis]
    h0, h1 = partition_range(h_global, rank, world)
    if rank != 0:
        local_shape = list(global_shape)
        local_shape[h_axis] = h1 - h0
        local = torch.empty(tuple(local_shape), dtype=torch.float32, device=device)
        run_p2p([dist.P2POp(dist.irecv, local, 0)])
        return local.cpu()
    # the Fortran-ordered array is the C-ordered transpose: a view in the global shape, cut into slabs without copying
    reverse = tuple(reversed(range(len(global_shape))))
    whole = torch.from_numpy(np.asarray(global_value, dtype=np.float32).T).permute(reverse)
    local = None
    with _copy_threads():
        for destination in range(world):
            d0, d1 = partition_range(h_global, destination, world)
            part = whole.narrow(h_axis, d0, d1 - d0).contiguous()
            if destination == 0:
                local = part
            else:
                part = part.to(device)
                run_p2p([dist.P2POp(dist.isend, part, destination)])
                del part
    return local


def gather_h(local_value, global_shape, h_axis, device):
    """Every rank's slab along h_axis assembled on rank 0 in Fortran order, on the host (None on the other ranks); the
    slabs arrive one at a time, so no device holds more than one."""
    rank = dist.get_rank()
    world = dist.get_world_size()
    h_global = global_shape[h_axis]
    if rank != 0:
        local = torch.from_numpy(np.ascontiguousarray(local_value, dtype=np.float32)).to(device)
        run_p2p([dist.P2POp(dist.isend, local, 0)])
        return None
    reverse = tuple(reversed(range(len(global_shape))))
    buffer = np.empty(tuple(reversed(global_shape)), dtype=np.float32)      # C order of the transpose: Fortran order
    whole = torch.from_numpy(buffer).permute(reverse)
    with _copy_threads():
        for source in range(world):
            h0, h1 = partition_range(h_global, source, world)
            if source == 0:
                part = torch.from_numpy(np.asarray(local_value, dtype=np.float32))
            else:
                local_shape = list(global_shape)
                local_shape[h_axis] = h1 - h0
                part = torch.empty(tuple(local_shape), dtype=torch.float32, device=device)
                run_p2p([dist.P2POp(dist.irecv, part, source)])
                part = part.cpu()
            whole.narrow(h_axis, h0, h1 - h0).copy_(part)
            del part
    return buffer.T


def build_backends(configuration, diagnostics, command_group):
    log = lambda message: print(message, flush=True)    # noqa: E731
    return {str(model["name"]): ServiceModel(model, group=command_group, diagnostics=diagnostics, log=log,
                                             precision=os.environ.get("FFNO_FSDP_PRECISION", "float32"))
            for model in sorted(configuration["models"], key=lambda item: item["name"])}


def _service_device(local_rank):
    return torch.device("cpu") if service_device_type() == "cpu" else torch.device("cuda", local_rank)


def _memory_entries(device, peak_allocated):
    """This rank's lines of a MEMORY reply: (host, local rank or, on a service of one rank, GPU index, peak allocated,
    reserved, total), in bytes, for its GPU, or every visible GPU on a service of one rank (it streams through all). On
    CPU ranks: the process's peak and current resident memory and the host's RAM."""
    if dist.get_world_size() == 1 and device.type == "cuda" and torch.cuda.is_initialized():
        entries = []
        for index in range(torch.cuda.device_count()):
            _, total = torch.cuda.mem_get_info(index)
            peak = max(peak_allocated, torch.cuda.max_memory_allocated(index)) if index == device.index \
                else torch.cuda.max_memory_allocated(index)
            entries.append((socket.gethostname(), index, peak, torch.cuda.memory_reserved(index), total))
        return entries
    return [_memory_entry(device, peak_allocated)]


def _memory_entry(device, peak_allocated):
    local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank()))
    if device.type == "cpu" and service_device_type() == "cpu":
        page = os.sysconf("SC_PAGE_SIZE")
        with open("/proc/self/statm") as statm:
            resident = int(statm.read().split()[1]) * page
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        return (socket.gethostname(), local_rank, peak, resident, os.sysconf("SC_PHYS_PAGES") * page)
    if device.type != "cuda" or not torch.cuda.is_initialized():
        return (socket.gethostname(), local_rank, 0, 0, 0)
    _, total = torch.cuda.mem_get_info(device)
    peak = max(peak_allocated, torch.cuda.max_memory_allocated(device))
    return (socket.gethostname(), local_rank, peak, torch.cuda.memory_reserved(device), total)


def serve(configuration, backends, command_group, diagnostics):
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = _service_device(local_rank)
    service = configuration["service"]
    stream = None
    listener = None
    reader = None
    if rank == 0:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((service.get("bind_host", "0.0.0.0"), int(service["port"])))
        listener.listen(1)
        print(
            f"FFNO_FSDP_SERVICE_LISTENING port={service['port']} world={world} "
            f"models={','.join(sorted(backends))} "
            f"precision={','.join(sorted({b.precision for b in backends.values()})) or 'none'}",
            flush=True,
        )
        stream, address = listener.accept()
        stream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        reader = stream.makefile("rb", buffering=0)
        hello = reader.readline().decode("utf-8").strip().split()
        if len(hello) != 2 or hello[0] != "HELLO" or hello[1] != service["token"]:
            raise RuntimeError("invalid FSDP service handshake")
        stream.sendall(f"READY {PROTOCOL_VERSION} {world} {len(backends)} FFNO_PASSES\n".encode("utf-8"))
        print(f"FFNO_FSDP_SERVICE_CLIENT_CONNECTED address={address}", flush=True)

    command_count = 0
    peak_allocated = 0
    held_inputs = {}       # model -> (shape, local features, local heights) of its last request with inputs
    profiler = CommandProfiler(rank)
    while True:
        if rank == 0:
            line = reader.readline()
            if not line:
                command = ("DISCONNECT",)
            else:
                fields = line.decode("utf-8").strip().split()
                command = tuple(fields)
        else:
            command = None
        command = broadcast_command(command, command_group)
        operation = command[0]
        diagnostics.record("command", count=command_count + 1, fields=" ".join(command))
        if operation in ("SHUTDOWN", "DISCONNECT"):
            if rank == 0 and operation == "SHUTDOWN":
                stream.sendall(b"BYE\n")
            break
        if operation == "MEMORY":
            # every rank's peak since the last MEMORY: host, local rank, peak allocated, reserved, total (bytes)
            gathered = [None] * world
            dist.all_gather_object(
                gathered, _memory_entries(device, peak_allocated), group=command_group
            )
            peak_allocated = 0
            if device.type == "cuda" and torch.cuda.is_initialized():
                for index in (range(torch.cuda.device_count()) if world == 1 else [device.index]):
                    torch.cuda.reset_peak_memory_stats(index)
            if rank == 0:
                entries = [entry for part in gathered for entry in part]
                lines = "".join(" ".join(str(v) for v in entry) + "\n" for entry in entries)
                stream.sendall(f"OK MEMORY {len(entries)}\n{lines}".encode())
            continue
        # Flags after the eighth field. FIXED_HEIGHTS (VJP): heights are constants (the population mesh), so no height
        # cotangent is computed, gathered or sent. SAME_INPUTS: the features and heights are those of this model's last
        # request, not sent again: every derivative product of an LM iteration has the same ones (0.8 GB on a full map).
        flags = set(command[8:])
        fixed_heights = "FIXED_HEIGHTS" in flags
        same_inputs = "SAME_INPUTS" in flags
        if (operation not in ("PREDICT", "VJP", "JVP") or len(flags) != len(command) - 8
                or not flags <= {"FIXED_HEIGHTS", "SAME_INPUTS"} or (fixed_heights and operation != "VJP")):
            raise RuntimeError(f"invalid FSDP service command: {command}")
        _, name, nz_raw, nx_raw, ny_raw, levels_raw, dx_raw, dy_raw = command[:8]
        if name not in backends:
            raise KeyError(f"unknown FSDP model {name!r}")
        nz, nx, ny, levels = map(int, (nz_raw, nx_raw, ny_raw, levels_raw))
        if nx < world:
            raise ValueError(
                f"global nx={nx} cannot be split over FSDP world size {world}"
            )
        backend = backends[name]
        if levels != len(backend.level_names):
            raise ValueError("request level count differs from FSDP model")
        dx = float(dx_raw)
        dy = float(dy_raw)
        diagnostics.record_memory("request_begin", device, reset_peak=True)
        if device.type == "cuda":
            peak_allocated = max(peak_allocated, torch.cuda.max_memory_allocated(device))
            torch.cuda.reset_peak_memory_stats(device)
        profiler.begin(command_count + 1, operation, name)
        # rank 0's seconds per phase of this command, in its COMMAND_OK line
        laps = {}
        clock = [time.perf_counter()]

        def lap(phase):
            now = time.perf_counter()
            laps[phase] = laps.get(phase, 0.0) + now - clock[0]
            clock[0] = now

        if same_inputs:
            held = held_inputs.get(name)
            if held is None or held[0] != (nz, nx, ny):
                raise RuntimeError(f"SAME_INPUTS for model {name} without its inputs of shape {(nz, nx, ny)} held")
        if rank == 0:
            features_global = None if same_inputs else read_array(stream, (6, nz, nx, ny))
            z_global = None if same_inputs else read_array(stream, (nz, nx, ny))
            population_bar_global = (
                read_array(stream, (nz, nx, ny, levels))
                if operation == "VJP"
                else None
            )
            feature_tangent_global = (
                read_array(stream, (6, nz, nx, ny)) if operation == "JVP" else None
            )
        else:
            features_global = None
            z_global = None
            population_bar_global = None
            feature_tangent_global = None
        lap("read")
        if rank == 0:
            diagnostics.record("inputs_received", operation=operation, model=name, same_inputs=same_inputs)
            if not same_inputs:
                diagnostics.record_array("features_global", features_global)
                diagnostics.record_array("z_global", z_global)

        diagnostics.record("scatter_begin")
        if same_inputs:
            _, features_local, z_local = held_inputs[name]
        else:
            features_local = scatter_h(features_global, (6, nz, nx, ny), 2, device).numpy()
            z_local = scatter_h(z_global, (nz, nx, ny), 1, device).numpy()
            held_inputs[name] = ((nz, nx, ny), features_local, z_local)
        diagnostics.record("scatter_end")
        diagnostics.record_array("features_local", features_local)
        diagnostics.record_array("z_local", z_local)
        if operation == "PREDICT":
            lap("scatter")
            diagnostics.record("predict_begin", model=name)
            populations_local = backend.predict(features_local, z_local, dx, dy)
            diagnostics.record("predict_end", model=name)
            lap("compute")
            diagnostics.record_array("populations_local", populations_local)
            diagnostics.record("gather_begin")
            populations_global = gather_h(
                populations_local, (nz, nx, ny, levels), 1, device
            )
            diagnostics.record("gather_end")
            lap("gather")
            if rank == 0:
                stream.sendall(f"OK PREDICT {nz} {nx} {ny} {levels}\n".encode())
                write_array(stream, populations_global)
        elif operation == "JVP":
            feature_tangent_local = scatter_h(
                feature_tangent_global, (6, nz, nx, ny), 2, device
            ).numpy()
            lap("scatter")
            diagnostics.record("jvp_begin", model=name)
            population_tangent_local = backend.jvp(features_local, z_local, dx, dy, feature_tangent_local)
            diagnostics.record("jvp_end", model=name)
            lap("compute")
            diagnostics.record("gather_begin")
            population_tangent_global = gather_h(
                population_tangent_local, (nz, nx, ny, levels), 1, device
            )
            diagnostics.record("gather_end")
            lap("gather")
            if rank == 0:
                stream.sendall(f"OK JVP {nz} {nx} {ny} {levels}\n".encode())
                write_array(stream, population_tangent_global)
        else:
            population_bar_local = scatter_h(
                population_bar_global, (nz, nx, ny, levels), 1, device
            ).numpy()
            lap("scatter")
            diagnostics.record("vjp_begin", model=name)
            result = backend.vjp(
                features_local,
                z_local,
                dx,
                dy,
                population_bar_local,
                fixed_heights=fixed_heights,
            )
            diagnostics.record("vjp_end", model=name)
            lap("compute")
            diagnostics.record("gather_begin")
            features_bar_global = gather_h(
                result["features"], (6, nz, nx, ny), 2, device
            )
            z_bar_global = None if fixed_heights else gather_h(
                result["z_scale"], (nz, nx, ny), 1, device
            )
            diagnostics.record("gather_end")
            lap("gather")
            if rank == 0:
                stream.sendall(f"OK VJP {nz} {nx} {ny} {levels}\n".encode())
                write_array(stream, features_bar_global)
                if not fixed_heights:
                    write_array(stream, z_bar_global)
        lap("send")
        profiler.end()
        command_count += 1
        if device.type == "cuda":
            peak_allocated = max(peak_allocated, torch.cuda.max_memory_allocated(device))
        diagnostics.record_memory("request_end", device)
        diagnostics.record("command_done", count=command_count)
        if command_count == 1:
            diagnostics.record_libraries("after_first_command")
        if rank == 0:
            print(
                f"FFNO_FSDP_SERVICE_COMMAND_OK count={command_count} "
                f"operation={operation} model={name} shape={nz}x{nx}x{ny} seconds "
                + " ".join(f"{phase}={seconds:.3f}" for phase, seconds in laps.items())
                + (f" peak_allocated_GiB={torch.cuda.max_memory_allocated(device) / 2**30:.2f}"
                   f" reserved_GiB={torch.cuda.memory_reserved(device) / 2**30:.2f}" if device.type == "cuda" else ""),
                flush=True,
            )

    profiler.close()
    if reader is not None:
        reader.close()
    if stream is not None:
        stream.close()
    if listener is not None:
        listener.close()
    dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    arguments = parser.parse_args()
    manifest = Path(arguments.manifest).resolve()
    with manifest.open("rb") as stream:
        configuration = tomllib.load(stream)
    # Diagnostics may move each rank into its own working directory.
    for model in configuration["models"]:
        model["checkpoint_path"] = str(Path(model["checkpoint_path"]).resolve())

    if "RANK" not in os.environ:
        # one plain process (no torchrun): a service of one rank, which streams through every visible GPU
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1", MASTER_ADDR="127.0.0.1",
                          MASTER_PORT=str(port))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if service_device_type() == "cpu":
        # CPU ranks (scripts/ffno_fsdp_service_cpu_hosts.sh): gloo; torch uses OMP_NUM_THREADS threads per rank
        dist.init_process_group("gloo")
    else:
        torch.cuda.set_device(local_rank)
        try:
            dist.init_process_group(
                "nccl", device_id=torch.device("cuda", local_rank)
            )
        except TypeError:
            dist.init_process_group("nccl")
    # torch's CPU threads: next to GPUs, its own CPU work beside the client's threads on the same host (default 1); on the
    # CPU, the network's (default OMP_NUM_THREADS, which ffno_fsdp_cpu_rank.sh sets per CPU rank)
    raw = os.environ.get("FFNO_BATCHED_CPU_THREADS", "1" if service_device_type() != "cpu" else "")
    if raw:
        threads = int(raw)
        if threads < 1:
            raise ValueError("FFNO_BATCHED_CPU_THREADS must be positive")
        torch.set_num_threads(threads)
    if dist.get_rank() == 0:
        print(f"FFNO_SERVICE_CPU_THREADS={torch.get_num_threads()}", flush=True)
        print(f"FFNO_LINEARISATION={int(linearisation_enabled())} FFNO_LINEARISATION_LOG={linearisation_log_ranks()}",
              flush=True)
    diagnostics = RankDiagnostics(dist.get_rank(), local_rank, manifest)
    diagnostics.enable_core_dumps()
    diagnostics.record_versions(_service_device(local_rank))
    traceback_file = diagnostics.stream if diagnostics.enabled else sys.stderr
    faulthandler.enable(file=traceback_file, all_threads=True)
    # Periodic dumps are opt-in. The watchdog thread walks other threads'
    # frames without the GIL; in job 2622023 (Python 3.12.3, frames from torch's
    # dynamo eval-frame shim under activation checkpointing) every rank crashed
    # with SIGSEGV inside libpython during the first 60 s dump.
    interval = int(os.environ.get("FFNO_FSDP_TRACEBACK_INTERVAL", "0"))
    if interval > 0:
        faulthandler.dump_traceback_later(interval, repeat=True, file=traceback_file)
    command_group = None
    try:
        command_group = dist.new_group(backend="gloo", timeout=COMMAND_TIMEOUT)
        backends = build_backends(configuration, diagnostics, command_group)
        diagnostics.record_libraries("after_model_setup")
        serve(configuration, backends, command_group, diagnostics)
    except BaseException:
        failure = traceback.format_exc()
        print(
            f"FFNO_FSDP_SERVICE_FAILURE rank={dist.get_rank()}\n{failure}",
            file=sys.stderr,
            flush=True,
        )
        diagnostics.record("failure", traceback=repr(failure))
        raise
    finally:
        if interval > 0:
            faulthandler.cancel_dump_traceback_later()
        if command_group is not None:
            dist.destroy_process_group(command_group)
        if dist.is_initialized():
            dist.destroy_process_group()
        faulthandler.enable(file=sys.stderr, all_threads=True)
        diagnostics.close()


if __name__ == "__main__":
    main()
