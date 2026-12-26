"""Optional torch.profiler window over a few FSDP service commands.

Enabled by FFNO_TORCH_PROFILE_DIR (unset, the default: nothing is profiled). The ranks in FFNO_TORCH_PROFILE_RANKS
(comma separated, default "0,1") profile CPU and CUDA activity over commands FFNO_TORCH_PROFILE_SKIP + 1 to
FFNO_TORCH_PROFILE_SKIP + FFNO_TORCH_PROFILE_COMMANDS (default 22 and 4: after the two forward runs of an LM start,
the gradient and 8 curvature probes, the first CG step's JVPs and VJPs of both models), and write to that directory a
Chrome trace and three operator tables per rank (device time, CPU time, device memory; FFNO_TORCH_PROFILE_MEMORY=0
turns the memory tracking off). Each command is one record_function range named after its count,
operation and model.

FFNO_NSYS=1 (the service runs under Nsight Systems, scripts/ffno_fsdp_service.sh): every rank also calls
cudaProfilerStart and Stop around the same commands, and marks each command with an NVTX range of the same name.
"""

import os
from pathlib import Path

import torch


class CommandProfiler:
    def __init__(self, rank):
        directory = os.environ.get("FFNO_TORCH_PROFILE_DIR", "").strip()
        ranks = {int(r) for r in os.environ.get("FFNO_TORCH_PROFILE_RANKS", "0,1").split(",") if r.strip()}
        self.directory = Path(directory) if directory and rank in ranks else None
        self.nsys = os.environ.get("FFNO_NSYS", "0").strip() not in ("", "0")
        self.recording = False
        self.rank = rank
        self.first = int(os.environ.get("FFNO_TORCH_PROFILE_SKIP", "22")) + 1
        self.last = self.first + int(os.environ.get("FFNO_TORCH_PROFILE_COMMANDS", "4")) - 1
        self.profiler = None
        self.range = None
        self.count = 0

    def begin(self, count, operation, model):
        self.count = count
        if self.nsys and self.first <= count <= self.last:
            if not self.recording:
                torch.cuda.profiler.start()
                self.recording = True
            torch.cuda.nvtx.range_push(f"command {count} {operation} {model}")
        if self.directory is None:
            return
        if count == self.first and self.profiler is None:
            self.profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                profile_memory=os.environ.get("FFNO_TORCH_PROFILE_MEMORY", "1").strip() not in ("", "0"),
            )
            self.profiler.__enter__()
        if self.profiler is not None:
            self.range = torch.profiler.record_function(f"command {count} {operation} {model}")
            self.range.__enter__()

    def end(self):
        if self.recording:
            torch.cuda.nvtx.range_pop()
            if self.count >= self.last:
                torch.cuda.synchronize()
                torch.cuda.profiler.stop()
                self.recording = False
        if self.range is not None:
            self.range.__exit__(None, None, None)
            self.range = None
        if self.profiler is not None and self.count >= self.last:
            self.close()

    def close(self):
        if self.recording:
            torch.cuda.profiler.stop()
            self.recording = False
        if self.profiler is None:
            return
        profiler, self.profiler = self.profiler, None
        profiler.__exit__(None, None, None)
        self.directory.mkdir(parents=True, exist_ok=True)
        stem = self.directory / f"rank{self.rank}_commands{self.first}-{self.count}"
        profiler.export_chrome_trace(f"{stem}.json.gz")
        averages = profiler.key_averages()
        # torch < 2.4 names the device columns cuda
        for key, sorts in (("device", ("self_device_time_total", "self_cuda_time_total")), ("cpu", ("self_cpu_time_total",)),
                           ("memory", ("self_device_memory_usage", "self_cuda_memory_usage"))):
            for sort in sorts:
                try:
                    table = averages.table(sort_by=sort, row_limit=80)
                except (AttributeError, KeyError, ValueError):
                    continue
                Path(f"{stem}_{key}.txt").write_text(table)
                break
        print(f"FFNO_TORCH_PROFILE_WRITTEN rank={self.rank} {stem}", flush=True)
