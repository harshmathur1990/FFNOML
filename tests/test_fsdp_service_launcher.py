"""Exercise the service launchers and the runtime probes' Slurm steps without requiring Slurm, ssh or GPUs."""

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "FFNOInversion.jl/scripts"
LAUNCHER = SCRIPTS / "ffno_fsdp_service.sh"


def executable(work, name, source):
    path = Path(work) / name
    path.write_text("#!/bin/bash\nset -eu\n" + source)
    path.chmod(0o755)
    return path


def service_variables():
    """Every FFNO_* variable the Python service reads (FFNO_BATCHED_* are passed on by prefix)."""
    names = set()
    for source in (ROOT / "ffno").rglob("*.py"):
        names.update(re.findall(r'environ(?:\.get)?[(\[]\s*"(FFNO_[A-Z0-9_]+)"', source.read_text()))
    return sorted(name for name in names if not name.startswith("FFNO_BATCHED_"))


class FSDPServiceLauncherTests(unittest.TestCase):
    def test_static_rendezvous_preserves_host_order_with_reversed_slurm_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)

            def executable(name, source):
                path = work / name
                path.write_text("#!/bin/bash\nset -eu\n" + source)
                path.chmod(0o755)
                return path

            executable("scontrol", "printf 'gpu-1-73\\ngpu-1-106\\n'\n")
            executable("hostname", 'printf "%s\\n" "$TEST_HOST"\n')
            executable("srun", 'while [[ "$1" != env ]]; do shift; done\nexec "$@"\n')
            python = executable("capture-python", 'printf "%s\\n" "$@" > "$TEST_ARGS"\n')
            manifest = work / "manifest.toml"
            manifest.write_text("")
            captured = work / "arguments.txt"
            environment = dict(os.environ,
                PATH=f"{work}:{os.environ['PATH']}",
                SLURM_JOB_ID="2290846", SLURM_NNODES="2",
                SLURM_JOB_NODELIST="gpu-1-[73,106]",
                FFNO_PACKAGE_DIR=str(ROOT / "FFNOInversion.jl"),
                FFNO_FSDP_PYTHON=str(python), TEST_ARGS=str(captured),
                FFNO_FSDP_GPUS_PER_NODE="4")

            # The second host launches first and receives Slurm task rank 0.
            for host, task_rank, node_rank in [("gpu-1-106", "0", "1"),
                                                ("gpu-1-73", "1", "0")]:
                with self.subTest(host=host):
                    result = subprocess.run(
                        ["bash", str(LAUNCHER), str(manifest)],
                        env=dict(environment, TEST_HOST=host, SLURM_PROCID=task_rank),
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    arguments = captured.read_text().splitlines()
                    self.assertEqual(arguments[:2], ["-m", "torch.distributed.run"])
                    options = dict(arg[2:].split("=", 1) for arg in arguments
                                   if arg.startswith("--"))
                    # Only static rendezvous honors the supplied node rank.
                    self.assertEqual(options["rdzv_backend"], "static")
                    self.assertEqual(options["node_rank"], node_rank)
                    self.assertEqual(options["rdzv_endpoint"], "gpu-1-73:36846")
                    self.assertEqual(options["nnodes"], "2")
                    self.assertEqual(options["nproc_per_node"], "4")
                    self.assertEqual(Path(arguments[-1]), manifest.resolve())


class SSHLauncherForwarding(unittest.TestCase):
    """The ssh launchers start the service with every service setting of this environment (the Slurm launcher's srun
    and the local launcher pass the whole environment)."""

    def run_launcher(self, script, extra):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            captured = work / "ssh-commands.txt"
            executable(work, "ssh", 'if [[ "$*" == *"ip -4 -br addr"* ]]; then echo "ib0 UP 10.0.0.1/24"; exit 0; fi\n'
                       'printf "%s\\n" "${@: -1}" >> "$TEST_CAPTURE"\n')
            manifest = work / "manifest.toml"
            manifest.write_text("")
            names = service_variables() + ["FFNO_BATCHED_STREAMS"]
            values = {name: f"value{index}" for index, name in enumerate(names)}
            environment = {key: value for key, value in os.environ.items() if not key.startswith("FFNO_")}
            environment.update(values, PATH=f"{work}:{os.environ['PATH']}", TEST_CAPTURE=str(captured), **extra)
            result = subprocess.run(["bash", str(SCRIPTS / script), str(manifest)], env=environment,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            return values, captured.read_text()

    def assert_forwarded(self, values, command, exempt=()):
        self.assertIn("FFNO_SERVICE_P2P_BATCH", values)
        self.assertIn("FFNO_FSDP_DIAGNOSTICS", values)
        for name, value in values.items():
            if name not in exempt:
                with self.subTest(name=name):
                    self.assertIn(f"{name}={value}", command)

    def test_ssh_launcher_forwards_every_service_setting(self):
        values, command = self.run_launcher("ffno_fsdp_service_ssh.sh", {"FFNO_FSDP_SERVICE_HOST": "gpuhost"})
        self.assert_forwarded(values, command)

    def test_cpu_hosts_launcher_forwards_every_service_setting(self):
        values, command = self.run_launcher("ffno_fsdp_service_cpu_hosts.sh",
                                            {"FFNO_FSDP_CPU_HOSTS": "node1", "FFNO_FSDP_IFACE": "ib0"})
        # the launcher itself runs the ranks on the CPU
        self.assert_forwarded(values, command, exempt=("FFNO_FSDP_DEVICE",))
        self.assertIn("FFNO_FSDP_DEVICE=cpu", command)


class ProbeStepSrunArguments(unittest.TestCase):
    """The runtime probes' GPU steps take the service step's extra srun options from FFNO_FSDP_SRUN_ARGS (e.g.
    --network=no_vni on Olivia) instead of a fixed --network=no_vni."""

    def srun_arguments(self, script, arguments, srun_args):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            captured = work / "srun-arguments.txt"
            executable(work, "srun", 'printf "%s\\n" "$@" > "$TEST_CAPTURE"\n')
            executable(work, "scontrol", "echo node1\n")
            environment = dict(os.environ, PATH=f"{work}:{os.environ['PATH']}", TEST_CAPTURE=str(captured),
                               SLURM_JOB_ID="2290846", SLURM_NNODES="1", SLURM_JOB_NODELIST="node1",
                               FFNO_PACKAGE_DIR=str(ROOT / "FFNOInversion.jl"), FFNO_RUNTIME_CASE_DIR=str(work),
                               FFNO_FSDP_GPUS_PER_NODE="2")
            environment.pop("FFNO_FSDP_SRUN_ARGS", None)
            if srun_args is not None:
                environment["FFNO_FSDP_SRUN_ARGS"] = srun_args
            result = subprocess.run(["bash", str(SCRIPTS / script), *arguments], env=environment,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            return captured.read_text().splitlines()

    def test_probe_steps_take_the_service_steps_srun_options(self):
        for script, arguments in (("nested_gpu_step.sh", ["success"]), ("run_gloo_control.sh", [])):
            with self.subTest(script=script):
                options = self.srun_arguments(script, arguments, "--network=no_vni --exclusive")
                self.assertEqual(options[:4], ["--overlap", "--exact", "--kill-on-bad-exit=1", "--mpi=none"])
                self.assertEqual(options[4:7], ["--network=no_vni", "--exclusive", "--cpu-bind=none"])
                options = self.srun_arguments(script, arguments, None)
                self.assertEqual(options[4], "--cpu-bind=none")
                self.assertFalse(any(option.startswith("--network") for option in options))

if __name__ == "__main__":
    unittest.main()
