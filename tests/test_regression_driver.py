"""run_regression.sh with stand-in interpreters: a part past its time limit fails as timed out, and the mpi part runs every
check and lists each failure (the injected-failure worker included) instead of stopping at the first. run_runtime_tests.sh,
when stopped, stops its running case's processes, those that ignore TERM included."""

import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]


def executable(work, name, source):
    path = Path(work) / name
    path.write_text("#!/bin/bash\n" + source)
    path.chmod(0o755)
    return path


@unittest.skipIf(shutil.which("timeout") is None, "run_regression.sh needs GNU timeout")
class RegressionDriver(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.work = Path(self.directory.name)
        self.output = self.work / "output"

    def tearDown(self):
        self.directory.cleanup()

    def regression(self, parts, **settings):
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("REGRESSION_")}
        environment.update(HSEMHS_EOS_TABLE="/nonexistent/eos_table.h5", **settings)
        return subprocess.run(["bash", str(ROOT / "run_regression.sh"), str(self.output), *parts], env=environment,
                              capture_output=True, text=True, timeout=300)

    def test_a_part_past_its_limit_fails_as_timed_out(self):
        python = executable(self.work, "python", "sleep 120\n")
        start = time.monotonic()
        result = self.regression(["bf16"], REGRESSION_BF16_PYTHON=str(python), REGRESSION_TIMEOUT_BF16="2")
        self.assertLess(time.monotonic() - start, 60)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("FAIL (timed out after 2 s)", (self.output / "summary.txt").read_text())
        self.assertIn("REGRESSION_PART_TIMEOUT bf16", (self.output / "bf16.log").read_text())

    def test_processes_that_ignore_term_are_killed_after_the_limit(self):
        # the part's shell ends on TERM; its child ignores TERM and must still be gone once the driver returns
        pid = self.work / "worker.pid"
        python = executable(self.work, "python",
                            f"bash -c 'trap \"\" TERM; echo $$ > {pid}; exec sleep 120' &\nwait\n")
        result = self.regression(["bf16"], REGRESSION_BF16_PYTHON=str(python), REGRESSION_TIMEOUT_BF16="2",
                                 REGRESSION_KILL_AFTER="8")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("FAIL (timed out after 2 s)", (self.output / "summary.txt").read_text())
        worker = int(pid.read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(worker, 0)

    def test_a_failing_part_is_not_reported_as_timed_out(self):
        python = executable(self.work, "python", "exit 3\n")
        result = self.regression(["bf16"], REGRESSION_BF16_PYTHON=str(python))
        self.assertEqual(result.returncode, 1)
        summary = (self.output / "summary.txt").read_text()
        self.assertIn("FAIL", summary)
        self.assertNotIn("timed out", summary)

    def test_a_time_limit_must_be_seconds(self):
        result = self.regression(["bf16"], REGRESSION_TIMEOUT_BF16="soon")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not a number of seconds", result.stderr)
        result = self.regression(["bf16"], REGRESSION_KILL_AFTER="7")
        self.assertEqual(result.returncode, 2)
        self.assertIn("at least 8 s", result.stderr)

    def test_the_mpi_part_runs_every_check_and_lists_each_failure(self):
        calls = self.work / "calls.txt"
        mpiexec = executable(self.work, "mpiexec", 'export TEST_RANKS=$2; shift 2; exec "$@"\n')
        # three checks fail: the hybrid worker, the injected-failure worker on 2 ranks (exits 0 without its marker),
        # and the analytic LM validation with the Krylov solver
        julia = executable(self.work, "julia", f"""echo "$* ranks=${{TEST_RANKS:-}}" >> {calls}
[[ "$*" == *"using MPI"* ]] && {{ printf %s {mpiexec}; exit 0; }}
[[ "$*" == *mpi_hybrid_worker.jl* ]] && exit 1
[[ "${{LM_VALIDATION_LINEAR_SOLVER:-}}" == krylov ]] && exit 5
if [[ "$*" == *mpi_phase4_failure_worker.jl* && "${{TEST_RANKS}}" != 2 ]]; then
    echo "MPI_PHASE4_FAILURE_RECOVERY_OK ranks=${{TEST_RANKS}}"
fi
[[ "$*" == *mpi_halo_worker.jl* ]] && echo "MPI_HALO_OK ranks=${{TEST_RANKS}}"
exit 0
""")
        result = self.regression(["mpi"], REGRESSION_JULIA=str(julia))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        log = (self.output / "mpi.log").read_text()
        self.assertIn("MPI_PART_FAILED 3 checks:", log)
        self.assertNotIn("MPI_PART_OK", log)
        self.assertEqual(log.count("MPI_CHECK_FAILED"), 3)
        self.assertIn("MPI_CHECK_FAILED exit=1 expect MPI_PHASE4_FAILURE_RECOVERY_OK ranks=2", log)
        self.assertIn("MPI_CHECK_FAILED exit=5 env LM_VALIDATION_LINEAR_SOLVER=krylov", log)
        invoked = calls.read_text()
        for ranks in (1, 2, 4):
            self.assertIn(f"test/mpi_phase4_failure_worker.jl ranks={ranks}", invoked)
        for ranks in (1, 2, 3, 4):
            self.assertIn(f"test/mpi_halo_worker.jl ranks={ranks}", invoked)
        # the checks after the first failure ran too, the last one included
        self.assertIn("scripts/validate_gpu_control_timeout.jl", invoked)
        self.assertIn("FAIL", (self.output / "summary.txt").read_text())



@unittest.skipIf(shutil.which("timeout") is None, "run_runtime_tests.sh needs GNU timeout")
class RuntimeTestsDriver(unittest.TestCase):
    """The runtime driver's first case: the srun stand-in reaches the node by ssh, which runs "python" as torchrun. The ssh
    stand-in runs the step on this host in a session of its own, as sshd does, and hangs it up when it is stopped, as a
    closed connection does. "torchrun" starts a worker in a session of its own, as torchrun does, which it stops on TERM
    with KILL 3 s later, and a child in its own process group; both ignore TERM and HUP."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.work = Path(self.directory.name)
        self.pids = [self.work / "worker.pid", self.work / "child.pid"]
        executable(self.work, "ssh", 'setsid bash -c "${@: -1}" & session=$!\n'
                   "trap 'kill -HUP -- -$session 2>/dev/null; exit 129' TERM HUP INT\n"
                   'wait $session\n')
        self.julia = executable(self.work, "julia", '[[ "$*" == *"using MPI"* ]] && printf /bin/true\nexit 0\n')
        stubborn = "trap \"\" TERM HUP; echo $$ > {}; exec sleep 300"
        self.python = executable(self.work, "python",
                                 # the trap first: the test signals once both pids are written
                                 "trap 'kill -TERM -- -$worker; sleep 3; kill -KILL -- -$worker; exit 143' TERM HUP\n"
                                 f"setsid bash -c '{stubborn.format(self.pids[0])}' & worker=$!\n"
                                 f"bash -c '{stubborn.format(self.pids[1])}' &\n"
                                 "wait\n")
        self.environment = {key: value for key, value in os.environ.items()
                            if not key.startswith(("SLURM_", "FFNO_", "RUNTIME_TESTS_", "REGRESSION_"))}
        self.environment["PATH"] = f"{self.work}:{os.environ['PATH']}"

    def tearDown(self):
        for path in self.pids:
            if path.exists() and path.read_text().strip():
                try:
                    os.kill(int(path.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.directory.cleanup()

    def stubborn(self, process, seconds=60):
        """The worker's and the child's pids, once both run."""
        deadline = time.monotonic() + seconds
        while not all(path.exists() and path.read_text().strip() for path in self.pids):
            self.assertIsNone(process.poll(), "the driver ended before its first case started")
            self.assertLess(time.monotonic(), deadline, "the first case did not start")
            time.sleep(0.2)
        return [int(path.read_text()) for path in self.pids]

    def assert_stopped(self, pids, seconds):
        deadline = time.monotonic() + seconds          # the node's cleanup runs after the driver has ended
        for pid in pids:
            while True:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                if time.monotonic() > deadline:
                    state = subprocess.run(["ps", "-o", "pid,pgid,sid,stat,args", "-p", str(pid)],
                                           capture_output=True, text=True).stdout
                    self.fail(f"process {pid} still runs {seconds} s after the driver ended:\n{state}")
                time.sleep(0.2)

    def test_a_stopped_driver_stops_its_case_and_processes_that_ignore_term(self):
        driver = subprocess.Popen(["bash", str(ROOT / "FFNOInversion.jl/scripts/run_runtime_tests.sh"),
                                   str(self.work / "output"), "99"],
                                  env=dict(self.environment, RUNTIME_TESTS_JULIA=str(self.julia),
                                           RUNTIME_TESTS_PYTHON=str(self.python), RUNTIME_TESTS_KILL_AFTER="2"),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            stubborn = self.stubborn(driver)
            driver.send_signal(signal.SIGTERM)
            self.assertEqual(driver.wait(timeout=30), 143)
            self.assert_stopped(stubborn, 20)
        finally:
            if driver.poll() is None:
                driver.kill()

    def test_a_stopped_case_ends_only_once_its_node_processes_are_gone(self):
        # the GPU step itself ignores TERM and HUP, and no torchrun stops it: the node's KILL comes after the grace
        # (2 + 35 s), and the driver (whose next case would start then) must not end before
        self.python = executable(self.work, "python", f"trap '' TERM HUP\necho $$ > {self.pids[0]}\nexec sleep 300\n")
        driver = subprocess.Popen(["bash", str(ROOT / "FFNOInversion.jl/scripts/run_runtime_tests.sh"),
                                   str(self.work / "output"), "99"],
                                  env=dict(self.environment, RUNTIME_TESTS_JULIA=str(self.julia),
                                           RUNTIME_TESTS_PYTHON=str(self.python), RUNTIME_TESTS_KILL_AFTER="2"),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 60
            while not (self.pids[0].exists() and self.pids[0].read_text().strip()):
                self.assertIsNone(driver.poll(), "the driver ended before its first case started")
                self.assertLess(time.monotonic(), deadline, "the first case did not start")
                time.sleep(0.2)
            step = int(self.pids[0].read_text())
            driver.send_signal(signal.SIGTERM)
            self.assertEqual(driver.wait(timeout=240), 143)
            with self.assertRaises(ProcessLookupError):         # gone when the driver ends, not later
                os.kill(step, 0)
        finally:
            if driver.poll() is None:
                driver.kill()

    def node_ssh(self, cleanup, session_command='"$last"'):
        """An ssh stand-in whose cleanup connections (those without -tt) run CLEANUP instead of the command."""
        executable(self.work, "ssh", f'[[ " $* " == *" -tt "* ]] || {{ {cleanup}; }}\nlast="${{@: -1}}"\n'
                   f'setsid bash -c {session_command} & session=$!\n'
                   "trap 'kill -HUP -- -$session 2>/dev/null; exit 129' TERM HUP INT\n"
                   'wait $session\n')

    def test_a_failed_cleanup_connection_still_holds_the_driver_until_the_node_processes_are_gone(self):
        # as above, but the node refuses the stand-in's second (cleanup) connection: the hangup path stops the step
        self.node_ssh("exit 255")
        self.test_a_stopped_case_ends_only_once_its_node_processes_are_gone()

    def test_a_cleanup_connection_that_fails_late_still_holds_the_driver(self):
        # the cleanup connection fails only after 40 s (as one that times out connecting): its time and the hangup
        # path's must both fit in the driver's wait
        self.node_ssh("sleep 40; exit 255")
        self.test_a_stopped_case_ends_only_once_its_node_processes_are_gone()

    def test_a_cleanup_connection_that_hangs_is_killed_within_the_budget(self):
        # the cleanup connection ignores TERM and never ends: it is killed at G + 25 s, the hangup path stops the step,
        # and no cleanup process outlives the driver
        stopper = self.work / "stopper.pid"
        self.node_ssh(f"trap '' TERM; echo $$ > {stopper}; exec sleep 300")
        self.test_a_stopped_case_ends_only_once_its_node_processes_are_gone()
        with self.assertRaises(ProcessLookupError):
            os.kill(int(stopper.read_text()), 0)

    def test_a_node_whose_process_group_is_not_recorded_still_holds_the_driver(self):
        # the node cannot write its process group where the stand-in looks (as with a node-local directory): cleanup
        # is not confirmed, and the hangup path stops the step
        self.node_ssh("exit 0", session_command='"${last//srun-step./srun-step-elsewhere/}"')
        self.test_a_stopped_case_ends_only_once_its_node_processes_are_gone()

    def test_the_runtime_part_past_its_limit_leaves_no_case_running(self):
        # through run_regression.sh, with its shortest TERM-to-KILL time (8 s; the runtime driver's grace is then 2 s)
        regression = subprocess.Popen(
            ["bash", str(ROOT / "run_regression.sh"), str(self.work / "regression"), "runtime"],
            env=dict(self.environment, HSEMHS_EOS_TABLE="/nonexistent/eos_table.h5",
                     REGRESSION_GPU_SETUP=f"export PATH={self.work}:$PATH", REGRESSION_JULIA=str(self.julia),
                     REGRESSION_GPU_PYTHON=str(self.python), REGRESSION_RUNTIME_GPUS="99",
                     REGRESSION_TIMEOUT_RUNTIME="10", REGRESSION_KILL_AFTER="8"),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            stubborn = self.stubborn(regression)
            output, _ = regression.communicate(timeout=60)
            self.assertEqual(regression.returncode, 1, output)
            self.assertIn("FAIL (timed out after 10 s)", (self.work / "regression/summary.txt").read_text())
            self.assert_stopped(stubborn, 20)
        finally:
            if regression.poll() is None:
                regression.kill()


if __name__ == "__main__":
    unittest.main()
