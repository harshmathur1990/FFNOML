"""run_regression.sh with stand-in interpreters: a part past its time limit fails as timed out, and the mpi part runs every
check and lists each failure (the injected-failure worker included) instead of stopping at the first."""

import os
from pathlib import Path
import shutil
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
                                 REGRESSION_KILL_AFTER="3")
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
        # the checks after the first failure ran too, the last one included
        self.assertIn("scripts/validate_gpu_control_timeout.jl", invoked)
        self.assertIn("FAIL", (self.output / "summary.txt").read_text())


if __name__ == "__main__":
    unittest.main()
