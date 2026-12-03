"""Forward.jl's crash-safe result updates: the result file is replaced only by a complete, durable, validated copy."""
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def julia_function_source(name):
    source = (ROOT / "Forward.jl").read_text()
    start = source.index(f"function {name}(")
    next_function = source.find("\nfunction ", start + 1)
    return source[start:] if next_function == -1 else source[start:next_function]


class AtomicResultUpdateTests(unittest.TestCase):
    def test_staged_file_is_synced_and_validated_before_atomic_rename(self):
        function = julia_function_source("atomic_result_update!")

        copy = function.index("cp(result_h5, staging_h5; force=false)")
        update = function.index("operation(staging_h5)", copy)
        sync = function.index("fsync_file(staging_h5)", update)
        validate = function.index("validate(staging_h5)", sync)
        publish = function.index("atomic_replace_file(staging_h5, result_h5)", validate)
        sync_directory = function.index("fsync_directory(", publish)

        self.assertLess(copy, update)
        self.assertLess(update, sync)
        self.assertLess(sync, validate)
        self.assertLess(validate, publish)
        self.assertLess(publish, sync_directory)

    def test_failed_update_removes_only_the_staging_file(self):
        function = julia_function_source("atomic_result_update!")
        handler = function[function.index("catch exception"):]

        self.assertIn("rm(staging_h5)", handler)
        self.assertNotIn("rm(result_h5)", handler)
        self.assertIn("rethrow()", handler)

    def test_publication_uses_direct_atomic_rename(self):
        function = julia_function_source("atomic_replace_file")

        self.assertIn("ccall(:rename", function)
        self.assertNotIn("mv(", function)

    def test_synthesis_results_are_written_only_to_the_staging_file(self):
        function = julia_function_source("save_synthesis_results")

        self.assertIn("atomic_result_update!(out_h5", function)
        self.assertIn("h5open(staging_h5,", function)
        self.assertNotIn("h5open(out_h5", function)
        self.assertIn("validate_synthesis_results(staging_h5", function)


if __name__ == "__main__":
    unittest.main()
