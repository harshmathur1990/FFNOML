"""ffno/service/batched_backend.py must equal FFNO3D.forward: on the CPU, on a small random model, whatever the batches."""
import contextlib
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ffno.service.batched_backend import BatchedFFNOBackend
from ffno.service.fsdp_runtime import check_precision
from ffno.config import ATOM_CONFIG
from ffno.models.ffno_model import FFNO3D

H = {k: ATOM_CONFIG["H"][k] for k in ("levels", "log10_particle_mass", "multi3d_lte")}
CONFIG = dict(in_channels=6, out_channels=6, width=16, n_layers=2, spec_dropout=0.08, vertical_dropout=0.08,
              spec_dropout_layers=[0, 1], vertical_dropout_layers=[0, 1], hidden_spectral=16, hidden_vertical=16,
              z_min_wavelength=0.3, freq_mix_rank=4, species=[H])
# the head's T, ne and rho on solar scales; the outputs stay normalised to themselves (mean 0, std 1)
MEAN_X = np.array([3.8, 0.0, 0.0, 0.0, 16.0, -7.0], np.float32)
STD_X = np.array([0.4, 5.0, 5.0, 5.0, 2.0, 2.5], np.float32)


class BatchedBackendEqualsForward(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.model = FFNO3D(**CONFIG).eval()
        self.model.set_normalization(MEAN_X, STD_X, np.zeros(6), np.ones(6))
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if ".freq_u." in name:
                    p.normal_(std=0.1)                       # the low-rank mixing, zero at initialisation
        self.directory = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.directory.name, "model.pt")
        zeros, ones = np.zeros(6, np.float32), np.ones(6, np.float32)
        torch.save(dict(model_state=self.model.state_dict(), epoch=1, io_metadata=dict(Cin=6, Cout=6),
                        normalization_stats=dict(mean_X=zeros, std_X=ones, mean_Y=zeros, std_Y=ones)), self.path)
        self.x = torch.randn(6, 24, 11, 9)
        self.z = torch.linspace(14.0, -1.0, 24)[:, None, None].repeat(1, 11, 9) + 0.01 * torch.randn(24, 11, 9)

    def tearDown(self):
        self.directory.cleanup()

    def predict(self, **options):
        backend = BatchedFFNOBackend(self.path, lambda Cin, Cout, device: FFNO3D(**CONFIG), devices=["cpu"],
                                     log=lambda message: None, **options)
        return backend.predict_log10(self.x.numpy(), self.z.numpy(), 48e3, 48e3)

    def test_equals_forward_for_any_batches(self):
        with torch.no_grad():
            expected = self.model(self.x[None], self.z[None], 48e3, 48e3)[0]
        for options in (dict(chunk_depth=24, chunk_rows=11), dict(chunk_depth=1, chunk_rows=1),
                        dict(chunk_depth=5, chunk_rows=3)):
            with self.subTest(**options):
                self.assertLess((self.predict(**options) - expected).abs().max().item(), 2e-4)

    def test_bf16_autocast_is_opt_in(self):
        with torch.no_grad():
            expected = self.model(self.x[None], self.z[None], 48e3, 48e3)[0]
        default = self.predict(chunk_depth=5, chunk_rows=3)
        self.assertEqual(default.dtype, torch.float32)
        torch.testing.assert_close(default, self.predict(chunk_depth=5, chunk_rows=3, precision="float32"), rtol=0, atol=0)
        reduced = self.predict(chunk_depth=5, chunk_rows=3, precision="bf16")
        self.assertEqual(reduced.dtype, torch.float32)
        error = (reduced - expected).abs().max().item()
        self.assertGreater(error, 0.0)                     # bf16 products did run
        self.assertLess(error, 0.05 * expected.abs().max().item())
        with self.assertRaises(ValueError):
            self.predict(precision="fp16")

    def test_bf16_refused_on_gpus_without_native_support(self):
        with mock.patch.object(torch.cuda, "device", lambda device: contextlib.nullcontext()), \
                mock.patch.object(torch.cuda, "get_device_name", return_value="Tesla T4"):
            with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=False) as supported:
                with self.assertRaisesRegex(RuntimeError, "Tesla T4 .cuda:1. has no native bfloat16"):
                    check_precision("bf16", ["cpu", "cuda:1"])
                supported.assert_called_with(including_emulation=False)     # emulated bfloat16 does not count
                check_precision("float32", ["cuda:1"])
                check_precision("bf16", ["cpu"])
            with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
                check_precision("bf16", ["cuda:0", "cuda:1"])
        with self.assertRaises(ValueError):
            check_precision("fp16", [])

    def test_requests_give_the_pool_their_geometry(self):
        # the pool keeps a pass's batch size that fitted per request kind and geometry (its context); without one, every
        # pass of every request ran out of GPU memory and split again (+22% for a 252^2 JVP on T4s)
        backend = BatchedFFNOBackend(self.path, lambda Cin, Cout, device: FFNO3D(**CONFIG), devices=["cpu"],
                                     chunk_depth=5, chunk_rows=3, log=lambda _: None)
        features = self.x.numpy().copy()
        features[0] = 5500 + 100 * features[0]
        z = self.z.numpy() * 1e6
        span = float((self.z.amax(dim=0) - self.z.amin(dim=0)).max())
        backend.predict_si(features, z, 48e3, 48e3)
        self.assertEqual(backend.pool.context[:2], ("PREDICT", tuple(z.shape)))
        self.assertAlmostEqual(backend.pool.context[2], span, places=5)
        backend.jvp_si(features, z, 48e3, 48e3, np.ones_like(features) * 0.01)
        self.assertEqual(backend.pool.context[:2], ("JVP", tuple(z.shape)))

    def test_any_worker_exception_ends_the_pass(self):
        # an exception other than RuntimeError (out of memory is one) must end the pass at once, not leave its batch
        # pending and the other workers waiting for it
        import threading
        backend = BatchedFFNOBackend(self.path, lambda Cin, Cout, device: FFNO3D(**CONFIG), devices=["cpu"],
                                     log=lambda _: None)
        backend.pool.streams = 3

        def work(replica, device, a, b):
            if a == 4:
                raise ValueError("a batch's own error")
        done = threading.Event()
        errors = []

        def run():
            try:
                backend.pool.run(20, 2, work)
            except ValueError as error:
                errors.append(error)
            done.set()
        threading.Thread(target=run, daemon=True).start()
        self.assertTrue(done.wait(30), "the pass did not end")
        self.assertEqual([str(e) for e in errors], ["a batch's own error"])

    def test_each_gpu_runs_one_run_of_consecutive_batches(self):
        # the host fields' pages of a depth batch are on the NUMA node of the GPU that owns it (_HostFields.place)
        from ffno.service.batched_backend import owner
        for total, step, owners in ((452, 16, 4), (452, 16, 3), (24, 5, 2), (7, 16, 4)):
            found = [owner(start, total, step, owners) for start in range(0, total, step)]
            self.assertEqual(found, sorted(found))
            counts = [found.count(o) for o in set(found)]
            self.assertLessEqual(max(counts) - min(counts), 1)

    def test_populations_beyond_float32_are_limited(self):
        messages = []
        backend = BatchedFFNOBackend(self.path, lambda Cin, Cout, device: FFNO3D(**CONFIG), devices=["cpu"], log=messages.append)
        log10 = torch.full((6, 24, 11, 9), 10.0)
        log10[4, 3, 2, 1], log10[5, 3, 2, 1], log10[0, 4, 2, 1] = 44.9, 41.9, -50.0
        backend.predict_log10 = lambda *arguments: log10
        features = self.x.numpy().copy()
        features[0] = 1e4
        populations = backend.predict_si(features, self.z.numpy() * 1e6, 48e3, 48e3)
        self.assertTrue(np.isfinite(populations).all() and (populations > 0).all())
        self.assertAlmostEqual(np.log10(populations[3, 2, 1, 4]), 37.0, places=4)
        self.assertAlmostEqual(np.log10(populations[4, 2, 1, 0]), -37.0, places=4)
        self.assertAlmostEqual(np.log10(populations[0, 0, 0, 0]), 10.0, places=4)
        self.assertTrue(any("3 predicted populations" in message for message in messages))


@unittest.skipUnless(torch.cuda.is_available(), "pinned host fields need a GPU")
class PinnedHostFields(unittest.TestCase):
    """Batches of a pinned field go to and from a GPU by strided DMA, bit for bit; free blocks are reused."""

    def setUp(self):
        from ffno.service import batched_backend
        self.module = batched_backend
        self.host = batched_backend._HostFields()
        if self.host.cudart is None:
            self.skipTest("pinned host fields are off (FFNO_BATCHED_PINNED=0 or no CUDA runtime library)")
        self.host.budget = 1e9
        self.patch = mock.patch.object(batched_backend, "HOST", self.host)
        self.patch.start()
        batched_backend._WORKER.staging = batched_backend._Staging()

    def tearDown(self):
        self.patch.stop()
        del self.module._WORKER.staging

    def test_depth_and_row_batches_round_trip_exactly(self):
        field = self.host.empty(5, 12, 7, 9)
        field.copy_(torch.randn(5, 12, 7, 9))
        copy = self.host.empty(5, 12, 7, 9)
        for batch in ((slice(None), slice(3, 7)), (slice(None), slice(None), slice(2, 5)), (slice(None), slice(11, 12))):
            view = field[batch]
            self.assertIsNotNone(self.host.rows(view))
            device = self.module.to_device(view, "cuda")
            torch.cuda.current_stream().synchronize()
            self.assertTrue(torch.equal(device.cpu(), view))
            self.module.to_host_many([(copy[batch], device * 2)])
            self.assertTrue(torch.equal(copy[batch], view * 2))
        self.assertIsNone(self.host.rows(torch.empty(5, 12, 7, 9)[:, 3:7]))     # pageable: through staging

    def test_out_of_memory_before_the_writes_leaves_the_fields_unchanged(self):
        # a VJP batch adds to cotangents read from the fields and is retried after running out of memory: no field may
        # be written before every device allocation of the batch's results has succeeded
        first, second = self.host.empty(2, 6, 4, 4), self.host.empty(2, 6, 4, 4)
        first.fill_(1.0)
        second.fill_(1.0)
        values = [torch.full((2, 3, 4, 4), 5.0, device="cuda") for _ in range(2)]
        contiguous, calls = torch.Tensor.contiguous, []

        def failing(tensor, *arguments, **keywords):
            calls.append(1)
            if len(calls) == 2:
                raise torch.cuda.OutOfMemoryError("simulated")
            return contiguous(tensor, *arguments, **keywords)
        with mock.patch.object(torch.Tensor, "contiguous", failing):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                self.module.to_host_many([(first[:, :3], values[0]), (second[:, :3], values[1])])
        torch.cuda.synchronize()
        self.assertTrue(bool((first == 1).all()) and bool((second == 1).all()))

    def test_out_of_memory_in_a_staged_copy_leaves_the_pinned_fields_unchanged(self):
        # a batch with pinned and pageable destinations: copying a non-contiguous device value into staging may allocate
        # a device temporary, so it must run out of memory before any DMA into a pinned field
        pinned, pageable = self.host.empty(2, 6, 4, 4), torch.ones(2, 6, 4, 4)
        pinned.fill_(1.0)
        values = [torch.full((2, 3, 4, 4), 5.0, device="cuda"), torch.full((2, 4, 4, 3), 5.0, device="cuda")]
        copy = torch.Tensor.copy_

        def failing(tensor, source, *arguments, **keywords):
            if tensor.device.type == "cpu" and source.device.type == "cuda":
                raise torch.cuda.OutOfMemoryError("simulated")
            return copy(tensor, source, *arguments, **keywords)
        with mock.patch.object(torch.Tensor, "copy_", failing):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                self.module.to_host_many([(pinned[:, :3], values[0]),
                                          (pageable[:, :3], values[1].transpose(1, 3).transpose(2, 3))])
        torch.cuda.synchronize()
        self.assertTrue(bool((pinned == 1).all()) and bool((pageable == 1).all()))

    def test_a_surviving_view_keeps_its_block_from_reuse(self):
        held = []                                   # every other block stays in use
        for keep in (lambda f: f[1:], lambda f: f.numpy()):
            field = self.host.empty(4, 8, 8, 8)
            pointer, view = field.data_ptr(), keep(field)
            del field
            held.append(self.host.empty(4, 8, 8, 8))
            self.assertNotEqual(held[-1].data_ptr(), pointer)
            del view
            held.append(self.host.empty(4, 8, 8, 8))
            self.assertEqual(held[-1].data_ptr(), pointer)

    def test_after_a_failed_registration_new_fields_are_pageable(self):
        kept = self.host.empty(2, 4, 4, 4)
        with mock.patch.object(torch.cuda.cudart(), "cudaHostRegister", return_value=1), \
                self.assertWarns(UserWarning):
            self.assertIsNone(self.host.rows(self.host.empty(3, 4, 4, 4)))
        self.assertIsNone(self.host.rows(self.host.empty(5, 4, 4, 4)))
        self.assertIsNotNone(self.host.rows(kept))

    def test_a_view_beyond_the_largest_pitch_goes_through_staging(self):
        field = self.host.empty(2, 4, 4, 4)
        self.assertIsNotNone(self.host.rows(field))
        self.host.MAX_PITCH = 64
        self.assertIsNone(self.host.rows(field))

    def test_free_blocks_are_reused_and_the_budget_holds(self):
        field = self.host.empty(4, 8, 8, 8)
        pointer = field.data_ptr()
        held = self.host.empty(4, 8, 8, 8)
        self.assertNotEqual(held.data_ptr(), pointer)
        del field
        self.assertEqual(self.host.empty(4, 8, 8, 8).data_ptr(), pointer)
        self.host.budget = 2 * 4 * 8 ** 3 * 4               # the held field, and a free one to release
        big = self.host.empty(4, 16, 8, 8)            # over budget even then: pageable
        self.assertIsNone(self.host.rows(big))


if __name__ == "__main__":
    unittest.main()
