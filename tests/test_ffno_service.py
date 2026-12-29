"""The FFNO service through its socket protocol, started by its launcher on the CPU: one process and two torchrun ranks,
each resident, streamed and chosen automatically (FFNO_SERVICE_MODE), give the same predictions, JVPs and VJPs, and the
JVP of any of them is the adjoint of the VJP of any other (<J v, w> = <v, J^T w>). One rank rearranges requests and
replies on the host."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_batched_backend as fixtures
from ffno.service.fsdp_service import _listen, read_array, write_array

ROOT = Path(__file__).resolve().parents[1]


class FFNOService(unittest.TestCase):
    setUp = fixtures.BatchedBackendEqualsForward.setUp
    tearDown = fixtures.BatchedBackendEqualsForward.tearDown

    def service(self, mode, ranks=1, seed=None):
        """[populations, JVP, feature VJP, height VJP, the VJP's seed] of one service run; seed: the VJP's cotangent
        (default 1 / populations)."""
        tag = f'{mode}-{ranks}'
        manifest = Path(self.directory.name) / f'{tag}.toml'
        port_file = Path(self.directory.name) / f'{tag}.port'
        kwargs = {key: value for key, value in fixtures.CONFIG.items() if key != 'species'}
        kwargs['atoms'] = ['H']
        # port 0: the service binds a free port and reports it in port_file, as the Julia client asks it to
        manifest.write_text('[service]\nbind_host="127.0.0.1"\nport=0\ntoken="service-test"\n'
            'port_file='+json.dumps(str(port_file))+'\n'
            '[[models]]\nname="H"\ncheckpoint_path='+json.dumps(self.path)+'\nlevel_names='+json.dumps(
                [f'H level {i}' for i in range(1, 7)])+'\n'
            '[models.factory_kwargs]\n'+'\n'.join(key+'='+json.dumps(value) for key,value in kwargs.items())+'\n')
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(('FFNO_BATCHED_', 'FFNO_SERVICE_', 'FFNO_FSDP_'))}
        env.update(FFNO_FSDP_PYTHON=sys.executable, FFNO_FSDP_DEVICE='cpu', FFNO_FSDP_NPROC=str(ranks),
                   FFNO_SERVICE_MODE=mode, FFNO_BATCHED_CHUNK_DEPTH='3', FFNO_BATCHED_CHUNK_ROWS='2',
                   OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        log = Path(self.directory.name) / f'{tag}.log'
        with log.open('w') as stream:
            process = subprocess.Popen(['bash', str(ROOT/'FFNOInversion.jl/scripts/ffno_fsdp_service_local.sh'),
                                        str(manifest)], env=env, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
        connection = None
        try:
            deadline = time.monotonic()+120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    self.fail(log.read_text())
                if not port_file.exists():
                    time.sleep(.05)
                    continue
                port, token = port_file.read_text().split()
                self.assertEqual(token, 'service-test')
                try:
                    connection = socket.create_connection(('127.0.0.1', int(port)), timeout=1)
                    break
                except OSError:
                    time.sleep(.05)
            self.assertIsNotNone(connection, log.read_text())
            connection.settimeout(120)
            reader = connection.makefile('rb', buffering=0)
            connection.sendall(b'HELLO service-test\n')
            self.assertEqual(reader.readline().decode().strip(), f'READY 2 {ranks} 1 FFNO_PASSES')
            torch.manual_seed(11)
            x = torch.randn(6, 12, 4, 3)
            x[0] = 5500+100*x[0]; x[1:4] *= 100; x[4] = 16+.1*x[4]; x[5] = -7+.1*x[5]
            x = x.numpy(); z = self.z[:12, :4, :3].numpy()*1e6
            direction = np.ones_like(x)*.01
            results = []
            for operation in ('PREDICT', 'JVP', 'VJP'):
                connection.sendall(f'{operation} H 12 4 3 6 48000 48000\n'.encode())
                write_array(connection, x); write_array(connection, z)
                if operation == 'JVP':
                    write_array(connection, direction)
                if operation == 'VJP':
                    seed = 1/np.maximum(results[0], 1e-30) if seed is None else seed
                    write_array(connection, seed)
                self.assertEqual(reader.readline().decode().strip(), f'OK {operation} 12 4 3 6', log.read_text())
                if operation == 'VJP':
                    results.extend([read_array(connection, x.shape), read_array(connection, z.shape)])
                else:
                    results.append(read_array(connection, (12, 4, 3, 6)))
            # the population mesh's VJP on the held inputs: the same feature cotangent, no height cotangent
            connection.sendall(b'VJP H 12 4 3 6 48000 48000 FIXED_HEIGHTS SAME_INPUTS\n')
            write_array(connection, seed)
            self.assertEqual(reader.readline().decode().strip(), 'OK VJP 12 4 3 6')
            fixed_features = read_array(connection, x.shape)              # and no height cotangent follows
            np.testing.assert_allclose(fixed_features, results[2], rtol=1e-4, atol=1e-4*np.abs(results[2]).max())
            connection.sendall(b'MEMORY\n')
            self.assertEqual(reader.readline().decode().strip(), f'OK MEMORY {ranks}')
            for _ in range(ranks):
                self.assertEqual(len(reader.readline().split()), 5)
            connection.sendall(b'SHUTDOWN\n')
            self.assertEqual(reader.readline(), b'BYE\n')
            reader.close(); connection.close(); connection = None
            self.assertEqual(process.wait(timeout=60), 0, log.read_text())
            text = log.read_text()
            self.assertIn(f'FFNO_FSDP_SERVICE_LISTENING port={port} ', text)
            self.assertIn('path='+('stream' if mode == 'stream' else 'resident'), text)
            return results + [seed, direction]
        finally:
            if connection is not None:
                connection.close()
            if process.poll() is None:
                process.terminate(); process.wait(timeout=10)

    def test_ranks_and_modes_give_the_same_results(self):
        reference = self.service('resident')
        runs = {('resident', 1): reference}
        for mode, ranks in (('auto', 1), ('stream', 1), ('resident', 2), ('stream', 2)):
            with self.subTest(mode=mode, ranks=ranks):
                actual = runs[mode, ranks] = self.service(mode, ranks, seed=reference[4])
                for a, b in zip(actual[:4], reference[:4]):
                    self.assertTrue(np.isfinite(a).all())
                    difference = np.linalg.norm(a.astype('float64')-b.astype('float64'))
                    scale = max(np.linalg.norm(b.astype('float64')), 1e-30)
                    self.assertLess(difference/scale, 5e-4)
        seed, direction = reference[4], reference[5]
        for jvp_run, jvp in runs.items():
            for vjp_run, vjp in runs.items():
                with self.subTest(jvp=jvp_run, vjp=vjp_run):
                    left = np.vdot(jvp[1].astype('float64'), seed.astype('float64'))
                    right = np.vdot(direction.astype('float64'), vjp[2].astype('float64'))
                    self.assertLess(abs(left-right)/abs(left), 1e-4)


class ServicePort(unittest.TestCase):
    """The service's listener: with port 0 it reports the free port it bound in the manifest's port_file; with a fixed
    port it writes nothing (the client does not wait for it, and the directory need not be writable)."""

    def test_any_free_port_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            port_file = Path(directory) / 'service.port'
            listener, port = _listen({'bind_host': '127.0.0.1', 'port': 0, 'token': 't0k', 'port_file': str(port_file)})
            with listener:
                self.assertNotEqual(port, 0)
                self.assertEqual(port_file.read_text(), f'{port} t0k\n')
                self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ['service.port'])
                socket.create_connection(('127.0.0.1', port), timeout=5).close()

    def test_a_fixed_port_writes_no_port_file(self):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            fixed = probe.getsockname()[1]
        listener, port = _listen({'bind_host': '127.0.0.1', 'port': fixed, 'token': 't0k',
                                  'port_file': '/nonexistent/directory/service.port'})
        with listener:
            self.assertEqual(port, fixed)


class PairedDerivativePaths(unittest.TestCase):
    setUp = fixtures.BatchedBackendEqualsForward.setUp
    tearDown = fixtures.BatchedBackendEqualsForward.tearDown

    def test_jvp_and_vjp_of_a_map_take_the_same_path(self):
        # the two paths agree only to float32, so an inversion's JVP-VJP pairs must not mix them: a JVP is judged by
        # the VJP's working set
        import torch.distributed as dist
        from unittest import mock
        import ffno.service.service_model as service_model
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}', rank=0, world_size=1)
        try:
            kwargs = {key: value for key, value in fixtures.CONFIG.items() if key != 'species'}
            kwargs['atoms'] = ['H']
            with mock.patch.dict(os.environ, FFNO_FSDP_DEVICE='cpu', LOCAL_RANK='0'):
                model = service_model.ServiceModel(
                    {'name': 'H', 'checkpoint_path': self.path, 'level_names': [f'H level {i}' for i in range(1, 7)],
                     'factory_kwargs': kwargs}, group=dist.group.WORLD, log=lambda _: None)
            z = self.z.numpy()
            _, jvp_need, _ = model._fits('JVP', z)
            _, vjp_need, _ = model._fits('VJP', z)
            _, predict_need, _ = model._fits('PREDICT', z)
            self.assertEqual(jvp_need, vjp_need)
            self.assertLess(predict_need, vjp_need)
            for free, path in ((vjp_need, 'stream'), (2 * vjp_need, 'resident')):
                with mock.patch.object(service_model, 'free_device_memory', lambda device, free=free: free):
                    self.assertEqual({model._fits(op, z)[0] for op in ('JVP', 'VJP')}, {path == 'resident'})
            # kept core outputs count as used: they are released only when held at other inputs, before a derivative
            # there is sized
            features = self.x.numpy()
            resident = model.resident
            hold = lambda f, zz: setattr(resident, '_linearisation', {'features': f.copy(), 'z': zz.copy(),
                                                                         'spacing': (48e3, 48e3), 'cores': [{}]})
            hold(features, z)
            resident.release_linearisation_unless(features.copy(), z.copy())
            self.assertIsNotNone(resident._linearisation)
            moved = features.copy(); moved[0, 0, 0, 0] += 1
            resident.release_linearisation_unless(moved, z)
            self.assertIsNone(resident._linearisation)
            with mock.patch.object(service_model, 'free_device_memory', lambda device: 2 * vjp_need):
                for op, f, released in (('PREDICT', moved, False), ('JVP', features, False), ('VJP', moved, True)):
                    hold(features, z)
                    model._derivative_path = None
                    model._run(op, f, z, lambda: 'resident', lambda: 'stream')
                    self.assertEqual(resident._linearisation is None, released, op)
            resident.forget_linearisation()
            # and the path of a linearisation is kept while the free memory changes: decided by its first derivative,
            # kept for later ones at the same inputs, decided afresh at new inputs; forward passes keep nothing
            model._derivative_path = None
            run = lambda op, f, zz: model._run(op, f, zz, lambda: 'resident', lambda: 'stream')
            paths = []
            for free, op, f, zz in ((2 * vjp_need, 'JVP', features, z), (vjp_need, 'VJP', features, z),
                                    (0, 'PREDICT', features, z), (vjp_need, 'JVP', features, z),
                                    (vjp_need, 'VJP', features.copy(), z.copy()), (2 * vjp_need, 'JVP', features, z)):
                with mock.patch.object(service_model, 'free_device_memory', lambda device, free=free: free):
                    paths.append(run(op, f, zz))
            self.assertEqual(paths, ['resident', 'resident', 'stream', 'resident', 'stream', 'resident'])
        finally:
            dist.destroy_process_group()


class OneRankTransfers(unittest.TestCase):
    def test_requests_and_replies_stay_on_the_host(self):
        import torch.distributed as dist
        from ffno.service.fsdp_service import gather_h, scatter_h
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}', rank=0, world_size=1)
        try:
            device = torch.device('cuda', 0) if torch.cuda.is_available() else torch.device('cpu')
            before = torch.cuda.memory_allocated(device) if device.type == 'cuda' else 0
            value = np.asfortranarray(np.random.default_rng(0).standard_normal((6, 5, 4, 3)).astype(np.float32))
            local = scatter_h(value, value.shape, 2, device)
            self.assertEqual(local.device.type, 'cpu')
            self.assertTrue(local.is_contiguous())
            np.testing.assert_array_equal(local.numpy(), value)
            whole = gather_h(local.numpy(), value.shape, 2, device)
            self.assertTrue(whole.flags.f_contiguous)
            np.testing.assert_array_equal(whole, value)
            if device.type == 'cuda':
                self.assertEqual(torch.cuda.memory_allocated(device), before)
        finally:
            dist.destroy_process_group()


if __name__ == '__main__':
    unittest.main()
