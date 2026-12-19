"""The FFNO service through its socket protocol, started by its launcher on the CPU: one process and two torchrun ranks,
each resident, streamed and chosen automatically (FFNO_SERVICE_MODE), give the same predictions, JVPs and VJPs."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_batched_backend as fixtures
from ffno.service.fsdp_service import read_array, write_array

ROOT = Path(__file__).resolve().parents[1]


class FFNOService(unittest.TestCase):
    setUp = fixtures.BatchedBackendEqualsForward.setUp
    tearDown = fixtures.BatchedBackendEqualsForward.tearDown

    def service(self, mode, ranks=1):
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        tag = f'{mode}-{ranks}'
        manifest = Path(self.directory.name) / f'{tag}.toml'
        kwargs = {key: value for key, value in fixtures.CONFIG.items() if key != 'species'}
        kwargs['atoms'] = ['H']
        manifest.write_text('[service]\nbind_host="127.0.0.1"\nport='+str(port)+'\ntoken="service-test"\n'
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
                try:
                    connection = socket.create_connection(('127.0.0.1', port), timeout=1)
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
                    write_array(connection, 1/np.maximum(results[0], 1e-30))
                self.assertEqual(reader.readline().decode().strip(), f'OK {operation} 12 4 3 6', log.read_text())
                if operation == 'VJP':
                    results.extend([read_array(connection, x.shape), read_array(connection, z.shape)])
                else:
                    results.append(read_array(connection, (12, 4, 3, 6)))
            # the population mesh's VJP on the held inputs: the same feature cotangent, no height cotangent
            connection.sendall(b'VJP H 12 4 3 6 48000 48000 FIXED_HEIGHTS SAME_INPUTS\n')
            write_array(connection, 1/np.maximum(results[0], 1e-30))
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
            self.assertIn('path='+('stream' if mode == 'stream' else 'resident'), text)
            return results
        finally:
            if connection is not None:
                connection.close()
            if process.poll() is None:
                process.terminate(); process.wait(timeout=10)

    def test_ranks_and_modes_give_the_same_results(self):
        reference = self.service('resident')
        for mode, ranks in (('auto', 1), ('stream', 1), ('resident', 2), ('stream', 2)):
            with self.subTest(mode=mode, ranks=ranks):
                actual = self.service(mode, ranks)
                for a, b in zip(actual, reference):
                    self.assertTrue(np.isfinite(a).all())
                    difference = np.linalg.norm(a.astype('float64')-b.astype('float64'))
                    scale = max(np.linalg.norm(b.astype('float64')), 1e-30)
                    self.assertLess(difference/scale, 5e-4)


if __name__ == '__main__':
    unittest.main()
