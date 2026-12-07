"""Exercise automatic/full/stream service dispatch through the actual socket protocol."""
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


class AdaptiveService(unittest.TestCase):
    setUp = fixtures.BatchedBackendEqualsForward.setUp
    tearDown = fixtures.BatchedBackendEqualsForward.tearDown

    def service(self, mode):
        root = Path(__file__).resolve().parents[1]
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        manifest = Path(self.directory.name) / f'{mode}.toml'
        kwargs = {key: value for key, value in fixtures.CONFIG.items() if key != 'species'}
        kwargs['atoms'] = ['H']
        manifest.write_text('[service]\nbind_host="127.0.0.1"\nport='+str(port)+'\ntoken="adaptive-test"\n'
            '[[models]]\nname="H"\ncheckpoint_path='+json.dumps(self.path)+'\n'
            '[models.factory_kwargs]\n'+'\n'.join(key+'='+json.dumps(value) for key,value in kwargs.items())+'\n')
        env = {key: value for key,value in os.environ.items() if not key.startswith('FFNO_BATCHED_')}
        env.update(FFNO_FSDP_PYTHON=sys.executable, FFNO_BATCHED_DEVICES='cpu',
                   FFNO_BATCHED_MODE=mode, OMP_NUM_THREADS='64', OPENBLAS_NUM_THREADS='64')
        if mode == 'stream':
            env.update(FFNO_BATCHED_CHUNK_DEPTH='3', FFNO_BATCHED_CHUNK_ROWS='2')
        log = Path(self.directory.name) / f'{mode}.log'
        with log.open('w') as stream:
            process = subprocess.Popen(['bash',str(root/'FFNOInversion.jl/scripts/ffno_batched_service_local.sh'),str(manifest)],
                                       env=env,stdout=stream,stderr=subprocess.STDOUT,cwd=root)
        connection = None
        try:
            deadline = time.monotonic()+60
            while time.monotonic()<deadline:
                if process.poll() is not None:
                    self.fail(log.read_text())
                try:
                    connection=socket.create_connection(('127.0.0.1',port),timeout=1);break
                except OSError:
                    time.sleep(.05)
            self.assertIsNotNone(connection,log.read_text())
            connection.settimeout(60)
            reader = connection.makefile('rb',buffering=0)
            connection.sendall(b'HELLO adaptive-test\n')
            self.assertEqual(reader.readline().decode().strip(),'READY 2 1 1 BATCHED_AD')
            torch.manual_seed(11)
            x=torch.randn(6,12,4,3)
            x[0]=5500+100*x[0];x[1:4]*=100;x[4]=16+.1*x[4];x[5]=-7+.1*x[5]
            x=x.numpy();z=self.z[:12,:4,:3].numpy()*1e6
            direction=np.ones_like(x)*.01
            results=[]
            for operation in ('PREDICT','JVP','VJP'):
                connection.sendall(f'{operation} H 12 4 3 6 48000 48000\n'.encode())
                write_array(connection,x);write_array(connection,z)
                if operation=='JVP':write_array(connection,direction)
                if operation=='VJP':write_array(connection,1/np.maximum(results[0],1e-30))
                self.assertEqual(reader.readline().decode().strip(),f'OK {operation} 12 4 3 6')
                if operation=='VJP':
                    results.extend([read_array(connection,x.shape),read_array(connection,z.shape)])
                else:
                    results.append(read_array(connection,(12,4,3,6)))
            # the population mesh's VJP: same feature cotangent, no height cotangent
            connection.sendall(b'VJP H 12 4 3 6 48000 48000 FIXED_HEIGHTS\n')
            write_array(connection,x);write_array(connection,z);write_array(connection,1/np.maximum(results[0],1e-30))
            self.assertEqual(reader.readline().decode().strip(),'OK VJP 12 4 3 6')
            fixed_features,fixed_z=read_array(connection,x.shape),read_array(connection,z.shape)
            np.testing.assert_allclose(fixed_features,results[2],rtol=1e-4,atol=1e-4*np.abs(results[2]).max())
            self.assertTrue(np.all(fixed_z==0))
            connection.sendall(b'MEMORY\n')
            self.assertEqual(reader.readline().decode().strip(),'OK MEMORY 1')
            self.assertEqual(len(reader.readline().split()),5)
            connection.sendall(b'SHUTDOWN\n')
            self.assertEqual(reader.readline(),b'BYE\n')
            reader.close();connection.close();connection=None
            self.assertEqual(process.wait(timeout=20),0,log.read_text())
            text=log.read_text()
            self.assertIn('FFNO_SERVICE_CPU_THREADS=1',text)
            self.assertIn('path='+('full' if mode=='full' else 'stream'),text)
            return results
        finally:
            if connection is not None:connection.close()
            if process.poll() is None:
                process.terminate();process.wait(timeout=10)

    def test_protocol_modes_and_cpu_thread_defaults_preserve_outputs(self):
        reference=self.service('full')
        for mode in ('auto','stream'):
            with self.subTest(mode=mode):
                actual=self.service(mode)
                for a,b in zip(actual,reference):
                    self.assertTrue(np.isfinite(a).all())
                    difference=np.linalg.norm(a.astype('float64')-b.astype('float64'))
                    scale=max(np.linalg.norm(b.astype('float64')),1e-30)
                    self.assertLess(difference/scale,5e-4)


if __name__=='__main__':
    unittest.main()
