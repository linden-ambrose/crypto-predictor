import json
from pathlib import Path
import subprocess
import sys
import tempfile
import os
import signal
import time
import unittest
from crypto_predictor.systems import gpu_lock, gpu_lock_path, write_run


class SystemsGates(unittest.TestCase):
    def _locked_child(self):
        child_code = "import os,time; print(os.getpid(), flush=True); time.sleep(30)"
        parent_code = ("from crypto_predictor.systems import gpu_lock,run_locked_command; import sys;\n"
                       f"with gpu_lock() as h: sys.exit(run_locked_command([sys.executable, '-c', {child_code!r}], h))")
        parent = subprocess.Popen([sys.executable, '-c', parent_code], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True)
        return parent, int(parent.stdout.readline())

    def test_killed_parent_child_preserves_lock(self):
        parent, child_pid = self._locked_child()
        try:
            parent.kill()
            parent.wait(timeout=5)
            with self.assertRaises(BlockingIOError):
                with gpu_lock(blocking=False):
                    pass
        finally:
            os.kill(child_pid, signal.SIGKILL)
            parent.communicate(timeout=5)
        for attempt in range(50):
            try:
                with gpu_lock(blocking=False):
                    break
            except BlockingIOError:
                time.sleep(.02)
        else:
            self.fail('child exit did not release inherited lock')

    def test_termination_cleans_child_before_releasing_lock(self):
        parent, child_pid = self._locked_child()
        try:
            parent.terminate()
            parent.communicate(timeout=8)
            self.assertEqual(parent.returncode, 128 + signal.SIGTERM)
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)
            with gpu_lock(blocking=False):
                pass
        finally:
            if parent.poll() is None:
                parent.kill()
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def test_common_path_and_cross_process_exclusion(self):
        root = gpu_lock_path().parent
        self.assertEqual(gpu_lock_path(root), gpu_lock_path(Path.cwd()))
        code = "from crypto_predictor.systems import gpu_lock;\nwith gpu_lock(blocking=False): print('admitted')"
        with gpu_lock():
            result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('BlockingIOError', result.stderr)
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('admitted', result.stdout)

    def test_logger_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'record'
            write_run(path, {'seed': 7}, {'score': 1.2}, [{'center': .1}], {'failures': []})
            manifest = json.loads((path / 'manifest.json').read_text())
            self.assertEqual(manifest['metrics']['score'], 1.2)
            self.assertIn('git_commit', manifest['environment'])
            self.assertEqual(json.loads((path / 'predictions.jsonl').read_text()), {'center': .1})
            with self.assertRaises(FileExistsError):
                write_run(path, {}, {}, [], {})
