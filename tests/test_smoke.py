import json
from pathlib import Path
import tempfile
import unittest
from crypto_predictor.smoke import run
from verify_metrics import verify


class IntegrationGates(unittest.TestCase):
    def test_bounded_end_to_end_and_record_contracts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'smoke'
            run(path, steps=2)
            self.assertTrue((path / 'checkpoint.pt').is_file())
            manifest = json.loads((path / 'record' / 'manifest.json').read_text())
            self.assertFalse(manifest['metadata']['final_holdout_evaluated'])
            self.assertEqual(manifest['config']['steps'], 2)
            self.assertTrue(all(manifest['metadata']['splits']['counts'].values()))
            verify(path / 'record')
