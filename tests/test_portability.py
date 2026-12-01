"""Regression checks for relocation, external resource configuration and archives."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from provenance import paths
from provenance.archive import ensure_writable_run, validate_code_identity


class PortabilityTests(unittest.TestCase):
    def test_environment_overrides_local_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'paths.local.json').write_text(json.dumps({'data': '/local/data', 'models': '/local/models'}))
            with patch.object(paths, 'ROOT', root), patch.dict(os.environ, {
                'MODEL_PROVENANCE_DATA_ROOT': '/external/data',
                'MODEL_PROVENANCE_MODEL_ROOT': '/external/models',
            }):
                self.assertEqual(paths.resource_path('${DATA_ROOT}/POGER'), '/external/data/POGER')
                self.assertEqual(paths.resource_path('${MODEL_ROOT}/gpt2-xl'), '/external/models/gpt2-xl')
                self.assertEqual(paths.resource_path('config/ColorFP.json'), str(root/'config/ColorFP.json'))

    def test_configuration_resolution_preserves_original_and_roundtrips(self):
        cfg = {'dataset_dir': '${DATA_ROOT}/POGER/data/multiclass',
               'models': {'gpt2': {'path': '${MODEL_ROOT}/gpt2-xl', 'repo': 'openai-community/gpt2-xl'}}}
        before = copy.deepcopy(cfg)
        resolved = paths.resolve_config(cfg)
        self.assertEqual(cfg, before)
        self.assertEqual(paths.portable_config(resolved), cfg)
        self.assertEqual(resolved['models']['gpt2']['repo'], cfg['models']['gpt2']['repo'])

    def test_legacy_metadata_uses_current_resource_roots(self):
        legacy = '/home/' + 'lihe'
        with patch.dict(os.environ, {'MODEL_PROVENANCE_DATA_ROOT': '/new/data'}):
            self.assertEqual(paths.resource_path(legacy+'/dataset/POGER'), '/new/data/POGER')
        self.assertEqual(paths.resource_path(legacy+'/MarkLLM/watermark/paper/samplepaper.tex'),
                         str(paths.ROOT/'paper/samplepaper.tex'))
        self.assertEqual(paths.resource_path(legacy+'/MarkLLM/Model_Provenance/config/ColorFP.json'),
                         str(paths.ROOT/'config/ColorFP.json'))
        self.assertEqual(paths.resource_path(legacy+'/Model_Provenance/config/ColorFP.json'),
                         str(paths.ROOT/'config/ColorFP.json'))
        self.assertEqual(paths.resource_path('${REPO_ROOT}/config/ColorFP.json'),
                         str(paths.ROOT/'config/ColorFP.json'))

    def test_unknown_source_change_cannot_read_an_unregistered_run(self):
        with tempfile.TemporaryDirectory(dir=paths.ROOT) as temporary:
            manifest = Path(temporary)/'manifest.json'
            manifest.write_text('{}')
            with self.assertRaises(ValueError):
                validate_code_identity({'run.py': 'old'}, {'run.py': 'changed'}, manifest)

    def test_archived_run_cannot_receive_new_generation(self):
        root = paths.ROOT/'colorfp_experiments/runs/poger_prefix50_seed2026'
        with self.assertRaises(ValueError):
            ensure_writable_run(root)
        with tempfile.TemporaryDirectory() as temporary:
            ensure_writable_run(temporary)


if __name__ == '__main__':
    unittest.main()
