from provenance.paths import resolve_config
import json
from pathlib import Path
import unittest
import torch
from colorfp_experiments.run import load_tokenizer
from . import adapter


@unittest.skipUnless((adapter.FIXED/"manifest.json").exists(), "Requires archived generated runs")
class PrefixProtocolTests(unittest.TestCase):
    def test_full_groups_and_codebooks(self):
        original=json.loads((adapter.FIXED/'manifest.json').read_text())
        for variant in ['prefix_onebit','prefix_half']:
            root=adapter.HERE/f'runs/{variant}_seed2026'
            manifest=json.loads((root/'manifest.json').read_text());cfg=resolve_config(manifest['config'])
            self.assertEqual(manifest['groups_sha256'],original['groups_sha256'])
            self.assertEqual(manifest['split_counts']['val']['groups'],265)
            self.assertEqual(manifest['split_counts']['test']['groups'],132)
            for setting,book in cfg['fingerprints'].items():
                self.assertEqual(len(set(book.values())),int(setting))
                self.assertTrue(all(len(fp)==int(setting) and fp.count('1')==cfg['effective_bits'][setting] for fp in book.values()))
                if variant=='prefix_half':self.assertEqual(book,original['config']['fingerprints'][setting])

    def test_same_partition_for_control_and_onebit(self):
        a=json.loads((adapter.HERE/'configs/prefix_onebit.json').read_text())
        b=json.loads((adapter.HERE/'configs/prefix_half.json').read_text())
        tokenizer=load_tokenizer(a['models']['gpt2-xl'])
        for setting in ['3','5']:
            w1=adapter.make_watermark(a,setting,'gpt2-xl',tokenizer)
            wh=adapter.make_watermark(b,setting,'gpt2-xl',tokenizer)
            self.assertEqual(w1.utils.partition_id,wh.utils.partition_id)
            torch.testing.assert_close(w1.utils.partition([123]),wh.utils.partition([123]))
            self.assertNotEqual(w1.config.fingerprint,wh.config.fingerprint)

if __name__=='__main__':unittest.main()
