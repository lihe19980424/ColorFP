from provenance.paths import resolve_config
import copy
import unittest
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .features import aligned_arrays, extract_features, feature_names, fit_normalizer
from .run import classification, scenario_rows
from .run import code_hashes, train
from colorfp_experiments.data import atomic_json, atomic_jsonl, fingerprint


class SnifferTests(unittest.TestCase):
    def test_known_pair_features_and_order(self):
        raw = [{"mean_nll":2., "begin_word":1, "word_nll":[100.,1.,2.,4.]},
               {"mean_nll":3., "begin_word":0, "word_nll":[200.,4.,2.,1.]}]
        actual = extract_features(raw, [2.,3.])
        np.testing.assert_allclose(actual, [2.,3.,1/3,np.sqrt(6)/7,-13/14,-1], rtol=1e-6)
        self.assertEqual(len(feature_names(['neo','llama'])), 6)

    def test_common_alignment_discards_unscored_prefix_and_partial_tail(self):
        raw = [{"mean_nll":1, "begin_word":2, "word_nll":[50,60,2,4]},
               {"mean_nll":1, "begin_word":0, "word_nll":[1,1,3,5,100]}]
        np.testing.assert_equal(aligned_arrays(raw), [[2,4],[3,5]])
        raw[0]['word_nll']=[1,2,3]
        with self.assertRaises(ValueError):aligned_arrays(raw)

    def test_constant_curves_and_ties_are_finite(self):
        raw = [{"mean_nll":1., "begin_word":0, "word_nll":[1.,1.,1.]}]*2
        np.testing.assert_equal(extract_features(raw,[1,1]),[1,1,0,0,0,0])

    def test_normalizer_only_uses_training_data(self):
        train = [[{"mean_nll":1.},{"mean_nll":3.}], [{"mean_nll":3.},{"mean_nll":5.}]]
        snapshot=copy.deepcopy(train)
        self.assertEqual(fit_normalizer(train),[2.,4.])
        self.assertEqual(train,snapshot)

    def test_ood_selects_source_train_val_and_target_test(self):
        rows=[{"sample_id":"qa","domain":"QA"},{"sample_id":"w","domain":"Writing"}]
        for split in ('train','val'):
            self.assertEqual(scenario_rows(rows,'QA2W',split),rows[:1])
            self.assertEqual(scenario_rows(rows,'W2QA',split),rows[1:])
        self.assertEqual(scenario_rows(rows,'QA2W','test'),rows[1:])
        self.assertEqual(scenario_rows(rows,'W2QA','test'),rows[:1])

    def test_macro_f1_covers_all_declared_classes(self):
        r=classification(['A','A','B'],['A','B','B'],['A','B'])
        self.assertAlmostEqual(r['macro_f1'],2/3)
        self.assertEqual(r['num_samples'],3)

    def test_training_pipeline_freezes_source_only_checkpoints(self):
        # Small fixtures exercise checkpoints and split handling, not accuracy.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            labels=['A','B']
            cfg=resolve_config({'labels':labels,'models':{'neo':{},'llama':{}},'seed':2026,
                 'dropout':0.5,'learning_rate':0.001,'epochs':2,'validation_interval':1,
                 'scenarios':['in_distribution','QA2W','W2QA']})
            all_samples={}
            for split in ('train','val','test'):
                rows=[]
                for i,(domain,label) in enumerate((('QA','A'),('QA','B'),('Writing','A'),('Writing','B'))):
                    rows.append({'sample_id':f'{split}:{i}','group_id':f'{split}:{i//2}',
                                 'source':'ELI5' if domain=='QA' else 'IELTS',
                                 'domain':domain,'label':label,'text_sha256':f'{split}:{i}'})
                all_samples[split]=rows
                atomic_jsonl(root/'samples'/f'{split}.jsonl',rows)
                for j,name in enumerate(cfg['models']):
                    atomic_jsonl(root/'raw'/name/split/'batch_00000.jsonl',[
                        {'sample_id':r['sample_id'],'text_sha256':r['text_sha256'],
                         'identity_sha256':name,'mean_nll':2.+j,'begin_word':1,
                         'word_nll':[0.,1.+j,2.,3.+int(r['label']=='A')]}
                        for r in rows])
            for name in cfg['models']:
                atomic_json(root/'model_manifests'/f'{name}.json',{'identity_sha256':name})
            atomic_json(root/'manifest.json',{'config':cfg,'code_sha256':code_hashes(),
                        'samples_sha256':{s:fingerprint(r) for s,r in all_samples.items()},'run_id':'fixture'})
            with patch('torch.cuda.is_available',return_value=False),contextlib.redirect_stdout(io.StringIO()):
                train(SimpleNamespace(run_dir=str(root)))
            for scenario,n in [('in_distribution',4),('QA2W',2),('W2QA',2)]:
                folder=root/'results'/scenario
                report=json.loads((folder/'metrics.json').read_text())
                self.assertEqual(report['test']['num_samples'],n)
                self.assertTrue((folder/'classifier.pt').is_file())
            normal=json.loads((root/'results/QA2W/normalizer.json').read_text())
            self.assertEqual(normal['training_sample_ids'],['train:0','train:1'])
            selected=json.loads((root/'results/W2QA/selection.json').read_text())
            self.assertEqual(selected['validation_sample_ids'],['val:2','val:3'])


if __name__ == '__main__':unittest.main()
