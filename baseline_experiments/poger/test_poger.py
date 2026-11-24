import copy
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from .data import load_data,validate_feature
from .model import Model
from .layers import MLP
from .selection import select_positions,estimated_nll

HERE=Path(__file__).resolve().parent


class POGERTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg=json.loads((HERE/'protocol.json').read_text())

    def test_error_aware_selection_and_original_order(self):
        self.assertEqual(select_positions([0.1,1.,4.,5.,2.],n=100,delta=1.2,k=2,skip_prefix=0),[2,4])
        self.assertEqual(select_positions([0.,1.,2.,3.],eligible=[1,3],skip_prefix=2,k=1),[3])
        self.assertNotEqual(select_positions([4.],skip_prefix=0,profile='paper'),select_positions([4.],skip_prefix=0,profile='public_code'))
        self.assertAlmostEqual(estimated_nll(0,100),math.log(100))
        self.assertAlmostEqual(estimated_nll(20,100),-math.log(.2))

    def test_all_features_match_and_ood_split_identity(self):
        from provenance.paths import resource_path
        if not Path(resource_path(self.cfg["feature_dir"])).exists():
            self.skipTest("Requires official POGER features")
        records,scenarios=load_data(self.cfg)
        self.assertEqual(len(records),8488)
        self.assertEqual({n:{s:len(v) for s,v in subsets.items()} for n,subsets in scenarios.items()},
             {'in_distribution':{'train':7432,'test':1056},'QA2W':{'train':4592,'test':408},'W2QA':{'train':2840,'test':648}})
        for name,subsets in scenarios.items():
            for split,ids in subsets.items():self.assertTrue(all(records[i]['split']==split for i in ids))
        feature=records[0]
        bad=copy.deepcopy(feature);bad['label_int']=7
        with self.assertRaises(ValueError):validate_feature(bad,feature,self.cfg)
        bad=copy.deepcopy(feature);bad['target_roberta_idx'][0]=512
        with self.assertRaises(ValueError):validate_feature(bad,feature,self.cfg)

    def test_matches_public_model_and_selected_context_gather(self):
        # Execute the unmodified public architecture with only its import wiring
        # redirected to local MLP. CPU test substitutes the hardcoded cuda move.
        source=(HERE/'upstream/POGER/model/poger.py').read_text().split('class Trainer(TrainerBase):')[0]
        source=source.replace('from utils.functions import MLP','').replace('from utils.trainer import Trainer as TrainerBase','')
        scope={'MLP':MLP};exec(compile(source,'upstream-poger','exec'),scope)
        torch.manual_seed(11)
        reference=scope['Model'](7,8,k=10).eval()
        adapted=Model(7,8,k=10).eval();adapted.load_state_dict(reference.state_dict())
        prob=torch.randn(2,10,7);context=torch.randn(2,40,768)
        indices=torch.tensor([[2,4,6,8,10,12,14,16,18,20],[1,3,5,7,9,11,13,15,17,19]])
        selected=context.gather(1,indices.unsqueeze(-1).expand(-1,-1,768))
        with torch.no_grad(),patch.object(torch.Tensor,'cuda',lambda x:x): expected=reference(prob,context,indices)
        with torch.no_grad(): actual=adapted(prob,selected,torch.arange(10).expand(2,-1))
        torch.testing.assert_close(expected,actual,rtol=0,atol=0)
        self.assertEqual(actual.shape,(2,8))
        adapted.train();loss=torch.nn.functional.cross_entropy(adapted(prob,selected,torch.arange(10).expand(2,-1)),torch.tensor([0,7]))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in adapted.parameters() if p.grad is not None))


if __name__=='__main__':unittest.main()
