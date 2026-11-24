from provenance.paths import resolve_config
import math
import tempfile
import unittest
from pathlib import Path
from .scores import black_scores, choose, white_scores, words
from .run import conditional_ll, samples


class ScoreTests(unittest.TestCase):
    def test_paper_sets_and_repeated_ngrams(self):
        result = black_scores('a a a a a b', ['a a a a'])
        self.assertAlmostEqual(result['bscore'], math.log(4)/2)
        self.assertAlmostEqual(result['bscore_multiset'], math.log(4)/3)

    def test_empty_generations_stay_in_denominator(self):
        one = black_scores('a b c d', ['a b c d'])['bscore']
        self.assertAlmostEqual(black_scores('a b c d', ['a b c d',''])['bscore'],one/2)
        self.assertEqual(black_scores('', [''])['bscore'],0)
        self.assertIsNone(black_scores('text', [])['bscore'])

    def test_white_direction_and_no_oracle(self):
        score = white_scores(-1,[-2,-4],-10,[-20,-40])
        self.assertEqual(score,{'wscore':2,'wscore_sum':20})
        self.assertEqual(choose([-1,2],['a','b']),'b')
        self.assertEqual(choose([0,0],['a','b']),'a')
        self.assertEqual(choose([None,2],['a','b']),'insufficient_evidence')

    def test_official_tokenizer(self):
        self.assertEqual(words('Running, RUNS! 123.'), ['run','run','123'])

    def test_conditional_ll_matches_full_causal_forward(self):
        import torch
        import torch.nn.functional as F
        from transformers import GPT2Config, GPT2LMHeadModel
        torch.manual_seed(7)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=13,n_positions=32,n_embd=16,
                         n_layer=1,n_head=2,attn_pdrop=0,resid_pdrop=0,embd_pdrop=0)).eval()
        prefix = [1,2,3]
        suffixes = [[4,5,6],[7,8]]
        means, sums, counts = conditional_ll(model,prefix,suffixes,32,2)
        self.assertEqual(counts,[3,2])
        for i,suffix in enumerate(suffixes):
            x = torch.tensor([prefix+suffix])
            with torch.no_grad():
                logits = model(x).logits[0,len(prefix)-1:-1].float()
                expected = -F.cross_entropy(logits,torch.tensor(suffix),reduction='sum').item()
            self.assertAlmostEqual(sums[i],expected,places=5)
            self.assertAlmostEqual(means[i],expected/len(suffix),places=5)
        # Long target: every token retained; short windows never exceed context.
        long = [i%13 for i in range(45)]
        means,sums,counts = conditional_ll(model,prefix,[long],16,2)
        self.assertEqual(counts,[45])
        self.assertTrue(math.isfinite(means[0]))

    def test_real_dataset_no_human_or_closed_models(self):
        from provenance.paths import resource_root
        if not (resource_root("data")/"POGER/data/multiclass/test.jsonl").exists():
            self.skipTest("Requires official POGER data")
        import json
        cfg = resolve_config(json.loads(Path(__file__).with_name('protocol.json').read_text()))
        records = samples(cfg)
        self.assertEqual(len(records),660)
        self.assertEqual(set(r['label'] for r in records),set(cfg['models']))
        self.assertTrue(all(r['prefix']+r['suffix']==r['text'] for r in records))


if __name__=='__main__':
    unittest.main()
