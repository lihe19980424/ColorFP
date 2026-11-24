from provenance.paths import resolve_config
import unittest
import torch
from utils.transformers_config import TransformersConfig
from watermark.colorfp import ColorFP,ColorFPConfig
from watermark.colorfp_prefix import ColorFPPrefix,ColorFPPrefixConfig,ColorFPFlexible,ColorFPFlexibleConfig
from .codebooks import codebooks,distance


class ToyTokenizer:
    all_special_ids=[0,1]
    init_kwargs={}
    def get_vocab(self):return {str(i):i for i in range(257)}
    def __len__(self):return 257


class VariantTests(unittest.TestCase):
    def setUp(self):self.tc=TransformersConfig(None,ToyTokenizer(),vocab_size=257,device='cpu')

    def config(self,cls,fp='10000000'):
        return cls(transformers_config=self.tc,num_bits=8,effective_bits=fp.count('1'),fingerprint=fp,
              fingerprint_registry={'a':fp},num_models=1,min_tokens=2)

    def test_legacy_fixed_equivalence_at_half_weight(self):
        fp='11110000'
        old=ColorFP(ColorFPConfig(transformers_config=self.tc,num_bits=8,fingerprint=fp,
                      fingerprint_registry={'a':fp},num_models=1,min_tokens=2))
        new=ColorFPFlexible(self.config(ColorFPFlexibleConfig,fp))
        torch.testing.assert_close(old.utils.token_to_color,new.utils.token_to_color)
        torch.testing.assert_close(old.utils.bias,new.utils.bias)
        self.assertEqual(old.detect_watermark_tokens(torch.arange(2,80)),new.detect_watermark_tokens(torch.arange(2,80)))

    def test_prefix_generation_and_detection_agree(self):
        w=ColorFPPrefix(self.config(ColorFPPrefixConfig))
        ids=torch.tensor([3,8,20,40,80,160])
        expected=[]
        for i in range(1,len(ids)):
            mapping=w.utils.partition([int(ids[i-1])]);expected.append(int(mapping[int(ids[i])]))
            logits=w.logits_processor(ids[:i][None],torch.zeros(1,257))[0]
            self.assertEqual(float(logits[ids[i]]),2. if expected[-1]==1 else 0.)
        stats,flags=w.utils.score_sequence(ids)
        self.assertEqual(flags,[-1]+expected)
        self.assertEqual(stats['num_tokens'],len(ids)-1)
        self.assertEqual(sum(stats['color_counts'])+stats['background_count'],len(ids)-1)
        self.assertEqual(w.detect_watermark_tokens(torch.tensor([],dtype=torch.long))['status'],'insufficient_evidence')

    def test_partition_depends_on_past_but_not_identity(self):
        a=ColorFPPrefix(self.config(ColorFPPrefixConfig,'10000000'))
        b=ColorFPPrefix(self.config(ColorFPPrefixConfig,'00000001'))
        torch.testing.assert_close(a.utils.partition([7]),b.utils.partition([7]))
        self.assertFalse(torch.equal(a.utils.partition([7]),a.utils.partition([8])))
        # Odd vocab size: actual gamma is retained instead of a rounded 1/(2k).
        mapping=a.utils.partition([7]);valid=mapping[mapping>=0]
        self.assertEqual(torch.bincount(valid,minlength=9).tolist(),a.utils.color_sizes)

    def test_constant_weight_validation_and_complements(self):
        codes=codebooks(8,['a','b','c','d','e'])
        for h,book in codes.items():
            self.assertEqual(len(set(book.values())),5)
            self.assertTrue(all(fp.count('1')==int(h) for fp in book.values()))
        for h in [1,2,3]:
            for m in codes[str(h)]:self.assertEqual(codes[str(8-h)][m],''.join('0' if b=='1' else '1' for b in codes[str(h)][m]))
        for h in range(1,8):self.config(ColorFPPrefixConfig,'1'*h+'0'*(8-h))
        with self.assertRaises(ValueError):ColorFPPrefixConfig(transformers_config=self.tc,num_bits=8,effective_bits=2,
                          fingerprint='10000000',fingerprint_registry={},num_models=0)

    def test_ppl_masks_left_padding_and_prompt(self):
        from transformers import GPT2Config,GPT2LMHeadModel
        from .run import score_source_ppl
        torch.manual_seed(17)
        model=GPT2LMHeadModel(GPT2Config(vocab_size=20,n_positions=16,n_embd=16,n_layer=1,n_head=2)).eval()
        output=torch.tensor([[0,2,3,4,5,6],[7,8,9,10,11,0]])
        prompt_mask=torch.tensor([[0,1,1],[1,1,1]])
        got=score_source_ppl(model,output,prompt_mask,3,[3,2])
        for i,(prompt,suffix) in enumerate([([2,3],[4,5,6]),([7,8,9],[10,11])]):
            x=torch.tensor([prompt+suffix])
            with torch.no_grad():logits=model(x).logits[0,len(prompt)-1:-1].float()
            expected=torch.nn.functional.cross_entropy(logits,torch.tensor(suffix),reduction='sum').item()
            self.assertAlmostEqual(got[i]['nll_sum'],expected,places=5)
            self.assertEqual(got[i]['scored_tokens'],len(suffix))

    def test_factory_registration(self):
        from watermark.auto_watermark import AutoWatermark
        from watermark.auto_config import AutoConfig
        cfg=resolve_config(AutoConfig.load('ColorFPPrefix',self.tc))
        self.assertIsInstance(AutoWatermark.load('ColorFPPrefix',cfg),ColorFPPrefix)

if __name__=='__main__':unittest.main()
