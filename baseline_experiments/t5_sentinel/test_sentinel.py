import unittest
import torch
from transformers import T5Config,T5ForConditionalGeneration
from .run import accumulation_groups, sentinel_ids


class SentinelTests(unittest.TestCase):
    def test_accumulation_preserves_tail_and_all_samples(self):
        groups=list(accumulation_groups(list(range(19)),4,8))
        self.assertEqual([sum(map(len,g)) for g in groups],[8,8,3])
        self.assertEqual([i for g in groups for b in g for i in b],list(range(19)))
        with self.assertRaises(ValueError):list(accumulation_groups([1],4,7))

    def test_weighted_microbatch_gradients_match_full_batch(self):
        torch.manual_seed(2026)
        model=torch.nn.Linear(3,2);x=torch.randn(7,3);y=torch.tensor([0,1,0,1,1,0,0])
        torch.nn.functional.cross_entropy(model(x),y).backward()
        expected=model.weight.grad.clone();model.zero_grad()
        for indices in ([0,1,2],[3,4,5],[6]):
            loss=torch.nn.functional.cross_entropy(model(x[indices]),y[indices])
            (loss*len(indices)/7).backward()
        torch.testing.assert_close(model.weight.grad,expected)

    def test_first_decoder_step_matches_official_generate(self):
        torch.manual_seed(1)
        model=T5ForConditionalGeneration(T5Config(vocab_size=120,d_model=16,d_ff=32,
              num_layers=1,num_decoder_layers=1,num_heads=2,decoder_start_token_id=0,pad_token_id=0,eos_token_id=1)).eval()
        inputs=torch.tensor([[4,5,1,0],[7,8,9,1]]);mask=(inputs!=0).long()
        with torch.inference_mode():
            logits=model(input_ids=inputs,attention_mask=mask,decoder_input_ids=torch.zeros(2,1,dtype=torch.long)).logits[:,0]
            generated=model.generate(input_ids=inputs,attention_mask=mask,max_new_tokens=1,output_scores=True,return_dict_in_generate=True)
        torch.testing.assert_close(logits,generated.scores[0])


if __name__=='__main__':unittest.main()
