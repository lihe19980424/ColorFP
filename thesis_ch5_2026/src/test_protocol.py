"""Regressions for authentic input grouping, common coding and edit budgets."""
import json
from pathlib import Path
import unittest
from collections import UserDict
from types import SimpleNamespace
import math
import torch

from .common import HERE,protocol,load_jsonl
from .data import canonical_question
from .generation import trim_generated,tasks
from .attacks import delete,insert
from .evaluate import bootstrap,domain_transfer
from .modelio import prompt_ids


class ThesisProtocolTests(unittest.TestCase):
    def test_dna_fixed_scores_use_the_resampling_distribution(self):
        from .dna_gpt import logprob
        class UniformModel:
            device=torch.device('cpu')
            def __call__(self,input_ids,**kwargs):
                return SimpleNamespace(logits=torch.zeros(*input_ids.shape,4))
        def bias(ids,scores):
            values=scores.clone();values[:,2]+=2.;return values
        mean,total,count=logprob(UniformModel(),[0,1],[2,2],[bias])
        expected=2.-math.log(math.exp(2.)+3.)
        self.assertAlmostEqual(mean,expected,places=6)
        self.assertAlmostEqual(total,2*expected,places=6)
        self.assertEqual(count,2)

    def test_poger_five_channel_head_and_character_alignment(self):
        from .poger_local import span_nll
        from baseline_experiments.poger.model import Model
        raw={'word_spans':[[0,2],[2,3],[3,5]],'word_nll':[1.,2.,3.]}
        aligned=span_nll(raw,[(0,5),(1,4),(0,0)])
        self.assertEqual(aligned[:2],[2.,2.]);self.assertTrue(math.isnan(aligned[2]))
        head=Model(5,3,k=10).eval()
        with torch.inference_mode():
            output=head(torch.zeros(2,10,5),torch.zeros(2,10,768),torch.arange(10).expand(2,-1))
        self.assertEqual(output.shape,(2,3));self.assertTrue(torch.isfinite(output).all())

    def test_ood_has_target_domain_id_reference_and_source_only_threshold(self):
        book={'a':'10','b':'01'};validation=[]
        for domain in ['QA','Writing']:
            for label in book:
                vector=[2.,0.] if domain=='QA' else [5.,2.]
                if label=='b':vector=vector[::-1]
                validation.append({'sample_id':domain+label,'group_id':domain,'source':domain,
                    'domain':domain,'model_id':label,'scores':{name:{'sufficient_evidence':True,
                        'z_scores':vector if name==label else [0.,0.]} for name in book}})
        result,_=domain_transfer(validation,validation,book,[1.,3.,6.])
        self.assertEqual(result['QA2W']['threshold'],1.)
        self.assertEqual(result['QA2W']['target_id_threshold'],3.)
        self.assertEqual(result['QA2W']['target_matched_id']['macro_f1'],1.)
        self.assertEqual(result['QA2W']['target_test']['macro_f1'],0.)
        self.assertEqual(result['QA2W']['relative_f1_change_percent'],-100.)

    def test_chat_template_mapping_and_full_input_budget(self):
        class Template:
            def apply_chat_template(self,messages,**kwargs):
                self.content=messages[0]['content']
                return UserDict(input_ids=[1,2,3],attention_mask=[1,1,1])
        tokenizer=Template();cfg={'instruction':'English.','max_prompt_tokens':3}
        self.assertEqual(prompt_ids(tokenizer,{'prompt':'A real question?'},cfg),[1,2,3])
        self.assertEqual(tokenizer.content,'English.\n\nA real question?')
        cfg['max_prompt_tokens']=2
        with self.assertRaises(ValueError):prompt_ids(tokenizer,{'prompt':'A real question?'},cfg)

    def test_authentic_inputs_and_disjoint_groups(self):
        cfg=protocol();keys=set()
        for split,count in cfg['source_group_counts'].items():
            rows=load_jsonl(HERE/'data/groups'/(split+'.jsonl'))
            self.assertEqual(len(rows),4*count)
            for row in rows:
                self.assertNotIn(row['group_key'],keys);keys.add(row['group_key'])
                self.assertIn(row['original_input'],row['prompt'])
                self.assertTrue(row['human_reference'].strip())
                if row['source']=='XSum':self.assertEqual(row['native_split'],split)
        audit=json.loads((HERE/'data/manifest.json').read_text())
        self.assertFalse(audit['human_prefix_used'])

    def test_fixed_width_is_shared_by_three_and_five_classes(self):
        cfg=protocol();books=json.loads((HERE/'data/manifest.json').read_text())['codebooks']
        self.assertTrue(set(cfg['settings']['3'])<set(cfg['settings']['5']))
        for weight,book in books.items():
            self.assertEqual(len(set(book.values())),5)
            self.assertTrue(all(len(code)==8 and code.count('1')==int(weight) for code in book.values()))

    def test_question_boilerplate_does_not_create_independent_groups(self):
        self.assertEqual(canonical_question('ELI5: Why is the sky blue?'),canonical_question('Why is the sky blue?'))
        self.assertEqual(canonical_question('Why? Give reasons for your answer.'),canonical_question('Why?'))

    def test_all_validation_and_test_seeds_have_plain_controls(self):
        cfg=protocol();planned=list(tasks(cfg,False))
        for seed in cfg['generation_seeds']:
            for split in ['val','test']:
                for variant in ['plain','fixed','prefix']:self.assertIn((variant,4,seed,split),planned)
        self.assertNotIn(('prefix',4,2026,'train'),planned)

    def test_deletion_and_insertion_use_original_word_budget(self):
        text='One two three four five six seven eight nine ten.'
        output,audit=delete(text,.3)
        self.assertEqual(audit['edited_words'],3);self.assertEqual(len(output.split()),7)
        donors=[{'domain':'QA','group_id':'independent_train','human_reference':'A B C D E F G H I J K L'}]
        output,audit=insert(text,.3,donors,'QA')
        self.assertEqual(audit['edited_words'],3);self.assertEqual(len(output.split()),13)
        self.assertEqual(delete(text,.3)[0],delete(text,.3)[0])

    def test_stopping_retains_only_first_eos(self):
        self.assertEqual(trim_generated([3,4,2,2,2],{2}),[3,4,2])
        self.assertEqual(trim_generated([3,4],{2}),[3,4])

    def test_bootstrap_counts_abstentions_as_false_negatives(self):
        rows=[{'group_id':'g','model_id':truth,'prediction':pred} for truth,pred in [('a','a'),('a','__unattributed__'),('b','b'),('b','a')]]
        interval=bootstrap([rows,rows],['a','b'],20)['macro_f1_mean_ci95']
        self.assertAlmostEqual(interval[0],7/12);self.assertAlmostEqual(interval[1],7/12)


if __name__=='__main__':unittest.main()
