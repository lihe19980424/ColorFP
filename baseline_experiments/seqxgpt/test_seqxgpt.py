from itertools import product
import unittest
import torch
from .model import SeqXGPT,bmes_targets,decode,majority,transition_mask


class SeqXGPTTests(unittest.TestCase):
    def test_bmes_labels_preserve_entire_sequence(self):
        self.assertEqual(bmes_targets(1,2),[11])
        self.assertEqual(bmes_targets(4,2),[8,9,9,10])
        with self.assertRaises(ValueError):bmes_targets(0,0)

    def test_constrained_decode_matches_exhaustive_search(self):
        torch.manual_seed(12)
        logits=torch.randn(2,4,8);lengths=torch.tensor([4,2]);allowed=transition_mask(2)
        paths=decode(logits,lengths)
        for b,n in enumerate(lengths.tolist()):
            candidates=[p for p in product(range(8),repeat=n) if all(allowed[a,c] for a,c in zip(p,p[1:]))]
            best=max(candidates,key=lambda p:sum(float(logits[b,t,tag]) for t,tag in enumerate(p)))
            self.assertEqual(paths[b],list(best))
        changed=logits.clone();changed[1,2:]=1e4
        self.assertEqual(paths,decode(changed,lengths))

    def test_majority_counts_source_and_ties_by_first_occurrence(self):
        self.assertEqual(majority([4,5,2,6]),1)
        self.assertEqual(majority([7,3]),1)

    def test_model_shapes_masked_loss_and_gradients(self):
        torch.set_num_threads(2);torch.manual_seed(1)
        model=SeqXGPT(proxies=2,classes=8,max_length=12)
        x=torch.rand(2,12,2);lengths=torch.tensor([9,6])
        logits=model(x,lengths)
        self.assertEqual(tuple(logits.shape),(2,12,32))
        targets=torch.full((2,12),-1,dtype=torch.long)
        for b,n in enumerate(lengths.tolist()):targets[b,:n]=torch.tensor(bmes_targets(n,b))
        loss=torch.nn.functional.cross_entropy(logits.reshape(-1,32),targets.reshape(-1),ignore_index=-1)
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__=='__main__':unittest.main()
