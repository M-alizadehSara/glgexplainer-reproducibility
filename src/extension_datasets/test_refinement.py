import unittest
import torch
import numpy as np
from .checkpoint_audit import frozen_rules, evaluate, gat
from .corrected_training import CompleteGroupedSampler
from .coverage_audit import normalized

class Tests(unittest.TestCase):
    def test_groups_include_singleton(self):
        groups=[0,0,1,2,3,4]; sampler=CompleteGroupedSampler(groups,2,42,False)
        batches=list(sampler);self.assertEqual(len(batches),3);self.assertEqual(batches[-1],[5]);self.assertEqual(sorted(sum(batches,[])),list(range(len(groups))))
    def test_seed_and_group_integrity(self):
        g=[i for i in range(50) for _ in range(i%3+1)]
        a=list(CompleteGroupedSampler(g,4,42,True));b=list(CompleteGroupedSampler(g,4,42,True));c=list(CompleteGroupedSampler(g,4,43,True));self.assertEqual(a,b);self.assertNotEqual(a,c)
        self.assertEqual(sorted(sum(a,[])),list(range(len(g))))
        for batch in a:
            for group in set(g[j] for j in batch): self.assertEqual(sum(g[j]==group for j in batch),g.count(group))
    def test_normalized(self): self.assertEqual(normalized([9,9,2,7,7]),[0,0,1,2,2])
    def test_truth_table(self):
        s={'prototype_vectors':torch.zeros(2,10),'len_model.0.weight':torch.zeros(2,10,2),'len_model.0.bias':torch.zeros(2,1,10),'len_model.2.weight':torch.zeros(5,10),'len_model.2.bias':torch.zeros(5),'len_model.4.weight':torch.zeros(1,5),'len_model.4.bias':torch.ones(1)}
        rules,lut=frozen_rules(s);self.assertEqual(rules,['True','True']);self.assertEqual(len(lut),4)
        r,_=evaluate(s,'Mutagenicity',[],[],[],[],None,434);self.assertEqual(r['coverage_adjusted_fidelity'],0);self.assertIsNone(r['conditional_len_fidelity'])
    def test_gat_self_loop(self):
        s={'att':torch.ones(1,1,1),'bias':torch.zeros(1),'lin_l.weight':torch.ones(1,1),'lin_l.bias':torch.zeros(1),'lin_r.weight':torch.ones(1,1),'lin_r.bias':torch.zeros(1)}
        x=torch.tensor([[2.],[4.]]);edge=torch.tensor([],dtype=torch.long);torch.testing.assert_close(gat(x,edge,edge,s,''),x)
if __name__=='__main__':unittest.main()
