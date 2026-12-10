import unittest
import numpy as np
import torch
from src.extension_interpretability.stability_audit import align,truth_agreement,complexity
class TestStability(unittest.TestCase):
    def test_alignment_permutation(self):
        a=np.array([0,0,1,2,2]);b=np.array([2,2,0,1,1]);m,acc=align(a,b,3)
        self.assertEqual(acc,1);np.testing.assert_array_equal(m[b],a)
    def test_alignment_not_perfect(self):
        m,acc=align(np.array([0,0,1,1]),np.array([0,1,1,1]),2);self.assertEqual(acc,.75)
    def test_truth_alignment(self):
        class A:
            def logits(self,x):return torch.stack((1-2*x[:,0],2*x[:,0]-1),1)
        class B:
            def logits(self,x):return torch.stack((1-2*x[:,1],2*x[:,1]-1),1)
        self.assertEqual(truth_agreement(A(),B(),np.array([1,0])),1)
        self.assertEqual(truth_agreement(A(),B(),np.array([0,1])),.5)
    def test_complexity(self):
        self.assertEqual(complexity('p0 | (p1 & p2) | (p3 & ~p4)'),dict(clauses=3,literals=5,multi_positive=1))
        self.assertEqual(complexity('True'),dict(clauses=1,literals=0,multi_positive=0))
        self.assertEqual(complexity('False'),dict(clauses=0,literals=0,multi_positive=0))
if __name__=='__main__':unittest.main()
