"""Run: python -m unittest discover -s src -p 'test_*.py'"""
import unittest
import numpy as np
import networkx as nx
import torch
from experiment import Model, motif, pack
class Tests(unittest.TestCase):
    def test_motifs(self):
        self.assertEqual(motif(nx.house_graph()),0)
        self.assertEqual(motif(nx.grid_2d_graph(3,3)),1)
        self.assertEqual(motif(nx.wheel_graph(6)),2)
    def test_permutation_invariance(self):
        m=Model().eval(); a=nx.to_numpy_array(nx.house_graph(),dtype=np.float32); p=[2,1,0,4,3]; d={'graphs':[a,a[np.ix_(p,p)]],'group':np.array([0,1]),'y':np.array([0,0])}
        with torch.no_grad():
            e=m.embed(*pack(d)[:2]); torch.testing.assert_close(e[0],e[1])
    def test_binary_concepts(self):
        m=Model().eval(); a=nx.to_numpy_array(nx.house_graph(),dtype=np.float32); d={'graphs':[a,a],'group':np.array([0,0]),'y':np.array([0])}
        with torch.no_grad():
            _,c,_,_=m(*pack(d)); self.assertEqual(c.shape,(1,6)); self.assertTrue(torch.all((c==0)|(c==1)))
if __name__=='__main__':unittest.main()
