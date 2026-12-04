import unittest
import numpy as np
from krykry.micro_portfolio import select,simulate

class PortfolioTests(unittest.TestCase):
    def test_causal_choice_and_quorum(self):
        u=np.array([[3,7],[3,3],[1,0]],dtype=np.uint16)
        d=np.array([[0,0],[0,7],[0,0]],dtype=np.uint16)
        l=np.ones_like(u,dtype=bool)
        np.testing.assert_equal(select(u,d,l,quorum=2),[1,0,-1])
        np.testing.assert_equal(select(u,d,l,required=4),[1,-1,-1])
        np.testing.assert_equal(select(u,d,l,quorum=2,majority=True),[1,0,-1])
    def test_nonoverlap_cost_and_boundary(self):
        choose=np.zeros(20,dtype=int);g=np.full((20,1),100.)
        r=simulate(choose,g,1,3,20,25,0,20)
        self.assertEqual(r["trades"],3)
        self.assertAlmostEqual(r["ending_cad"],50.6)
        self.assertAlmostEqual(r["estimated_cost_cad"],.15)
    def test_missing_not_skipped(self):
        choice=np.zeros(20,dtype=int);g=np.zeros((20,1));g[0,0]=np.nan
        r=simulate(choice,g,1,3,9,25,0,20)
        self.assertEqual(r["status"],"unresolved_fill")
        self.assertEqual(r["trades"],0)
    def test_short_and_cap(self):
        choice=np.zeros(8,dtype=int);g=np.full((8,1),-100.)
        r=simulate(choice,g,-1,3,100,50,0,8)
        self.assertEqual(r["trades"],1)
        self.assertAlmostEqual(r["ending_cad"],50.)
