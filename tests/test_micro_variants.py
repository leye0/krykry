import unittest
import numpy as np
from krykry.micro_variants import memory_masks,execution_labels,transform,simulate,select

class VariantTests(unittest.TestCase):
    def test_recent_conflict_and_missing(self):
        v=np.zeros((8,8));v[0]=[0,1,0,-1,0,np.nan,1,0]
        up,dn,avail=memory_masks(v,3)
        np.testing.assert_equal(up&1,[0,0,1,0,0,0,0,0])
        np.testing.assert_equal(dn&1,[0,0,0,0,1,0,0,0])
        self.assertEqual(int(avail[5]&1),0)
    def test_cancel_and_delayed_exit(self):
        x=np.ones((20,9));x[:,3]=np.arange(20)+10
        x[2,5]=0;x[5,5]=0
        g,c,d=execution_labels(x,2,20,0)
        self.assertEqual(c[0],1)
        self.assertEqual(c[1],2);self.assertEqual(d[1],1)
        self.assertAlmostEqual(g[1],10000*(16/13-1),places=3)
        self.assertTrue(np.isnan(g[0]))
        self.assertEqual(c[-1],0)
    def test_transform(self):
        a=np.arange(256)
        v=transform(a)
        for i in range(256):self.assertEqual(v[i],sum(j for j in range(256) if j&i==i))
    def test_selection_not_using_outcomes(self):
        m=np.array([[3,3],[0,2]],dtype=np.uint8);v=np.array([[10,20],[100,2]])
        np.testing.assert_equal(select(m,m,np.ones_like(m,bool),v,1),[1,-1])
    def test_cancel_does_not_abort(self):
        choice=np.zeros(20,int);g=np.full((20,1),100.)
        code=np.full((20,1),2,np.uint8);code[0,0]=1
        r=simulate(choice,g,code,np.zeros_like(code),1,2,10,25,0,20)
        self.assertEqual(r["status"],"complete");self.assertEqual(r["cancelled_entries"],1)
        self.assertGreater(r["trades"],0)
