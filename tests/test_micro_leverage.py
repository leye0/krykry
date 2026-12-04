import unittest
import numpy as np
from krykry.micro_leverage import paths,replay,choice

class LeverageTests(unittest.TestCase):
    def data(self):
        x=np.zeros((20,1,5));x[:,:,:4]=100;x[:,:,4]=1000
        ch=np.full(20,-1,dtype=np.int16);ch[0]=0
        return ch,x
    def test_same_bar_adverse_and_no_entry_bar_lookback(self):
        ch,x=self.data();x[2,0,1]=200;x[2,0,2]=1
        x[3,0,1]=101;x[3,0,2]=99
        p=paths(ch,x,1,2,2,25,50,0,20)
        self.assertEqual(p[0][0],3);self.assertAlmostEqual(p[2][0],-.0025)
    def test_liquidation_priority_and_isolated_cap(self):
        ch,x=self.data();x[3,0,2]=94
        p=paths(ch,x,1,20,2,25,50,0,20)
        self.assertEqual(p[0][0],5)
        r=replay(ch,*p,1,20,5.,19,0,20)
        self.assertEqual(r[5],1);self.assertAlmostEqual(r[0],44.905)
    def test_cancel_no_capital_loss(self):
        ch,x=self.data();x[2,0,4]=0
        p=paths(ch,x,1,5,2,25,50,0,20)
        r=replay(ch,*p,1,5,5.,19,0,20)
        self.assertEqual(r[4],1);self.assertEqual(r[0],50.)
    def test_short_gap_stop(self):
        ch,x=self.data();x[3,0,:4]=102
        p=paths(ch,x,-1,2,2,25,50,0,20)
        self.assertEqual(p[0][0],3);self.assertAlmostEqual(p[2][0],-.02)
    def test_causal_choice(self):
        m=np.array([[3,1],[0,2]],np.uint8)
        np.testing.assert_equal(choice(m,np.ones_like(m,bool),np.ones_like(m),1,1),[0,-1])
