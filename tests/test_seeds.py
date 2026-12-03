import unittest
from datetime import date
try:
    import numpy as np
    from krykry.seeds import config,screen_batch,exact,target
except ModuleNotFoundError as e:
    if e.name!='numpy': raise
    np=None
@unittest.skipIf(np is None,'numpy required for seed engine')
class SeedsTests(unittest.TestCase):
    def test_reproducible_weights(self):
        a,w=config(42); b,v=config(42)
        self.assertEqual(a,b); np.testing.assert_array_equal(w,v)
        np.testing.assert_allclose(w.sum(axis=1),1)
        self.assertTrue(np.all(np.diff(1-w[:,0])>=-1e-12))
    def test_cash_screen(self):
        w=np.zeros((1,3,10));w[:,:,0]=1
        l,d=screen_batch(w,(np.ones((2,10))*np.array([0]+[1]*9),np.zeros((2,10)),np.array([0,2])))
        np.testing.assert_allclose(l,0);np.testing.assert_allclose(d,0)
    def test_exact_btc_no_future_trade(self):
        a=date(2023,1,1); b=date(2023,1,3)
        m={"BTCUSDT":{"2023-01-01":[10,10,1e6],"2023-01-02":[20,20,1e6],"2023-01-03":[30,30,1e6]}}
        basket=[{},{"BTCUSDT":1.}]+[{}]*8
        baskets={d:basket for d in m["BTCUSDT"]};reg={d:0 for d in baskets}
        w=np.zeros((3,10));w[:,1]=1
        r=exact(m,baskets,reg,a,b,10000,w,keep_curve=True)
        self.assertEqual(r["trades"],1)
        self.assertAlmostEqual(r["final"],3000/(1.004*1.001),places=4)
        self.assertEqual(r["curve"][-1]["positions"],1)
