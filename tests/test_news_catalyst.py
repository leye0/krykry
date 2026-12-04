import unittest
try:
    import numpy as np
    from krykry.news_catalyst import signals,catalyst_engine
    from krykry.shock_hybrid import run
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class CatalystTests(unittest.TestCase):
    def test_news_causal(self):
        n=np.zeros((60,2));p=n.copy();b=n.copy();e=np.ones_like(n,bool);cov=np.ones(60,bool)
        n[35,1]=p[35,1]=3
        a=signals(n,p,b,cov,e)
        self.assertTrue(a["positive"][0][36,1])
        self.assertFalse(a["positive"][0][35,1])
        n[40:]=100;p[40:]=100
        z=signals(n,p,b,cov,e)
        for k in a:np.testing.assert_array_equal(a[k][0][:41],z[k][0][:41])
    def test_horizon_and_baseline(self):
        op=np.ones((10,2))*10;ev=np.zeros_like(op,bool);ev[0,1]=True;g=np.zeros(10,bool)
        args=(op,ev,np.zeros_like(op),np.zeros_like(ev),0)
        np.testing.assert_allclose(catalyst_engine(*args,g,0,9)["curve"],run(*args,g,0,9,"dynamic")["curve"])
        r=catalyst_engine(*args,g,0,9,mode="alt",horizon=7,trace=True)
        self.assertEqual(r["log"][-1][0],7)
