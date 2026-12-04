import unittest
try:
    import numpy as np
    from krykry.crisis_light import capped_engine,policies,execute
    from krykry.shock_hybrid import run
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class LightTests(unittest.TestCase):
    def test_cap_without_btc_interference(self):
        p=np.full((8,7),10.);e=np.zeros_like(p,bool);e[0,1:]=True
        a=(p,e,np.zeros_like(p),np.zeros_like(e),0);g=np.zeros(8,bool)
        r=capped_engine(*a,g,0,7,alt_cap=np.full(8,.25))
        self.assertLessEqual(r["weights"][0,1],.25+1e-9)
        self.assertEqual(r["alt_buys"],3)
        g[:]=True
        r=capped_engine(*a,g,0,7,alt_cap=np.zeros(8))
        np.testing.assert_allclose(r["curve"],run(*a,g,0,7,"dynamic")["curve"])
    def test_no_cap_exact(self):
        p=np.full((8,3),10.);p[4:,1]=12;e=np.zeros_like(p,bool);e[1,1]=True
        a=(p,e,np.zeros_like(p),np.zeros_like(e),0);g=np.array([0,0,0,1,1,1,0,0],bool)
        np.testing.assert_allclose(capped_engine(*a,g,0,7,alt_cap=np.ones(8))["curve"],run(*a,g,0,7,"dynamic")["curve"])
    def test_short_recovery_and_bear_context(self):
        tier=np.array([0,1,3,0,0,0,0,0,0,0]);b=np.zeros(10,bool)
        rec={k:np.ones(10,bool) for k in ("stable_breadth","btc_confirm")}
        p=policies(tier,b,rec,0)
        np.testing.assert_allclose(p["context_cap"],[1,.6,0,.25,.25,.25,1,1,1,1])
        self.assertTrue(p["pause"][2]);self.assertFalse(p["pause"][5])
        self.assertTrue(p["emergency"][2])
