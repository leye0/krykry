import unittest
try:
    import numpy as np
    from krykry.hybrid_rolling import compact,one_window,summarize,paired
    from krykry.shock_hybrid import run
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class RollingHybridTests(unittest.TestCase):
    def test_compressed_matches_full(self):
        p=np.ones((8,4))*10;p[4:,3]=12;e=np.zeros_like(p,bool);e[1,3]=True
        score=np.zeros_like(p);force=np.zeros_like(e);gate=np.array([0,0,0,1,1,1,1,1],bool)
        a=(p,e,score,force,2);b=compact(*a)
        np.testing.assert_allclose(run(*a,gate,0,7,"dynamic")["curve"],run(*b,gate,0,7,"dynamic")["curve"])
        vals=one_window(b,gate,0,7)
        self.assertAlmostEqual(vals["dynamic"][0],run(*a,gate,0,7,"dynamic")["curve"][-1])
        self.assertAlmostEqual(vals["btc_hold"][0],run(*a,gate,0,7,"btc_hold")["curve"][-1])
    def test_summary_cash_not_profit(self):
        a=[(1000.,0.),(1100.,-5.),(700.,-30.)]
        s=summarize(a);self.assertAlmostEqual(s["profit_pct"],100/3);self.assertAlmostEqual(s["flat_pct"],100/3)
        self.assertAlmostEqual(paired(a,a)["tie_pct"],100.)
