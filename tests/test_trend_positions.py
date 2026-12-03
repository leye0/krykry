import unittest
try:
    import numpy as np
    from krykry.trend_positions import simulate
    from krykry.seeds import FEE,SLIP
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class PositionsTests(unittest.TestCase):
    def run_case(self,prices,gates,mode="active",start=0,n=1):
        p=np.asarray(prices,float).reshape(-1,1);g=np.asarray(gates,bool).reshape(-1,1)
        return simulate(p,np.ones_like(g),g,np.zeros_like(p),np.zeros_like(g),start,len(p)-1,mode,n=n,trace=True)
    def test_fixed_units_and_roundtrip(self):
        r=self.run_case([10,20,30,40],[1,1,0,0])
        self.assertEqual(r["trades"],2)
        self.assertAlmostEqual(r["events"][0][3],r["events"][1][3])
        self.assertAlmostEqual(r["final"],1000*3*(1-FEE)*(1-SLIP)/((1+FEE)*(1+SLIP)))
    def test_fresh_does_not_enter_old_trend(self):
        r=self.run_case([10,20,30,40],[1,1,1,1],"fresh",start=1)
        self.assertEqual(r["trades"],0)
        self.assertEqual(r["final"],1000)
    def test_pending_missing_quote(self):
        r=self.run_case([10,float("nan"),20,30],[1,0,1,0],"fresh")
        self.assertEqual(r["trades"],2)
        self.assertEqual(r["events"][1][0],2)
    def test_no_rebalance(self):
        r=self.run_case([10,20,30,40],[1,1,1,1])
        self.assertEqual(r["trades"],1)
        self.assertAlmostEqual(r["final"],4000/((1+FEE)*(1+SLIP)))
