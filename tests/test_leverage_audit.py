import unittest
import numpy as np
from krykry.leverage_audit import simulate
from krykry.shock_hybrid import run
class LeverageTests(unittest.TestCase):
    def test_no_leverage_equivalence(self):
        p=np.array([[100.],[110.],[90.],[105.]])
        e=np.zeros_like(p,bool);g=np.ones(len(p),bool)
        r=simulate(p,p,p,e,e.astype(float),e,0,g,0,3,1.,.004,.001)
        np.testing.assert_allclose(r["curve"],run(p,e,e.astype(float),e,0,g,0,3,"dynamic",fee=.004)["curve"],atol=1e-8)
    def test_intraday_liquidation(self):
        p=np.array([[100.],[100.],[100.]])
        lo=np.array([[40.],[100.],[100.]])
        e=np.zeros_like(p,bool);g=np.ones(len(p),bool)
        r=simulate(p,p,lo,e,e.astype(float),e,0,g,0,2,2.)
        self.assertEqual(len(r["liquidations"]),1)
        self.assertAlmostEqual(r["final"],0.)
        self.assertEqual(r["liquidations"][0]["where"],"daily_low")
    def test_financing_on_debt(self):
        p=np.full((3,1),100.);e=np.zeros_like(p,bool);g=np.ones(3,bool)
        r=simulate(p,p,p,e,e.astype(float),e,0,g,0,2,2.,annual=.1)
        self.assertGreater(r["financing"],.54)
        self.assertLess(r["final"],1000.)
