import unittest
try:
    import numpy as np
    from krykry.robustness import replay,daily_log,distribution
    from krykry.seeds import exact
except ModuleNotFoundError as e:
    if e.name!="numpy": raise
    np=None
from datetime import date
@unittest.skipIf(np is None,"numpy required")
class RobustnessTests(unittest.TestCase):
    def test_attribution_reconciles_and_matches_exact(self):
        a=date(2023,1,1);b=date(2023,1,4)
        m={"BTCUSDT":{"2023-01-01":[10,10,1e6],"2023-01-02":[20,20,1e6],"2023-01-03":[30,30,1e6],"2023-01-04":[15,15,1e6]}}
        baskets={d:[{},{"BTCUSDT":1.}]+[{}]*8 for d in m["BTCUSDT"]};baskets["2023-01-03"]=[{}]*10
        reg={d:0 for d in baskets};w=np.zeros((3,10));w[:,1]=1
        x=replay(m,baskets,reg,a,b,1,w,keep_curve=True);y=exact(m,baskets,reg,a,b,1,w,keep_curve=True)
        self.assertEqual(x["curve"],y["curve"]);self.assertEqual(x["final"],y["final"])
        self.assertAlmostEqual(sum(x["attribution"].values()),x["final"]-1000,places=4)
        self.assertAlmostEqual(1000*np.exp(daily_log(x["curve"]).sum()),x["final"],places=5)
    def test_distribution(self):
        self.assertEqual(distribution([500,1000,1500])["median"],1000)
