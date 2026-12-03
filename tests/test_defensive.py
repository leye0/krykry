import unittest
try:
    import numpy as np
    from krykry.defensive import protect,configs,local_select,random_target
    from krykry.rolling import Ranker
    from krykry.formulas import FEATURES
    from krykry.signals import ATOMS
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None

@unittest.skipIf(np is None,"numpy required")
class DefensiveTests(unittest.TestCase):
    def test_dated_exclusion(self):
        d={"eligible":np.ones((3,2),bool),"liquidity":np.ones((3,2))*2e6,"symbols":["AMBUSDT","BTCUSDT"],"di":{"2025-02-18":1}}
        g=protect(d,"guard")
        self.assertTrue(g["eligible"][0,0]);self.assertFalse(g["eligible"][1,0]);self.assertTrue(d["eligible"][2,0])
    def test_no_future_and_cash(self):
        x=np.ones((200,3))*.01;x[:,1]=-.01;s=np.array(["all"]*210)
        a=local_select(Ranker(x,s),180,90)
        x[173:,1]=1e6
        self.assertEqual(a,local_select(Ranker(x,s),180,90));self.assertNotIn(1,a)
    def test_minimum_positions(self):
        self.assertTrue(all(c["n"]>=10 for c in configs("free",len(FEATURES)+len(ATOMS)+30)))
    def test_random_match(self):
        d={"eligible":np.ones((1,4),bool),"open":np.ones((1,4)),"symbols":["A","B","C","BTCUSDT"],"btc":3}
        t={"A":.1,"B":.06,"BTCUSDT":.02};r=random_target(d,0,t,np.random.default_rng(1))
        self.assertEqual(sorted(r.values()),sorted(t.values()));self.assertEqual(r["BTCUSDT"],.02)
