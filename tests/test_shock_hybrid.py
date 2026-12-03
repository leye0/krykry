import unittest
try:
    import numpy as np
    from krykry.shock_hybrid import engine,run
    from krykry.signal_events import COST
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class HybridTests(unittest.TestCase):
    def test_three_days(self):
        p=np.full((6,2),10.);p[4:,1]=12;e=np.zeros_like(p,bool);e[1,1]=True
        r=engine(p,e,np.zeros_like(p),np.zeros_like(e),0,np.zeros(6,bool),0,5,mode="alt",trace=True)
        self.assertEqual([(x[0],x[2]) for x in r["log"]],[(1,"buy"),(4,"sell")])
        self.assertAlmostEqual(r["curve"][-1],900+100*1.2*COST)
    def test_dynamic_cash_priority(self):
        p=np.ones((7,2))*10;e=np.zeros_like(p,bool);e[0,1]=e[2,1]=True;g=np.array([1,0,0,1,1,1,1],bool)
        r=engine(p,e,np.zeros_like(p),np.zeros_like(e),0,g,0,6,trace=True)
        self.assertEqual(r["alt_buys"],1)
        self.assertEqual([x[0] for x in r["log"] if x[1]==1 and x[2]=="sell"],[5])
        self.assertTrue(all(x[0]!=3 or x[1]==0 for x in r["log"]))
    def test_fixed_sleeve_no_rebalance(self):
        p=np.ones((6,2))*10;p[2:,0]=20;e=np.zeros_like(p,bool)
        r=run(p,e,np.zeros_like(p),e,0,np.ones(6,bool),0,5,"btc80_shock20")
        self.assertGreater(r["curve"][-1],1700)
        self.assertEqual(r["trades"],1)
    def test_due_at_end_is_sold(self):
        p=np.full((4,2),10.);e=np.zeros_like(p,bool);e[0,1]=True
        r=engine(p,e,np.zeros_like(p),np.zeros_like(e),0,np.zeros(4,bool),0,3,mode="alt")
        self.assertEqual(r["alt_sells"],1)
        self.assertAlmostEqual(r["curve"][-1],900+100*COST)
