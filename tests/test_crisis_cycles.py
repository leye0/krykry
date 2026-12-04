import unittest
try:
    import numpy as np
    from krykry.crisis_cycles import episodes,entry_date,outcome,measures
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class CrisisCyclesTests(unittest.TestCase):
    def test_escalation_and_reset(self):
        self.assertEqual(episodes(np.array([0,1,2,2,0,0,1,0,0,0,3]),0),[(1,1,1),(2,2,1),(10,3,10)])
    def test_wait_excludes_event_day(self):
        m=np.array([True,False,True,True])
        self.assertEqual(entry_date(0,m,3),2)
        self.assertIsNone(entry_date(3,m,3))
    def test_missing_terminal(self):
        p=np.array([[10.,10.],[11.,np.nan]])
        r=outcome(p,[0,1],0,1)
        self.assertEqual(r["missing"],1)
        self.assertLess(r["return"],-.45)
    def test_no_future_leakage(self):
        p=np.tile(np.exp(np.arange(120)*.001)[:,None],(1,12))
        e=np.ones_like(p,bool)
        a=measures(p,e,0)
        p[100:]*=2
        b=measures(p,e,0)
        for k in range(4):
            for h in a[k]:np.testing.assert_allclose(a[k][h][:101],b[k][h][:101])
