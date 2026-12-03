import unittest
try:
    import numpy as np
    from krykry.signal_events import rising,forward,stats,summarize,COST
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class EventTests(unittest.TestCase):
    def test_fresh(self):
        a=np.array([[1],[1],[0],[1],[1]],bool)
        np.testing.assert_array_equal(rising(a).ravel(),[0,0,0,1,0])
    def test_net_return_and_missing(self):
        op=np.array([[10.,20.],[20.,np.nan],[40.,40.]])
        r=forward(op,1)
        self.assertAlmostEqual(r[0,0],2*COST-1)
        self.assertTrue(np.isnan(r[0,1]))
        self.assertTrue(np.isnan(r[-1]).all())
    def test_matched_controls(self):
        ret=np.array([[.1,.0],[.2,.05],[-.1,.2]])
        event=np.array([[1,0],[0,0],[0,0]],bool);ctrl=~event
        r=summarize(ret,event,ctrl,np.zeros_like(ret,int),np.full(3,2025),np.ones(3,bool),np.ones(3,bool),1)
        self.assertEqual(r["events"],1)
        self.assertAlmostEqual(r["same_day"]["mean"],10)
        self.assertAlmostEqual(r["same_asset"]["mean"],5)
    def test_missing_counts(self):
        ret=np.array([[np.nan,.1],[.2,.05]])
        e=np.array([[1,0],[0,0]],bool)
        r=summarize(ret,e,~e,np.zeros_like(ret,int),np.full(2,2025),np.ones(2,bool),np.ones(2,bool),1)
        self.assertEqual(r["missing"],1);self.assertEqual(r["observed"]["n"],0)
        self.assertEqual(r["missing_zero_sensitivity"]["mean"],-100)
