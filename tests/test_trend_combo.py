import unittest
try:
    import numpy as np
    from krykry.trend_combo import gates,hysteresis,make_targets
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class TrendComboTests(unittest.TestCase):
    def test_causality(self):
        a=np.linspace(10,100,150)[:,None];b=a.copy();b[-1]=1e6
        for name,g in gates(a).items():np.testing.assert_array_equal(g,gates(b)[name])
    def test_hysteresis(self):
        x=np.array([.06,.02,-.06,.01])[:,None];p=np.full_like(x,.05)
        np.testing.assert_array_equal(hysteresis(x,p,p,np.ones_like(x,bool))[:,0],[True,True,False,False])
    def test_exit_no_refill(self):
        d={"eligible":np.ones((4,2),bool),"open":np.ones((4,2)),"dates":["a","b","c","d"],"symbols":["A","B"]}
        gate=np.array([[1,0],[0,1],[1,1],[1,1]],bool)
        x=make_targets(d,np.ones((4,2)),gate,0,4,0)
        self.assertEqual(x,{"a":{"A":.1},"b":{},"c":{},"d":{}})
