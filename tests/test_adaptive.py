import unittest
try:
    import numpy as np
    from krykry.adaptive import classify,choose,aggregate
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None

@unittest.skipIf(np is None,"numpy required")
class AdaptiveTests(unittest.TestCase):
    def test_regime_is_causal(self):
        p=np.linspace(100,170,80);b=np.full(80,.65);x=classify(p,b)
        p[45:]=1;b[46:]=0
        y=classify(p,b)
        np.testing.assert_array_equal(x[:46],y[:46])
    def test_selection_ignores_current_and_future_returns(self):
        r=np.zeros((2,100));r[0,:50]=.01;r[1,:50]=-.01
        s=np.array(["sideways"]*100)
        for mode in ("global","regime"):
            self.assertEqual(choose(r,s,50,30,mode),0)
            r[1,50:]=100
            self.assertEqual(choose(r,s,50,30,mode),0)
    def test_conditional_can_select_different_expert(self):
        r=np.zeros((2,100));s=np.array(["sideways"]*100);s[60:80]="crash";s[90]="crash"
        r[0,:]=.01;r[1,61:81]=.08;r[1,:60]=-.04;r[1,81:90]=-.04
        self.assertEqual(choose(r,s,90,60,"global"),0)
        self.assertEqual(choose(r,s,90,60,"regime"),1)
