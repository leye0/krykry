import unittest
try:
    import numpy as np
    from krykry.recipes import ema,stateful,target
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class RecipeTests(unittest.TestCase):
    def test_hysteresis(self):
        self.assertEqual(stateful(np.array([0,.03,.01,-.03]),.02,-.02).tolist(),[False,True,True,False])
    def test_ema_causal(self):
        self.assertEqual(ema([1,2,100],3)[:2].tolist(),[1,1.5])
    def test_target_cash_and_cap(self):
        d={"eligible":np.ones((1,2),bool),"open":np.ones((1,2)),"symbols":["A","B"],"btc":0}
        s={"gate":[1],"kind":"all","score":np.array([[1,2]]),"n":10}
        self.assertEqual(target(d,s,0),{"B":.1,"A":.1})
        s["gate"]=[0];self.assertEqual(target(d,s,0),{})
