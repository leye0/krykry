import unittest
try:
    import numpy as np
    from krykry.rolling import Ranker,select,rule_catalog,candidates,screen
    from krykry.formulas import FEATURES
    from krykry.signals import ATOMS,COST
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None

@unittest.skipIf(np is None,"numpy required")
class RollingTests(unittest.TestCase):
    def test_no_future_labels(self):
        x=np.zeros((100,2),np.float32);x[:,0]=.01;x[:,1]=-.01;s=np.array(["sideways"]*110)
        a=Ranker(x,s).score(60,30,"global")
        x[53:,1]=100
        b=Ranker(x,s).score(60,30,"global")
        np.testing.assert_array_equal(a,b);self.assertEqual(select(b,1),[0])
    def test_cash_and_forced(self):
        self.assertEqual(select(np.array([-.2,-.1]),2),[])
        self.assertEqual(select(np.array([-.2,-.1]),2,False),[1,0])
    def test_candidate_determinism(self):
        size=len(FEATURES)+len(ATOMS)+30
        a=candidates("no_btc",size);b=candidates("no_btc",size)
        self.assertEqual(len(a),5000);self.assertEqual(len(set(c["seed"] for c in a)),5000)
        np.testing.assert_array_equal(a[-1]["weights"],b[-1]["weights"])
        self.assertEqual(len(rule_catalog()),30)
    def test_screen_cost_and_exit(self):
        op=np.array([[10+i,20+i] for i in range(10)],float)
        m=np.zeros((10,len(FEATURES),2),np.float32)
        d={"open":op,"eligible":np.ones((10,2),bool),"matrix":m,"btc":1,"breadth":np.ones(10)}
        c={"family":"no_btc","n":1,"weights":np.ones(len(FEATURES),np.float32),"cuts":[.3,.6],"exposure":[1,1,1]}
        x=screen(d,[c],0,1)
        self.assertAlmostEqual(float(x[0,0]),np.log(17/10*COST),places=6)
