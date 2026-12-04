import unittest
try:
    import numpy as np
    from krykry.managed_rebounds import managed_engine
    from krykry.shock_hybrid import run
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class ManagedTests(unittest.TestCase):
    def setup(self):
        p=np.full((10,2),100.);e=np.zeros_like(p,bool);e[0,1]=True
        return p,e,np.zeros_like(p),np.zeros_like(e),0
    def test_no_policy(self):
        a=self.setup();g=np.zeros(10,bool)
        np.testing.assert_allclose(managed_engine(*a,g,0,9)["curve"],run(*a,g,0,9,"dynamic")["curve"])
    def test_stop_next_open_not_threshold(self):
        a=self.setup();a[0][1:,1]=85
        prior=np.full((10,2),100.);prior[1:,1]=94
        r=managed_engine(*a,np.zeros(10,bool),0,9,prior=prior,breadth=np.ones(10),policy="stop5",trace=True)
        self.assertEqual(r["early"],1);self.assertEqual(r["log"][1][0],1)
        self.assertLess(r["curve"][-1],985)
    def test_extension_and_trail(self):
        a=self.setup();prior=np.full((10,2),100.);prior[1:5,1]=[101,104,109,120];prior[5:,1]=110
        r=managed_engine(*a,np.zeros(10,bool),0,9,prior=prior,breadth=np.zeros(10),policy="extend",trace=True)
        self.assertEqual(r["extensions"],1);self.assertEqual(r["log"][1][0],5)
    def test_staging_does_not_reset_due(self):
        a=self.setup();prior=np.full((10,2),100.);prior[1:,1]=103
        r=managed_engine(*a,np.zeros(10,bool),0,9,prior=prior,breadth=np.zeros(10),policy="staged",trace=True)
        self.assertEqual(r["adds"],1);self.assertEqual(r["log"][-1][0],3)
        self.assertEqual(r["log"][1][4],3)
    def test_convergent_requires_breadth(self):
        a=self.setup();prior=np.full((10,2),100.);prior[1:,1]=96
        for b,expected in [(0.,0),(1.,1)]:
            r=managed_engine(*a,np.zeros(10,bool),0,9,prior=prior,breadth=np.full(10,b),policy="convergent")
            self.assertEqual(r["early"],expected)
