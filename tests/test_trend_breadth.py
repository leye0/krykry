import unittest
try:
    import numpy as np
    from krykry.trend_breadth import breadth,constraints
    from krykry.trend_positions import simulate
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class BreadthTests(unittest.TestCase):
    def test_breadth_excludes_btc(self):
        e=np.array([[1,1,1],[1,0,0]],bool);g=np.array([[1,1,0],[1,1,1]],bool)
        np.testing.assert_allclose(breadth(e,g,0),[.5,0])
    def test_entry_not_exit(self):
        e=np.ones((2,1),bool);x=np.zeros_like(e);g=np.ones(2,bool);b=np.array([.6,.1])
        a,z=constraints(e,x,g,b,"breadth25_entry")
        self.assertFalse(a[1,0]);self.assertFalse(z[1,0])
        a,z=constraints(e,x,g,b,"breadth25_exit")
        self.assertFalse(a[1,0]);self.assertTrue(z[1,0])
    def test_smaller_stakes(self):
        p=np.full((3,10),10.);e=np.ones_like(p,bool);x=np.zeros_like(e)
        r=simulate(p,e,e,np.zeros_like(p),x,0,2,"active",stake_fraction=.05,trace=True)
        self.assertEqual(r["trades"],10)
        self.assertTrue(all(abs(ev[4]-50)<1e-9 for ev in r["events"]))
        self.assertLess(r["exposure"],.5)
