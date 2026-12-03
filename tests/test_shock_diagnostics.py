import unittest
try:
    import numpy as np
    from krykry.shock_diagnostics import features,strata,delayed
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class ShockTests(unittest.TestCase):
    def test_no_future(self):
        rng=np.random.default_rng(7);p=np.exp(np.cumsum(rng.normal(0,.03,(60,3)),axis=0));v=rng.uniform(1e6,2e6,p.shape);e=np.ones_like(p,bool)
        q=p.copy();q[-1]*=.2;w=v.copy();w[-1]*=99
        a,b=features(p,v,e),features(q,w,e)
        for k in a:np.testing.assert_allclose(a[k],b[k],equal_nan=True)
    def test_delayed_entry(self):
        ev=np.array([[0],[1],[0],[0],[0],[0],[1],[0],[0],[0],[0]],bool)
        close=np.array([[0],[1],[-1],[1],[1],[0],[1],[-1],[-1],[-1],[1]],float)
        e=np.ones_like(ev)
        np.testing.assert_array_equal(np.flatnonzero(delayed(ev,close,e,e).ravel()),[3])
    def test_exclusive_severity(self):
        ev=np.ones((3,1),bool);x={"shock":np.array([[-2.],[-3.],[-4.]]),"liquidity":np.ones((3,1))*2e6,"volume_ratio":np.ones((3,1)),"breadth":np.ones(3)*.3,"last_day":np.zeros((3,1))}
        s=strata(ev,x,np.ones(3,bool))
        np.testing.assert_array_equal(sum(s[k].astype(int) for k in ("severity_2_to_3","severity_3_to_4","severity_4_plus")),ev.astype(int))
