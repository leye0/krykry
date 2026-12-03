import unittest
try:
    import numpy as np
    from krykry.relative_opportunity import signals,candidates
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class RelativeTests(unittest.TestCase):
    def test_no_future(self):
        rng=np.random.default_rng(45);p=np.exp(np.cumsum(rng.normal(0,.02,(180,3)),axis=0));q=p.copy();q[-1]*=100
        a,b=signals(p,0),signals(q,0)
        for k in a:np.testing.assert_allclose(a[k],b[k],equal_nan=True)
    def test_relative_rejects_falling_asset(self):
        z={k:np.array([[.5]]) for k in ("a14","a30","rel14","rel30","res14","drop","past_corr","recent_corr")}
        z["a14"][:]=-.1;z["a30"][:]=-.1
        for g,_,_ in candidates(z).values():self.assertFalse(g[0,0])
    def test_identical_btc_zero_relative(self):
        x=np.exp(np.cumsum(np.random.default_rng(1).normal(0,.03,180)))
        z=signals(np.column_stack([x,x]),0)
        np.testing.assert_allclose(z["rel14"][-20:],0,atol=1e-12)
        np.testing.assert_allclose(z["res14"][-20:],0,atol=1e-10)
