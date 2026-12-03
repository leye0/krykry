import unittest
try:
    import numpy as np
    from krykry.reversal_events import reversal_candidates
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class ReversalTests(unittest.TestCase):
    def test_no_future(self):
        rng=np.random.default_rng(15);p=np.exp(np.cumsum(rng.normal(0,.04,(180,3)),axis=0));q=p.copy();q[-1]*=.3
        a,b=reversal_candidates(p,0),reversal_candidates(q,0)
        for k in a:
            np.testing.assert_array_equal(a[k][0],b[k][0])
            np.testing.assert_allclose(a[k][1],b[k][1],equal_nan=True)
    def test_rebound_only_after_observed_close(self):
        p=np.ones((150,2))*100;p[140:145,1]=80;p[145:,1]=85
        z=reversal_candidates(p,0)
        self.assertTrue(z["drop1_5"][0][141,1])
        self.assertFalse(z["drop1_5"][0][140,1])
        self.assertTrue(z["rebound_after_drop"][0][146,1])
        self.assertFalse(z["rebound_after_drop"][0][145,1])
