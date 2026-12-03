import unittest
try:
    import numpy as np
    from krykry.opportunity import outcomes,oracle,basket,learned
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class OpportunityTests(unittest.TestCase):
    def test_missing_not_verified_zero(self):
        d={"open":np.array([[10.,10.],[20.,8.],[30.,np.nan]])}
        v,k,last=outcomes(d,0,2,np.array([0,1]))
        self.assertFalse(k[1]);self.assertEqual(v[1],0);self.assertGreater(last[1],0)
    def test_risk_oracle(self):
        d={"open":np.array([[10.,10.,10.],[5.,10.,11.],[30.,12.,np.nan]])}
        ids=np.arange(3)
        self.assertEqual(oracle(d,0,2,ids,"return")[0].tolist(),[0,1])
        self.assertEqual(oracle(d,0,2,ids,"strict")[0].tolist(),[1])
    def test_target_cap(self):
        self.assertEqual(sum(basket({"symbols":["A","B"]},[0,1]).values()),.2)
    def test_learned_no_future(self):
        d={"matrix":np.array([[[1.,-1.]],[[100.,100.]]])}
        self.assertEqual(learned(d,0,np.array([0,1]),np.array([.5,.2])).tolist(),[0])
