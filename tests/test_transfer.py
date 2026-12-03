import unittest
try:
    import numpy as np
    from krykry.transfer import rolling_factors,BUY,SELL,signal
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class TransferTests(unittest.TestCase):
    def test_roll_entry_exit(self):
        op=np.array([10.,20.,30.,40.]);g=np.array([True,True,False,True]);ok=np.ones(4,bool)
        a,b,n,m=rolling_factors(op,g,ok,2)
        np.testing.assert_allclose(a,[3*BUY,1.5*BUY*SELL])
        np.testing.assert_allclose(b,[3*BUY,2*BUY])
        self.assertEqual((n,m),(2,0))
    def test_gaps(self):
        a,b,n,m=rolling_factors(np.array([1.,np.nan,2.]),np.ones(3,bool),np.ones(3,bool),2)
        self.assertEqual((len(a),n,m),(0,1,1))
    def test_no_future_signal(self):
        a=signal(np.array([1.,2.,3.,4.]));b=signal(np.array([1.,2.,3.,1000.]))
        np.testing.assert_array_equal(a,b)
