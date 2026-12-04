import unittest
import numpy as np
from krykry.micro_5s import empty,merge,ts_ms,N,reconcile,quality_ok

class FiveSecondTests(unittest.TestCase):
    def test_chunk_boundaries(self):
        x=empty()
        merge(x,np.array([0,0,1]),np.array([[2,2,2,2],[3,3,3,3],[4,4,4,4.]]),np.ones((3,5)))
        merge(x,np.array([1,2]),np.array([[1,1,1,1],[5,5,5,5.]]),np.ones((2,5)))
        np.testing.assert_equal(x[0,:4],[2,3,2,3])
        np.testing.assert_equal(x[1,:4],[4,4,1,1])
        self.assertEqual(x[1,4],2)
        self.assertTrue(np.isnan(x[3,0]))
    def test_timestamp(self):
        np.testing.assert_equal(ts_ms([1760000000000,1760000000000000]),[1760000000000]*2)
    def test_minute_reconcile(self):
        x=empty();x[1]=[10,12,9,11,2,21,2,1,10]
        m=np.zeros((1440,9));m[0]=x[1]
        r=reconcile(x,m)
        self.assertEqual(r["minute_volume_ratio"],1)
        self.assertEqual(r["ohlc_match_fraction"],1)

    def test_price_tolerance_not_exact_gate(self):
        m=dict(minute_volume_ratio=1.,reference_active_minutes=1440,matched_active_minutes=1440,
          minute_volume_error_p99_fraction=.001,ohlc_match_fraction=.93,within_1bp_fraction=.999,price_error_max_bps=2.)
        self.assertTrue(quality_ok("futures/um",m))
        self.assertFalse(quality_ok("spot",m))
        m["price_error_max_bps"]=6.
        self.assertFalse(quality_ok("futures/um",m))
