import unittest
from krykry.market_discovery import spread, fill, crossing, quantity_for_cash

class DiscoveryTests(unittest.TestCase):
    def test_spread_is_not_profit(self):
        self.assertLess(spread(100,100.5,.004)["passive_ceiling_bps"],0)
        self.assertGreater(spread(100,102,.004)["passive_ceiling_bps"],0)
        with self.assertRaises(ValueError): spread(101,100,.004)

    def test_depth(self):
        self.assertEqual(fill([[10,1],[11,2]],2),21)
        self.assertIsNone(fill([[10,1]],2))
        self.assertAlmostEqual(quantity_for_cash([[10,1],[20,1]],20),1.5)

    def test_crossing_prefunded_and_fees(self):
        common=dict(step="0.01",min_qty=.01,min_cost=5,observed_at="2026-12-04T00:00:00+00:00")
        buy=dict(common,venue="ndax",asks=[[10,100]],bids=[[9.9,100]])
        sell=dict(common,venue="kraken",asks=[[10.4,100]],bids=[[10.3,100]])
        r=crossing(buy,sell,50)
        self.assertTrue(r["requires_prefunded_inventory"])
        self.assertLessEqual(r["buy_cad"],25)
        self.assertGreater(r["net_cad_before_rebalance"],0)
        self.assertLess(crossing(buy,dict(sell,bids=[[10.01,100]]),50)["net_cad_before_rebalance"],0)
        self.assertIsNone(crossing(buy,sell,5))

if __name__=="__main__":
    unittest.main()
