import unittest
from krykry.paper import wallet,fill,agent,reference
class PaperTests(unittest.TestCase):
    def setUp(self):
        self.p={"decimals":6,"min_qty":.001,"min_cost":1}
        self.b={"asks":[[10,5],[11,100]],"bids":[[9.9,100]],"observed_at":"2026-12-04T12:00:00+00:00"}
    def test_depth_and_fee(self):
        w=wallet()
        self.assertTrue(fill(w,"BTC","buy",100,self.p,self.b,"2026-12-04","test"))
        self.assertGreater(w["trades"][0]["vwap"],10)
        self.assertGreaterEqual(w["cash"],900-1e-6)
        self.assertTrue(fill(w,"BTC","sell",0,self.p,self.b,"2026-12-05","test"))
        self.assertLess(w["cash"],1000)
        self.assertAlmostEqual(w["cash"],1000+w["trades"][-1]["pnl_cad"])
    def test_insufficient_depth(self):
        w=wallet();b={**self.b,"asks":[[10,.1]]}
        self.assertFalse(fill(w,"BTC","buy",100,self.p,b,"2026-12-04","test"))
        self.assertEqual(w,wallet())
    def test_duplicate_and_stale_agent(self):
        w=wallet();s={"day":"2026-12-04","universe":{"BTC":{}}};r={"day":"2026-12-04","mode":"PAPER_ONLY","orders":[],"reason":"hold"}
        agent(w,r,s,{},{},"2026-12-04")
        with self.assertRaises(ValueError):agent(w,r,s,{},{},"2026-12-04")
    def test_reference_expiry(self):
        w=wallet();p={"ETH":self.p};b={"ETH":self.b}
        reference(w,{"btc_gate":False,"candidates":["ETH"]},p,b,"2026-12-04")
        self.assertEqual(w["positions"]["ETH"]["due"],"2026-12-07")
        reference(w,{"btc_gate":False,"candidates":["ETH"]},p,b,"2026-12-07")
        self.assertNotIn("ETH",w["positions"])
