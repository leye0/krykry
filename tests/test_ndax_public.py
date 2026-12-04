import unittest
from krykry.ndax_public import markets,parse_book,floor_step,FEE
from krykry.paper import state,wallet,migrate,fill
class NdaxTests(unittest.TestCase):
    def test_catalog_and_step(self):
        r={"Product1Symbol":"BTC","Product2Symbol":"CAD","SessionStatus":"Running","InstrumentType":1,"InstrumentId":1,"Symbol":"BTCCAD","QuantityIncrement":.00005}
        p=markets([r])[ "BTC" ]
        self.assertEqual(p["min_cost"],5)
        self.assertEqual(floor_step(.000179,p["step"]),.00015)
        with self.assertRaises(ValueError):markets([{**r,"SessionStatus":2}])
        self.assertEqual(markets([r,r])["BTC"]["instrument_id"],1)
        a={**r,"Product1Symbol":"AAVE","Symbol":"AAVECAD","InstrumentId":2}
        self.assertNotIn("AAVE",markets([r,a,{**a,"InstrumentId":3}]))
    def test_depth_and_fee(self):
        def row(p,q,s,i=1):return [0,0,0,0,0,0,p,i,q,s]
        b=parse_book([row(10,4,1),row(11,100,1),row(9.9,100,0)],1)
        w=wallet();p={"step":".05","decimals":2,"min_qty":.05,"min_cost":5}
        self.assertTrue(fill(w,"BTC","buy",100,p,b,"2026-12-04","probe"))
        self.assertAlmostEqual(w["trades"][0]["fee_cad"],w["trades"][0]["notional_cad"]*.002)
        self.assertGreater(w["trades"][0]["vwap"],10)
        self.assertTrue(fill(w,"BTC","sell",0,p,b,"2026-12-04","probe"))
        with self.assertRaises(ValueError):parse_book([row(10,1,1,2),row(9,1,0)],1)
        with self.assertRaises(ValueError):parse_book([row(10,1,1),row(10,1,1),row(9,1,0)],1)
    def test_preserve_old_wallet(self):
        s=state();s.pop("venue");s["reference"]["last_day"]="2026-12-04"
        n=migrate(s)
        self.assertEqual(n["previous_venues"][0]["state"],s)
        self.assertIsNone(n["reference"]["last_day"])
        self.assertIs(migrate(n),n)
        s["reference"]["cash"]=999
        with self.assertRaises(ValueError):migrate(s)
