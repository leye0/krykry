import unittest
from krykry import venue_compare as v

class CompareTests(unittest.TestCase):
    def setUp(self):
        self.pair={"decimals":6,"maintenance":.025}
        self.b={"asks":[[100.,100.]],"bids":[[100.,100.]],"observed_ms":0}
    def test_leverage_and_fee(self):
        for lev in (1,2):
            w=v.wallet(1000.)
            self.assertTrue(v.trade(w,"BTC",self.b,self.pair,"buy",1000.,lev,"2026-12-04"))
            p=w["positions"]["BTC"]
            self.assertAlmostEqual(p["entry_notional"]/p["margin"],lev)
            self.assertAlmostEqual(v.value(w,{"BTC":self.b}),1000.-2*w["fees"],places=6)
            b=dict(self.b,bids=[[110.,100.]])
            self.assertTrue(v.trade(w,"BTC",b,self.pair,"sell",0,lev,"2026-12-05"))
            self.assertAlmostEqual(w["cash"],1000.+p["qty"]*10-w["fees"],places=6)
    def test_funding(self):
        w=v.wallet(1000.)
        v.trade(w,"BTC",self.b,self.pair,"buy",100.,2,"2026-12-04")
        p=w["positions"]["BTC"];q=p["qty"];margin=p["margin"]
        v.carry(w,"BTC",dict(self.pair,mark=100.),[{"time":v.HOUR,"fundingRate":".001"}],
            [{"t":0,"l":"99"},{"t":v.HOUR,"o":"100"}],v.HOUR,"2026-12-05")
        self.assertAlmostEqual(w["funding_paid"],q*.1)
        self.assertAlmostEqual(p["margin"],margin-q*.1)
        with self.assertRaises(ValueError):
            v.carry(w,"BTC",dict(self.pair,mark=100.),[],[],2*v.HOUR,"2026-12-05")
    def test_liquidation(self):
        w=v.wallet(1000.)
        v.trade(w,"BTC",self.b,self.pair,"buy",100.,2,"2026-12-04")
        v.carry(w,"BTC",dict(self.pair,mark=40.),[],[],0,"2026-12-05")
        self.assertEqual(w["liquidations"],1)
        self.assertNotIn("BTC",w["positions"])
        self.assertGreater(w["cash"],899.)
    def test_catalog_and_book(self):
        a=v.catalog([{"universe":[{"name":"BTC","szDecimals":5,"maxLeverage":40}]},[{"markPx":"100"}]])
        self.assertEqual(a["BTC"]["maintenance"],.0125)
        with self.assertRaises(ValueError):
            v.book("BTC",{"coin":"ETH","time":0,"levels":[[],[]]})
    def test_no_order_endpoint(self):
        with self.assertRaises(ValueError):v.info("exchange")

    def test_historical_fx_uses_prior_day(self):
        from datetime import date
        from krykry.venue_replay import fx_before
        self.assertEqual(fx_before({"2026-09-03":1.4,"2026-09-04":1.5},date(2026,9,4))["cad_per_usdc_proxy"],1.4)
    def test_funding_timestamp_offset(self):
        w=v.wallet(1000.)
        v.trade(w,"BTC",self.b,self.pair,"buy",100.,2,"2026-12-04")
        v.carry(w,"BTC",dict(self.pair,mark=100.),[{"time":v.HOUR+76,"fundingRate":".001"}],
            [{"t":0,"l":"99"},{"t":v.HOUR,"o":"100"}],v.HOUR,"2026-12-05")
        self.assertGreater(w["funding_paid"],0)
