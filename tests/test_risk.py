import unittest
from datetime import date,timedelta
from krykry.settings import days
from krykry.backtest import features
from krykry.risk import simulate,signal
class RiskTests(unittest.TestCase):
    def setUp(self):
        self.start=date(2025,12,3); self.end=self.start+timedelta(days=4)
        self.market={s:{d:[10.,10.,1e6] for d in days(self.start-timedelta(days=40),self.end)} for s in ("BTCUSDT","AAAUSDT","BBBUSDT")}
    def cache(self):
        return {d:features(self.market,date.fromisoformat(d),{}) for d in days(self.start-timedelta(days=1),self.end)}
    def test_cash(self):
        r=simulate(self.market,self.cache(),"C00_cash",self.start,self.end)
        self.assertEqual(r["final"],1000)
        self.assertEqual(r["trades"],0)
    def test_full_exit(self):
        prev=(self.start-timedelta(days=1)).isoformat()
        self.market["BTCUSDT"][prev][1]=20
        r=simulate(self.market,self.cache(),"C03_btc_trend",self.start,self.end,n=3,rotation=1)
        self.assertEqual(r["curve"][0]["positions"],3)
        self.assertEqual(r["curve"][1]["positions"],0)
        self.assertEqual(sum(t[2]=="SELL" for t in r["transactions"]),3)
    def test_no_future_signal(self):
        f=self.cache()[self.start.isoformat()]
        before=signal(self.market,f,self.start,"C03_btc_trend",3)
        self.market["BTCUSDT"][self.start.isoformat()][1]=100000
        self.assertEqual(before,signal(self.market,f,self.start,"C03_btc_trend",3))
    def test_no_unpaired_rotations(self):
        self.market["AAAUSDT"][(self.start+timedelta(days=1)).isoformat()][1]=100
        r=simulate(self.market,self.cache(),"C01_matched_momentum",self.start,self.end,n=1)
        self.assertEqual(r["unpaired_rotations"],0)
        self.assertTrue(all(p["cash"]>=0 for p in r["curve"]))
    def test_dust_not_sold(self):
        self.market["BTCUSDT"][(self.start-timedelta(days=1)).isoformat()][1]=20
        self.market["AAAUSDT"][(self.start+timedelta(days=1)).isoformat()][0]=.001
        r=simulate(self.market,self.cache(),"C03_btc_trend",self.start,self.end,n=3,minimum=5)
        self.assertTrue(any(p["dust_positions"]>0 for p in r["curve"]))
        self.assertGreater(r["blocked_orders"],0)
