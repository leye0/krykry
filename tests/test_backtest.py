import unittest
from datetime import date,timedelta
from krykry.backtest import simulate,features,rankings
from krykry.settings import days
from krykry.news import normalize

class Backtest(unittest.TestCase):
    def setUp(self):
        self.start=date(2025,12,3); self.end=self.start+timedelta(days=4)
        self.market={s:{d:[10.,10.,1e6] for d in days(self.start-timedelta(days=40),self.end)} for s in ["BTCUSDT","AAAUSDT","BBBUSDT"]}
    def test_costs_and_no_terminal_trade(self):
        r=simulate(self.market,{},"BTC",self.start,self.end,fee=.004,slip=.001)
        self.assertEqual(r["trades"],1)
        self.assertAlmostEqual(r["final"],1000/1.004/1.001,places=5)
        self.assertEqual(r["transactions"][0][0],self.start.isoformat())
    def test_future_not_in_signal(self):
        a=features(self.market,self.start,{})
        self.market["AAAUSDT"][self.start.isoformat()]=[1000,1000,1e15]
        self.assertEqual(a,features(self.market,self.start,{}))
    def test_missing_bar_no_trade(self):
        del self.market["BTCUSDT"][self.start.isoformat()]
        r=simulate(self.market,{},"BTC",self.start,self.end)
        self.assertEqual(r["trades"],0)
        self.assertEqual(r["final"],1000)
    def test_news_ties(self):
        f=features(self.market,self.start,{})
        self.assertEqual(rankings(f,"A04_news"),sorted(f))
    def test_news_first_seen(self):
        a={"pub_date":"2025-12-03T00:00:00Z","first_seen":"2025-12-04T00:00:00Z","tickers":["BTC"],"sentiment":{"label":"positive"}}
        self.assertEqual(normalize(a),[("2025-12-04","BTCUSDT",1)])
    def test_minimum_and_cash(self):
        r=simulate(self.market,{},"A06_price_volume",self.start,self.end,n=100,min_order=11)
        self.assertEqual(r["trades"],0)
        self.assertEqual(r["final"],1000)
    def test_random_reproducible(self):
        f=features(self.market,self.start,{})
        self.assertEqual(rankings(f,"A11_random"),rankings(dict(reversed(list(f.items()))),"A11_random"))
    def test_cache_equivalent(self):
        cache={d:features(self.market,date.fromisoformat(d),{}) for d in days(self.start,self.end)}
        a=simulate(self.market,{},"A06_price_volume",self.start,self.end,n=2)
        b=simulate(self.market,{},"A06_price_volume",self.start,self.end,n=2,feature_cache=cache)
        self.assertEqual(a,b)
    def test_delayed_signal(self):
        signal=self.start-timedelta(days=1)
        self.market["AAAUSDT"][(self.start-timedelta(days=1)).isoformat()][1]=1000
        cache={d:features(self.market,date.fromisoformat(d),{}) for d in days(signal,self.end)}
        self.assertEqual(rankings(cache[self.start.isoformat()],"A02_momentum7")[0],"AAAUSDT")
        r=simulate(self.market,{},"A02_momentum7",self.start,self.end,n=1,signal_lag=1,feature_cache=cache)
        self.assertEqual(r["transactions"][0][1],rankings(cache[signal.isoformat()],"A02_momentum7")[0])
    def test_stale_mark(self):
        for d in days(self.start+timedelta(days=1),self.end):
            del self.market["BTCUSDT"][d]
        r=simulate(self.market,{},"BTC",self.start,self.end)
        self.assertEqual(r["stale_impairments"],1)
        self.assertAlmostEqual(r["final"],0,places=5)
if __name__=="__main__": unittest.main()
