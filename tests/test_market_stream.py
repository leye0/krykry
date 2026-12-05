import unittest
import numpy as np
from krykry.market_stream import parse, grid, corr, study, evaluate, ndax_request

class StreamTests(unittest.TestCase):
    def test_ndax(self):
        self.assertEqual(ndax_request(1)["n"],"SubscribeLevel1")
        raw={"n":"Level1UpdateEvent","o":'{"InstrumentId":1,"BestBid":99,"BestOffer":101,"TimeStamp":"123"}'}
        r=parse("ndax",raw,"BTC",1)
        self.assertEqual(r[0]["bid"],99)
        self.assertIsNone(r[0]["bid_qty"])
        self.assertEqual(parse("ndax",raw,"BTC",2),[])
    def test_kraken(self):
        raw={"channel":"ticker","data":[{"symbol":"BTC/CAD","bid":99,"ask":101,"bid_qty":1,"ask_qty":2}]}
        self.assertEqual(parse("kraken",raw,"BTC",1)[0]["ask_qty"],2)
    def test_grid_no_future_and_stale(self):
        events=[{"venue":v,"t":.3,"bid":99,"ask":101} for v in ("kraken","ndax")]
        events += [{"venue":v,"t":12,"end":True} for v in ("kraken","ndax")]
        a=grid(events)
        self.assertTrue(np.isnan(a[0]).all())
        self.assertEqual(a[1,0,0],99)
        self.assertTrue(np.isnan(a[-1]).all())
    def test_markout_uses_future_entry_and_fees(self):
        a=np.full((8,2,2),100.)
        a[1:,0,:]=101
        a[2:,1,:]=101
        # Entire move is before entry at sample 2, so no profit.
        self.assertLess(study(a,0,5,1)["mean_net_quote_bps"],0)
        a[3:,1,:]=103
        self.assertGreater(study(a,0,5,1)["mean_net_quote_bps"],0)
    def test_known_lag(self):
        rng=np.random.default_rng(42)
        moves=rng.normal(0,.001,100)
        x=100*np.exp(np.cumsum(moves))
        y=100*np.exp(np.cumsum(np.r_[0,0,moves[:-2]]))
        a=np.stack((np.stack((x,x),axis=1),np.stack((y,y),axis=1)),axis=1)
        self.assertAlmostEqual(corr(a,0,2)["r"],1)
    def test_empty_report(self):
        self.assertEqual(evaluate([])["paired_valid_rows"],0)

if __name__=="__main__":unittest.main()
