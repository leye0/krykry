import unittest
from krykry.market_lag import correlation, simulate, evaluate, valid_pair

def sample(i,leader=100.,follower=100.,valid=True):
    def q(p):
        return {"book":{"bids":[[p*.9999,100]],"asks":[[p*1.0001,100]],
                        "step":"0.0001","min_qty":.0001,"min_cost":5.}}
    return {"i":i,"symbol":"BTC","valid":valid,"quotes":{"kraken":q(leader),"ndax":q(follower)}}

class LagTests(unittest.TestCase):
    def test_future_lag_not_contemporaneous(self):
        import math
        x=[0,10,-20,30,-15,0,25,-35,5,12,-9,20,-20,9,5,-12,18,0,-11,20]*3
        a=b=100.
        rows=[]
        for i,r in enumerate(x):
            a*=math.exp(r/10000)
            b*=math.exp((x[i-2] if i>=2 else 0)/10000)
            rows.append(sample(i,a,b))
        self.assertAlmostEqual(correlation(rows,"kraken","ndax",2)["correlation"],1.)
        self.assertLess(correlation(rows,"kraken","ndax",0)["correlation"],.9)
    def test_no_same_sample_entry(self):
        rows=[sample(0),sample(1,102),sample(2,102,100),sample(3,102,102),sample(4,102,102)]
        r=simulate(rows,"kraken","ndax",25,1)
        self.assertEqual(r["trades"],1)
        self.assertEqual(r["trades_detail"][0]["entry"],2)
        self.assertEqual(r["trades_detail"][0]["exit"],3)
        self.assertGreater(r["pnl_cad"],0)
    def test_fees_and_missing_exit(self):
        rows=[sample(0),sample(1,102),sample(2,102),sample(3,102),sample(4,102)]
        self.assertLess(simulate(rows,"kraken","ndax",25,1)["pnl_cad"],0)
        rows[3]["valid"]=rows[4]["valid"]=False
        self.assertIsNotNone(simulate(rows,"kraken","ndax",25,1)["unresolved"])
        rows[2]["valid"]=False
        self.assertEqual(simulate(rows,"kraken","ndax",25,1)["trades"],0)
    def test_latency_filter(self):
        self.assertTrue(valid_pair({"start":0,"end":.5},{"start":0,"end":.8},0,5))
        self.assertFalse(valid_pair({"start":0,"end":.1},{"start":0,"end":1.9},0,5))
    def test_split_does_not_choose_on_test(self):
        rows=[sample(i) for i in range(60)]
        report=evaluate(rows)
        self.assertEqual(report["train_samples"],36)
        self.assertEqual(report["holdout_samples"],24)
        self.assertTrue(all(x["holdout"] is None for x in report["directions"]))
if __name__=="__main__":unittest.main()
