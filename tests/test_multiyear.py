import unittest
from datetime import date
from krykry.multiyear import segments,summary,TRADE_START
class MultiyearTests(unittest.TestCase):
    def test_contiguous_segments(self):
        end=date(2026,12,2); s=segments(end)
        self.assertEqual(s[0][0],TRADE_START); self.assertEqual(s[-1][1],end)
        self.assertTrue(all(a[1]==b[0] for a,b in zip(s,s[1:])))
    def test_summary_keeps_no_trades(self):
        r={"final":2000,"curve":[1],"transactions":[2],"holdings":[3]}
        s=summary(r,date(2023,1,1),date(2024,1,1))
        self.assertAlmostEqual(s["cagr_pct"],100,delta=1)
        self.assertNotIn("transactions",s); self.assertNotIn("curve",s)
