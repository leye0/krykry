import unittest
from datetime import datetime,timezone
from krykry.paper_replay import parse,proxy
class ReplayTests(unittest.TestCase):
    def test_daily_interval(self):
        a=int(datetime(2026,9,4,tzinfo=timezone.utc).timestamp()*1000)
        r=[a+86400000,110,90,100,105,1000,104,106,7,a]
        b=parse([r],7)["2026-09-04"]
        self.assertEqual(b["open"],100)
        with self.assertRaises(ValueError):parse([r[:9]],7)
        with self.assertRaises(ValueError):parse([r],8)
    def test_no_future_depth(self):
        b=proxy({"open":100,"volume":999999},{"volume":1000},"2026-09-04","BTC",7)
        self.assertEqual(b["asks"][0][1],10)
        self.assertAlmostEqual(b["asks"][0][0],100.5)
        self.assertTrue(b["historical"])
