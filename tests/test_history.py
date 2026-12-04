import unittest, tempfile, json
from pathlib import Path
from unittest.mock import patch,Mock
from datetime import date
from krykry.history import bounds,parse,load_symbol,blob,market_gaps
from krykry.settings import START,WARMUP
from datetime import timedelta
from test_market import raw_bar

class HistoryTest(unittest.TestCase):
    def test_disjoint_ranges(self):
        self.assertEqual(bounds(2025,"market")[1],WARMUP-timedelta(days=1))
        self.assertEqual(bounds(2025,"news")[1],START-timedelta(days=1))
        self.assertEqual(bounds(2023,"market"),(date(2023,1,1),date(2023,12,31)))
    def test_parse_before_original_window(self):
        self.assertIn("2023-01-01",parse(raw_bar("2023-01-01"),date(2023,1,1),date(2023,12,31)))
    def test_symbol_checkpoint_zero_requests(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch("krykry.history.market.listing",return_value=iter([])) as listing:
                a=load_symbol("BTCUSDT",date(2023,1,1),date(2023,12,31),root)
                calls=listing.call_count
                b=load_symbol("BTCUSDT",date(2023,1,1),date(2023,12,31),root)
                self.assertEqual(listing.call_count,calls)
                self.assertTrue(a[2]); self.assertFalse(b[2])
    def test_partial_month_daily_only(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def listing(prefix):
                if "monthly" in prefix: return iter(["data/BTCUSDT-1d-2025-10.zip"])
                return iter(["data/BTCUSDT-1d-2025-10-01.zip"])
            with patch("krykry.history.market.listing",listing),patch("krykry.history.blob",return_value=raw_bar("2025-10-01")) as read:
                _,bars,_=load_symbol("BTCUSDT",date(2025,10,1),date(2025,10,23),root)
                self.assertEqual(set(bars),{"2025-10-01"})
                self.assertTrue(read.call_args.args[0].endswith("2025-10-01.zip"))
    def test_early_coverage(self):
        from datetime import timedelta
        a=date(2020,1,1);b=a+timedelta(days=8)
        ds=[str(a+timedelta(days=i)) for i in range(9)]
        c={d:40 for d in ds};btc={d:[1,1,1] for d in ds}
        self.assertEqual(market_gaps(c,btc,a,b),[])
        c[ds[-1]]=26
        self.assertEqual(market_gaps(c,btc,a,b),[ds[-1]])
        self.assertEqual(bounds(2020,"market"),(date(2020,1,1),date(2020,12,31)))
