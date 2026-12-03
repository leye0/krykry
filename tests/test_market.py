import unittest, io, zipfile, csv
from unittest.mock import patch
from krykry.market import archive_url, load_symbol, parse

def raw_bar(d):
    from datetime import datetime, timezone
    t=int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp()*1000000)
    b=io.BytesIO()
    with zipfile.ZipFile(b,"w") as z:
        z.writestr("bar.csv",f"{t},10,11,9,10.5,100,0,1000000,2,0,0,0\n")
    return b.getvalue()

class MarketTests(unittest.TestCase):
    def test_unicode_url(self):
        url=archive_url("data/币USDT/1d/币USDT.zip")
        self.assertTrue(url.isascii())
        self.assertIn("%E5%B8%81",url)
    def test_microsecond_archive(self):
        self.assertEqual(parse(raw_bar("2025-12-03"))["2025-12-03"],[10.,10.5,1000000.])
    def test_daily_fallback_even_before_final_month(self):
        monthly="data/spot/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2026-10.zip"
        daily="data/spot/daily/klines/BTCUSDT/1d/BTCUSDT-1d-2026-11-30.zip"
        def listing(prefix,delimiter=None):
            if monthly.startswith(prefix): return iter([monthly])
            if daily.startswith(prefix): return iter([daily])
            return iter([])
        def get(url,missing=False):
            return raw_bar("2026-10-01" if url.endswith("2026-10.zip") else "2026-11-30")
        with patch("krykry.market.listing",listing),patch("krykry.market.archive_blob",lambda key: get(key)):
            _,bars=load_symbol("BTCUSDT")
        self.assertEqual(set(bars),{"2026-10-01","2026-11-30"})
