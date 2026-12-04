import io, zipfile, unittest
from datetime import date
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
from krykry.micro_acquire import parse_archive, load_pair, timestamp_ms, key_for

def zipped(rows):
    b=io.BytesIO()
    with zipfile.ZipFile(b,"w") as z:
        z.writestr("data.csv","\n".join(rows))
    return b.getvalue()

class AcquireTests(unittest.TestCase):
    def test_timestamp_and_fields(self):
        t=1764547200000
        for raw in (t,t*1000):
            data=zipped([f"{raw},10,12,9,11,5,0,54,3,2,21,0"])
            ts,v=next(parse_archive(data))
            self.assertEqual(ts,t)
            np.testing.assert_equal(v,[10,12,9,11,5,54,3,2,21])
    def test_missing_minutes_not_filled(self):
        t=(date(2026,11,4)-date(1970,1,1)).days*86400000
        raw=zipped([f"{t},10,12,9,11,5,0,54,3,2,21,0"])
        with TemporaryDirectory() as d, patch("krykry.micro_acquire.fetch_verified",side_effect=[(raw,"hash"),(None,None)]):
            r=load_pair("spot","BTCUSDT",date(2026,11,4),date(2026,11,5),Path(d))
            self.assertEqual(r["rows"],1)
            self.assertEqual(r["missing_minutes"],1439)
            with np.load(Path(d)/"spot-BTCUSDT.npz") as z:
                self.assertTrue(np.isnan(z["values"][1:]).all())
    def test_path(self):
        self.assertEqual(key_for("futures/um","BTCUSDT","daily","2026-12-03"),
          "data/futures/um/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2026-12-03.zip")
