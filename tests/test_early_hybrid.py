import unittest
from datetime import date
try:
    import numpy as np
    from krykry.formulas import make_data
    from krykry.defensive import protect
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class EarlyHybridTests(unittest.TestCase):
    def test_early_dates(self):
        d=make_data({"BTCUSDT":{"2020-01-01":[1,1,1] },"AMBUSDT":{"2020-01-01":[1,1,1]}},{},date(2020,1,3),first=date(2020,1,1))
        self.assertEqual(d["dates"],["2020-01-01","2020-01-02","2020-01-03"])
        d["eligible"][:]=True;d["liquidity"][:]=2e6
        self.assertTrue(protect(d,"guard")["eligible"].all())
