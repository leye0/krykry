import unittest
try:
    from krykry.rolling_audit import mental
    from krykry.signals import COST
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    mental=None

@unittest.skipIf(mental is None,"numpy required")
class MentalTests(unittest.TestCase):
    def test_partial_cash_roundtrip(self):
        m={"A":{"2025-01-01":[10],"2025-01-08":[8]}}
        g,n,p=mental(m,{"A":.5},"2025-01-01","2025-01-08")
        self.assertAlmostEqual(g,.9)
        self.assertAlmostEqual(n,.5+.4*COST)
        self.assertAlmostEqual(p[0]["contribution"],-.1)
    def test_stale_then_zero(self):
        m={"A":{"2025-01-01":[10],"2025-01-05":[20]}}
        self.assertEqual(mental(m,{"A":1},"2025-01-01","2025-01-08")[0],2)
        self.assertEqual(mental(m,{"A":1},"2025-01-01","2025-01-09")[0],0)
