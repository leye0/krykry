import unittest
from krykry.audit import quantile, paired_bootstrap
class AuditTests(unittest.TestCase):
    def test_quantile(self):
        self.assertEqual(quantile([0,10],.5),5)
    def test_identical_curves(self):
        curve=[{"date":str(i),"value":100+i} for i in range(30)]
        r=paired_bootstrap(curve,curve,trials=10)
        self.assertEqual(r["relative_growth_pct"],0)
        self.assertEqual(r["ci_low_pct"],0)
        self.assertEqual(r["ci_high_pct"],0)
    def test_mismatched_dates(self):
        self.assertIsNone(paired_bootstrap([{"date":"a","value":1}],[{"date":"b","value":1}]))
