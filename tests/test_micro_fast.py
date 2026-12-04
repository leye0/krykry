import unittest
import numpy as np
from krykry.micro_fast import MaskAudit, SIZE, superset_sum


class FastTests(unittest.TestCase):
    def test_all_subsets_against_naive(self):
        rng = np.random.default_rng(42)
        masks = rng.integers(0, SIZE, 2500)
        gross = rng.normal(0, 30, len(masks))
        cost = rng.uniform(1, 10, len(masks))
        gross[::17] = np.nan
        cost[::29] = np.nan
        a = MaskAudit()
        for part in np.array_split(np.arange(len(masks)), 7):
            a.add(masks[part], gross[part], cost[part])
        r = a.report()
        for s in range(SIZE):
            matches = (masks & s) == s
            valid = matches & np.isfinite(gross) & np.isfinite(cost)
            net = gross[valid] - cost[valid]
            self.assertEqual(r['count'][s], matches.sum())
            self.assertEqual(r['labeled'][s], valid.sum())
            self.assertEqual(r['wins'][s], (net > 0).sum())
            self.assertAlmostEqual(r['net_sum_bps'][s], net.sum(), places=8)

    def test_exact_and_missing(self):
        a = MaskAudit()
        a.add([3, 3, 7], [10, np.nan, 20], 5)
        self.assertEqual(a.report(False)['count'][3], 2)
        self.assertEqual(a.report()['count'][3], 3)
        self.assertEqual(a.report()['mean_net_bps'][3], 10)
        self.assertTrue(np.isnan(a.report()['mean_net_bps'][4095]))

    def test_validation(self):
        a = MaskAudit()
        with self.assertRaises(ValueError):
            a.add([4096], [1], 0)
        with self.assertRaises(ValueError):
            a.add([1], [np.inf], 0)
        with self.assertRaises(ValueError):
            superset_sum([1, 2])
