import unittest
from krykry.micro_consensus import Observation, audit, consensus


class ConsensusTests(unittest.TestCase):
    def test_unanimous(self):
        c = consensus((1,) * 12)
        self.assertEqual(c["mask"], 4095)
        self.assertEqual(c["support"], 12)
        self.assertEqual(c["families"], 5)

    def test_missing_tie_and_opposition(self):
        c = consensus((1, -1) + (None,) * 10)
        self.assertEqual(c["direction"], 0)
        self.assertEqual(c["available"], 2)
        c = consensus((-1, -1, 1) + (0,) * 9)
        self.assertEqual((c["direction"], c["support"], c["opposition"]), (-1, 2, 1))

    def test_thresholds_and_labels(self):
        report = audit([
            Observation((1,) * 12, 10., -12.),
            Observation((-1, -1, 1) + (0,) * 9, -4., 2.),
            Observation((1,) + (None,) * 11, None, None),
            Observation((1, -1) + (0,) * 10, 4., -5.),
        ])
        self.assertEqual(report["quorum"][1]["count"], 3)
        self.assertEqual(report["quorum"][1]["labeled"], 2)
        self.assertEqual(report["quorum"][1]["mean_net_bps"], 6.)
        self.assertEqual(report["quorum"][12]["count"], 1)
        self.assertEqual(report["exact"][2]["mean_net_bps"], 2.)
        self.assertEqual(report["exact"][3]["count"], 0)
        self.assertEqual(report["abstentions"], 1)
        self.assertEqual(report["masks"][(1, 4095)]["wins"], 1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            consensus((1,) * 11)
        with self.assertRaises(ValueError):
            consensus((2,) * 12)
