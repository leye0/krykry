import unittest
from krykry.quantum_event import M,START,study,insert
class QuantumEventTests(unittest.TestCase):
    def test_causal_anchor_and_gaps(self):
        t=START+10*M
        rows={t-M:[10,10,10,10,1,10],t:[10,12,10,12,1,12],t+M:[12,12,12,12,0,0],t+2*M:[12,12,12,12,1,12]}
        btc={k:[10,10,10,10,1,10] for k in rows}
        r=study(rows,btc,t)
        self.assertEqual(r["crossings"]["return_pct:10"]["first_min"],1)
        self.assertIsNone(r["crossings"]["return_pct:10"]["confirmed_min"])
        self.assertIsNone(r["horizons"]["5"])
    def test_duplicate(self):
        rows={};insert(rows,START,[1,2,1,2,1,2])
        with self.assertRaises(ValueError):insert(rows,START,[1,3,1,3,1,2])
