import unittest
try:
    import numpy as np
    from krykry.trend_regime import run
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class RegimeTests(unittest.TestCase):
    def test_entry_and_exit_distinct(self):
        p=np.array([10.,20.,30.,40.])[:,None];ok=np.ones_like(p,bool);forced=np.zeros_like(ok);g=np.array([1,0,0,0],bool)
        a=run(p,ok,ok,np.zeros_like(p),forced,g,"asym_entry",0,3,n=1,trace=True)
        b=run(p,ok,ok,np.zeros_like(p),forced,g,"asym_exit",0,3,n=1,trace=True)
        self.assertEqual(a["trades"],1);self.assertEqual(b["trades"],2)
        self.assertEqual(b["events"][1][0],1);self.assertGreater(a["final"],b["final"])
    def test_no_entries_when_off(self):
        p=np.ones((4,2));ok=np.ones_like(p,bool);forced=np.zeros_like(ok);g=np.zeros(4,bool)
        for policy in ("asym_entry","asym_exit"):
            r=run(p,ok,ok,p,forced,g,policy,0,3)
            self.assertEqual(r["final"],1000)
