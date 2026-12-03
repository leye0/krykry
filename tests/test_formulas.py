import unittest
try:
    import numpy as np
    from krykry.formulas import config,crossrank,target_one,screen_group,FEATURES
except ModuleNotFoundError as e:
    if e.name!="numpy": raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class FormulaTests(unittest.TestCase):
    def data(self):
        return {"symbols":["AAAUSDT","BTCUSDT","ZZZUSDT"],"btc":1,"matrix":np.ones((3,len(FEATURES),3),np.float32),
                "eligible":np.ones((3,3),bool),"open":np.ones((3,3)),"corr":np.array([[.1,1.,.9]]*3),"breadth":np.ones(3),
                "dates":["2023-02-02","2023-02-03","2023-02-04"],"di":{"2023-02-02":0,"2023-02-03":1,"2023-02-04":2}}
    def test_reproducibility(self):
        a=config("free",42);b=config("free",42)
        np.testing.assert_array_equal(a["weights"],b["weights"])
        self.assertEqual(a["cadence"],b["cadence"])
    def test_ties_and_missing(self):
        np.testing.assert_allclose(crossrank(np.array([[1.,1.,2.,np.nan]]),np.ones((1,4),bool)),[[-.5,-.5,1.,0.]])
    def test_constraints(self):
        for family in ("no_btc","btc_cap5","low_correlation","dynamic_exposure"):
            c=config(family,7); c["n"]=3; c["corr_max"]=.3
            r=target_one(self.data(),0,c)
            if family=="btc_cap5": self.assertLessEqual(r.get("BTCUSDT",0),.05)
            else: self.assertNotIn("BTCUSDT",r)
            if family=="low_correlation": self.assertNotIn("ZZZUSDT",r)
            self.assertLessEqual(sum(r.values()),1+1e-10)
    def test_no_future_features(self):
        c=config("free",3); c["n"]=2; d=self.data()
        a=target_one(d,0,c);d["matrix"][1:]=10000;d["open"][1:]=10000
        self.assertEqual(a,target_one(d,0,c))
