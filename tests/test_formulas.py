import unittest,tempfile,json
from pathlib import Path
from datetime import date
try:
    import numpy as np
    from krykry.formulas import config,crossrank,target_one,screen_group,FEATURES,serial,save_json,restore_progress,FAMILIES,PER_FAMILY,verify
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

    def test_dynamic_config_and_real_execution_json(self):
        c=config("dynamic_exposure",707); c["n"]=1; c["cadence"]=1
        d=self.data()
        m={s:{day:[1.,1.,1e6] for day in d["dates"]} for s in d["symbols"]}
        r=verify(m,d,c,date(2023,2,2),date(2023,2,4),curve=True)
        result={"config":serial(c),"run":r,"passed":np.bool_(True),"nested":[np.int64(42),np.float32(.5)]}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"result.json";save_json(p,result)
            got=json.loads(p.read_text())
            self.assertIs(got["passed"],True)
            self.assertEqual(got["nested"],[42,.5])
            self.assertEqual(got["config"]["seed"],707)
    def test_reject_partial_checkpoint_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(restore_progress(root,{},{}),([],[]))
            save_json(root/"formulas.json",{})
            with self.assertRaises(ValueError): restore_progress(root,{}, {})
    def test_resume_complete_family(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch("krykry.formulas.PER_FAMILY",2):
            root=Path(tmp)
            finalist={k:{} for k in ("train","validation","test","observed_2026","continuous","test_delay","test_high_fee")}
            fam={"family":FAMILIES[0],"locked":[finalist]*12,"checked":[{}]*48}
            rows=[{"family":FAMILIES[0],"seed":i} for i in range(2)]
            save_json(root/"formulas.json",{"version":"0.6","planned_count":10,"features":FEATURES,"market":{},"news":{},"count":2,"families":[fam]})
            save_json(root/"formula-screen.json",{"count":2,"rows":rows})
            self.assertEqual(restore_progress(root,{},{}),([fam],rows))
