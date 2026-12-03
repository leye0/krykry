import unittest
from datetime import date,timedelta
try:
    import numpy as np
    from krykry.signals import prepare,stats,rules,triples,target,portfolio,ATOMS,COST
    from krykry.formulas import FEATURES
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None

@unittest.skipIf(np is None,"numpy required")
class SignalTests(unittest.TestCase):
    def data(self):
        a=date(2023,1,1);ds=[str(a+timedelta(days=i)) for i in range(10)]
        syms=["AAAUSDT","BBBUSDT","BTCUSDT"];op=np.array([[10+i,20+i,30+i] for i in range(10)],float)
        m=np.zeros((10,len(FEATURES),3),np.float32);m[:,0,0]=.9;m[:,0,1]=-.9;m[:,1,0]=.9
        return {"dates":ds,"di":{d:i for i,d in enumerate(ds)},"symbols":syms,"btc":2,
          "open":op,"matrix":m,"eligible":np.ones((10,3),bool),"breadth":np.full(10,.8),"liquidity":np.ones((10,3))*1e6}
    def test_labels_no_cross_boundary_and_missing_exit(self):
        d=self.data();d["open"][4,0]=np.nan
        p=prepare(d,date(2023,1,1),date(2023,1,5),2)
        self.assertEqual(p["day"].max(),2)
        self.assertEqual(p["total"],6)
        self.assertEqual(int(p["missing"].sum()),1)
        self.assertEqual(p["net"][p["missing"]][0],-1.)
        self.assertAlmostEqual(p["net"][0],12/10*COST-1)
    def test_interaction_and_exact_portfolio(self):
        d=self.data();r=(2,6) # positive rank thresholds for features 0 and 1
        p=prepare(d,date(2023,1,1),date(2023,1,9),2)
        s=stats(p,r,1,1,1);self.assertEqual(s["events"],7);self.assertEqual(s["symbols"],1)
        self.assertEqual(target(d,0,r),{"AAAUSDT":.2})
        m={s:{day:[d["open"][i,j]]*2+[1e6] for i,day in enumerate(d["dates"])} for j,s in enumerate(d["symbols"])}
        x=portfolio(m,d,r,2,date(2023,1,1),date(2023,1,9))
        self.assertEqual(len(x["phases"]),2);self.assertGreater(x["worst"],1000)
    def test_rule_enumeration_no_duplicates_or_same_feature(self):
        r=list(rules());self.assertEqual(len(r),len(set(r)))
        t=list(triples([(0,4),(4,8)]));self.assertEqual(len(t),len(set(t)))
        for v in t:self.assertEqual(len({ATOMS[i][0] for i in v}),3)
