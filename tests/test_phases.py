import unittest
from datetime import date
try:
    import numpy as np
    from krykry.phases import starts,summarize,screen_all,exact_all
    from krykry.formulas import FEATURES
except ModuleNotFoundError as e:
    if e.name!="numpy": raise
    np=None

@unittest.skipIf(np is None,"numpy required")
class PhaseTests(unittest.TestCase):
    def test_every_phase(self):
        a=date(2023,1,1);b=date(2023,2,1)
        for n in (1,7,14,30):
            s=starts(a,b,n); self.assertEqual(len(s),n)
            self.assertEqual([(x-a).days for x in s],list(range(n)))
    def test_penalizes_lucky_phase(self):
        l=np.log(np.array([[10,2],[.5,2],[.5,2]]))
        x=summarize(l,np.zeros_like(l))
        self.assertGreater(x["score"][1],x["score"][0])
        self.assertEqual(x["positive_fraction"][0],1/3)
    def test_screen_and_exact_all_phases(self):
        from datetime import timedelta
        a=date(2023,1,1);b=date(2023,1,5)
        dates=[str(a+timedelta(days=i)) for i in range(5)];syms=["AAAUSDT","BTCUSDT"]
        op=np.array([[10+i,20+i] for i in range(5)],float)
        m={s:{d:[op[i,j],op[i,j],1e6] for i,d in enumerate(dates)} for j,s in enumerate(syms)}
        data={"symbols":syms,"btc":1,"matrix":np.zeros((5,len(FEATURES),2),np.float32),"eligible":np.ones((5,2),bool),"open":op,"corr":np.zeros((5,2)),"breadth":np.ones(5),"dates":dates,"di":{d:i for i,d in enumerate(dates)}}
        c={"family":"no_btc","seed":0,"corr_max":1.,"weights":np.ones(len(FEATURES),np.float32),"n":1,"cadence":2,"exposure":[1.,1.,1.],"cuts":[.35,.55]}
        x=screen_all(data,[c],a,b)[0];y=exact_all(m,data,c,a,b)
        self.assertEqual(x["phases"],2);self.assertEqual(len(y["phases"]),2)
        self.assertEqual(y["phases"][1]["first_trade_date"],dates[1])
        self.assertGreater(y["worst"],1000)
