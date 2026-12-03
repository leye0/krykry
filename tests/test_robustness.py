import unittest
try:
    import numpy as np
    from krykry.robustness import replay,daily_log,distribution,robustness_stats,run
    from krykry.seeds import exact
except ModuleNotFoundError as e:
    if e.name!="numpy": raise
    np=None
from datetime import date
@unittest.skipIf(np is None,"numpy required")
class RobustnessTests(unittest.TestCase):
    def test_attribution_reconciles_and_matches_exact(self):
        a=date(2023,1,1);b=date(2023,1,4)
        m={"BTCUSDT":{"2023-01-01":[10,10,1e6],"2023-01-02":[20,20,1e6],"2023-01-03":[30,30,1e6],"2023-01-04":[15,15,1e6]}}
        baskets={d:[{},{"BTCUSDT":1.}]+[{}]*8 for d in m["BTCUSDT"]};baskets["2023-01-03"]=[{}]*10
        reg={d:0 for d in baskets};w=np.zeros((3,10));w[:,1]=1
        x=replay(m,baskets,reg,a,b,1,w,keep_curve=True);y=exact(m,baskets,reg,a,b,1,w,keep_curve=True)
        self.assertEqual(x["curve"],y["curve"]);self.assertEqual(x["final"],y["final"])
        self.assertAlmostEqual(sum(x["attribution"].values()),x["final"]-1000,places=4)
        self.assertAlmostEqual(1000*np.exp(daily_log(x["curve"]).sum()),x["final"],places=5)
    def test_distribution(self):
        self.assertEqual(distribution([500,1000,1500])["median"],1000)

    def test_trace_handles_stale_and_recovery(self):
        a=date(2023,1,1); b=date(2023,1,7)
        m={"BTCUSDT":{"2023-01-01":[10,10,1e6],"2023-01-06":[20,20,1e6],"2023-01-07":[30,30,1e6]}}
        basket=[{},{"BTCUSDT":1.}]+[{}]*8
        x=replay(m,{"2023-01-01":basket},{"2023-01-01":0},a,b,100,np.array([[0.,1.]+[0.]*8]*3),keep_curve=True)
        self.assertAlmostEqual(x["curve"][4]["value"],0.,places=6)
        self.assertAlmostEqual(sum(x["attribution"].values()),x["final"]-1000,places=4)
    def test_cash_only_audit_is_serializable(self):
        import json
        a=date(2023,1,1); b=date(2023,1,3)
        x=replay({},{"2023-01-01":[{}]*10},{"2023-01-01":0},a,b,100,np.zeros((3,10)),keep_curve=True)
        stats=robustness_stats(x,x["curve"],1)
        self.assertEqual(stats["top1_positive_pnl_share"],0.)
        json.dumps(stats,allow_nan=False)
    def test_random_control_and_trace_match_shared_execution(self):
        from krykry.formulas import FEATURES
        a=date(2023,2,2); b=date(2023,2,4)
        dates=["2023-02-02","2023-02-03","2023-02-04"]
        syms=["AAAUSDT","BTCUSDT"]; m={s:{d:[float(i+1),float(i+1),1e6] for i,d in enumerate(dates)} for s in syms}
        data={"symbols":syms,"btc":1,"matrix":np.zeros((3,len(FEATURES),2),np.float32),"eligible":np.ones((3,2),bool),"open":np.ones((3,2)),"corr":np.zeros((3,2)),"breadth":np.ones(3),"dates":dates,"di":{d:i for i,d in enumerate(dates)}}
        c={"family":"no_btc","corr_max":1.,"weights":np.ones(len(FEATURES),np.float32),"n":1,"cadence":1,"exposure":[1.,1.,1.],"cuts":[.35,.55]}
        x=run(m,data,c,a,b,trace=True); y=run(m,data,c,a,b); z=run(m,data,c,a,b,random_seed=42)
        self.assertEqual(x["final"],y["final"]);self.assertEqual(y["final"],z["final"])
        self.assertEqual(x["average_btc_weight"],0.)
