import unittest
try:
    import numpy as np
    from krykry.crisis_guard import states,policy,simulate
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class CrisisGuardTests(unittest.TestCase):
    def test_reversible(self):
        tier=np.array([0,3,0,0,0,0,0,0,0,0,2,0])
        rec={k:np.ones(len(tier),bool) for k in ("positive_day","positive3","stable_breadth","cooling_vol","btc_confirm")}
        stage,sev=states(tier,rec,np.zeros(len(tier)),0)
        self.assertEqual(list(stage[[1,2,4,6,8,10,11]]),[0,1,2,3,4,0,1])
        self.assertEqual(sev[10],3)
    def test_risk_policy(self):
        self.assertEqual(policy(0,3,True,"progressive"),(0.,0.))
        self.assertEqual(policy(2,2,False,"progressive"),(.25,.25))
        self.assertEqual(policy(2,2,False,"guard"),(0.,.25))
    def test_exit_and_reentry(self):
        p=np.ones((8,2))*10;e=np.zeros_like(p,bool);g=np.ones(8,bool)
        s=np.array([-1,0,1,2,3,0,1,-1]);sev=np.array([0,3,3,3,3,3,3,0])
        r=simulate((p,e,np.zeros_like(p),e,0),g,s,sev,0,7,"progressive")
        self.assertAlmostEqual(r["weights"][1,0],0)
        self.assertGreater(r["weights"][4,0],.45)
        self.assertAlmostEqual(r["weights"][5,0],0)
        self.assertLess(r["curve"][-1],1000)
