import unittest
try:
    import numpy as np
    from krykry.evolution import extend,pad,child,diverse,COUNTS_BY_OPERATOR
    from krykry.formulas import FEATURES,config,target_one
    from krykry.signals import ATOMS
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None

@unittest.skipIf(np is None,"numpy required")
class EvolutionTests(unittest.TestCase):
    def test_interaction_and_original_parity(self):
        m=np.zeros((2,len(FEATURES),2),np.float32);m[0,0,0]=.9;m[0,1,0]=.9
        d={"matrix":m,"breadth":np.array([.8,.2]),"eligible":np.ones((2,2),bool),"open":np.ones((2,2)),"symbols":["AAAUSDT","BTCUSDT"],"btc":1,"corr":np.ones((2,2))}
        x,n=extend(d,[(2,6)])
        self.assertEqual(x["matrix"][0,-1,0],1.)
        self.assertEqual(x["matrix"][1,-1,0],0.)
        c=config("no_btc",1)
        self.assertEqual(target_one(d,0,c),target_one(x,0,pad(c,len(n))))
    def test_determinism_and_parent_immutability(self):
        size=len(FEATURES)+len(ATOMS)+2
        archive={i:pad(config("dynamic_exposure",i),size) for i in range(3)}
        original=archive[0]["weights"].copy()
        for i,op in ((0,"explore"),(COUNTS_BY_OPERATOR[0],"mutate"),(sum(COUNTS_BY_OPERATOR[:2]),"cross")):
            a=child("dynamic_exposure",1,i,archive,[0,1,2],size)
            b=child("dynamic_exposure",1,i,archive,[0,1,2],size)
            np.testing.assert_array_equal(a["weights"],b["weights"])
            self.assertEqual(a["operator"],op);self.assertAlmostEqual(float(np.abs(a["weights"]).sum()),1.,places=6)
            self.assertTrue(np.any(a["weights"][len(FEATURES):]!=0) or op=="explore")
        np.testing.assert_array_equal(original,archive[0]["weights"])
    def test_diverse_selection_preserves_groups(self):
        c={0:{"cadence":7,"n":5},1:{"cadence":7,"n":5},2:{"cadence":14,"n":5}}
        s={0:{"score":3},1:{"score":2},2:{"score":1}}
        self.assertEqual(diverse([0,1,2],c,s,2),[0,2])
