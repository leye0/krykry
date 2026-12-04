import unittest
try:
    import numpy as np
    from krykry.contagion import relative_shock,clusters,variants,is_relative
except ModuleNotFoundError as e:
    if e.name!="numpy":raise
    np=None
@unittest.skipIf(np is None,"numpy required")
class ContagionTests(unittest.TestCase):
    def test_relative_causal(self):
        rng=np.random.default_rng(12);r=rng.normal(0,.02,(120,12));p=np.exp(np.cumsum(r,axis=0));e=np.ones_like(p,bool)
        a=relative_shock(p,e,0);p[100:]*=3;b=relative_shock(p,e,0)
        for x,y in zip(a,b):np.testing.assert_allclose(x[:101],y[:101])
    def test_cluster_and_veto(self):
        e=np.ones((2,12),bool);e[:,0]=False;s=np.zeros_like(e);s[0,1:7]=True;s[1,1]=True
        a=np.zeros(e.shape);a[0,1:8]=-.1
        count,frac,b=clusters(s,e,a)
        self.assertEqual(list(count),[6,1]);self.assertGreater(b[0],.5)
        z=np.zeros(e.shape);z[0,1]=-3;share=np.ones(e.shape)
        light={"context_cap":np.ones(2),"emergency":np.zeros(2,bool)}
        p=variants(s,-a,z,share,count,frac,b,np.zeros(2),light,np.full(e.shape,10.),np.zeros_like(e),0)
        self.assertEqual(p["relative_veto"][0][1].sum(),2)
        np.testing.assert_allclose(p["cluster_cap"][1],[.3,1.])
